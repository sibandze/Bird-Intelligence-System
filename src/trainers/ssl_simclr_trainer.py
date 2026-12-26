# src/trainers/ssl_simclr_trainer.py

import logging
import math
from typing import Dict, Any, List, Optional

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.splitting import groupwise_split
from src.data.datasets import resolve_spectrogram_paths
from src.data.datasets.ssl import (
    SimCLRDataset,
    SimCLREvalDataset,
    simclr_collate_fn,
    simclr_eval_collate_fn,
)
from src.models.ssl.simclr import SimCLR
from src.models.encoder import Encoder
from src.models.init_utils import init_linear_and_layernorm, validate_init_std
from src.models.pooled_encoder import PooledTransformerEncoder
from src.models.heads import ProjectionHead
from .base_trainer import BaseTrainer
from .callbacks import (
    Callback,
    CallbackRunner,
    CheckpointCallback,
    EarlyStoppingCallback,
    JSONLoggerCallback,
    WandBLoggerCallback,
    PlotMetricsCallback,
    AutoReportCallback,
    SSLKNNEvalCallback,
)

logger = logging.getLogger(__name__)


class SimCLRExperimentTrainer(BaseTrainer):
    """SimCLR pretraining on the transformer encoder.

    The encoder architecture matches ``SupervisedTransformer.encoder``
    (same ``Encoder`` class, same config keys) so that the best checkpoint
    — saved as the raw ``Encoder.state_dict()`` — loads directly into a
    supervised model for fine-tuning or linear probing.

    All hyperparameters come from ``config``; this file carries no inline
    defaults. Missing keys raise ``KeyError`` — fail fast on config drift
    rather than silently guessing.

    k-NN monitoring
    ---------------
    When ``ssl.knn_eval.enabled`` is true and the dataframe exposes
    species labels, ``get_dataloaders`` builds two additional unaugmented
    loaders (reference / query) and upgrades ``best_monitor`` from
    ``val_loss`` (min) to ``val_knn_acc`` (max) before
    ``cb_runner.on_train_begin`` fires.
    """

    def __init__(self, config, run_dir, callbacks=None):
        self.best_monitor = "val_loss"
        self.best_mode = "min"
        self._user_callbacks = callbacks
        self.best_val_loss: Optional[float] = None
        super().__init__(config, run_dir, callbacks)
        self.trainer_state["objective"] = "simclr"

    # ------------------------------------------------------------------ #
    # Default callbacks
    # ------------------------------------------------------------------ #
    def _get_default_callbacks(self, eval_every_n_epochs: int = 1) -> List[Callback]:
        return [
            EarlyStoppingCallback(
                monitor=self.best_monitor,
                mode=self.best_mode,
                patience=self.config["training"]["patience"],
                min_delta=self.config["training"]["min_delta"],
                below_lr=self.config["training"]["early_stop_below_lr"],
                every_n_epochs=eval_every_n_epochs,
            ),
            JSONLoggerCallback(self.run_dir),
            PlotMetricsCallback(self.run_dir),
            CheckpointCallback(
                run_dir=self.run_dir,
                monitor=self.best_monitor,
                mode=self.best_mode,
                state_dict_fn=lambda m: m.encoder.inner_encoder_state_dict(),
            ),
            AutoReportCallback(),
            WandBLoggerCallback(self.config, self.run_dir),
        ]

    # ------------------------------------------------------------------ #
    # Data
    # ------------------------------------------------------------------ #
    def get_dataloaders(self, df):
        batch_size = self.config["training"]["batch_size"]
        num_workers = self.config["training"]["num_workers"]
        segment_size = self.config["audio"]["segment_size"]
        window_config = self.config["window"]
        seed = self.config["experiment"]["seed"]
        data_cfg = self.config["data"]
        knn_cfg = self.config["ssl"]["knn_eval"]

        # ── batch size guard (SimCLR / BatchNorm1d) ────────────────────
        if (
            isinstance(batch_size, bool)
            or not isinstance(batch_size, int)
            or batch_size < 2
        ):
            raise ValueError(
                f"training.batch_size must be an int >= 2 for SimCLR "
                f"(NT-Xent requires a negative pair and ProjectionHead "
                f"uses BatchNorm1d). Got {batch_size!r}."
            )

        val_fraction = float(data_cfg["val_fraction"])
        if not (0.0 < val_fraction < 1.0):
            raise ValueError(
                f"data.val_fraction must be in (0, 1); got {val_fraction!r}"
            )

        n_rows = len(df)
        if n_rows < batch_size:
            raise ValueError(f"Dataset has {n_rows} rows < batch_size={batch_size}.")

        spectrogram_dir = data_cfg.get("processed_npy_dir")
        if spectrogram_dir is not None:
            df = resolve_spectrogram_paths(df, spectrogram_dir)

        test_fraction = float(data_cfg.get("test_fraction", 0.0))
        label_col = data_cfg["label_column"]
        mmap_spectrograms = bool(data_cfg.get("mmap_spectrograms", True))

        train_df, val_df, test_df, using_individuals = groupwise_split(
            df,
            val_fraction=val_fraction,
            test_fraction=test_fraction,
            seed=seed,
            split_by_individual=bool(data_cfg["split_by_individual"]),
            individual_cols=data_cfg["individual_id_columns"],
            label_column=label_col if label_col in df.columns else None,
        )
        if len(val_df) == 0 and label_col in df.columns:
            logger.warning(
                "SSL: label-stratified groupwise split produced empty val split "
                "(all classes had too few units); falling back to unstratified "
                "groupwise split."
            )
            train_df, val_df, test_df, using_individuals = groupwise_split(
                df,
                val_fraction=val_fraction,
                test_fraction=test_fraction,
                seed=seed,
                split_by_individual=bool(data_cfg["split_by_individual"]),
                individual_cols=data_cfg["individual_id_columns"],
                label_column=None,
            )
        unit_kind = "individual" if using_individuals else "recording"
        logger.info(
            "SSL groupwise split (%s): train=%d val=%d test=%d rows",
            unit_kind,
            len(train_df),
            len(val_df),
            len(test_df),
        )

        if len(train_df) < batch_size:
            raise ValueError(
                f"train split has {len(train_df)} rows < batch_size="
                f"{batch_size}; drop_last=True would yield zero batches."
            )
        if len(val_df) < batch_size:
            raise ValueError(
                f"val split has {len(val_df)} rows < batch_size="
                f"{batch_size}; drop_last=True would yield zero batches. "
                f"Lower training.batch_size or raise data.val_fraction."
            )

        # ── SimCLR train/val datasets (paired augmentation, all rows) ──
        train_dataset = SimCLRDataset(
            df=train_df,
            segment_size=segment_size,
            min_db=self.config["audio"]["min_db"],
            max_db=self.config["audio"]["max_db"],
            train=True,
            apply_augmentation=True,
            window_config=window_config,
            acoustic_aug_config=self.config["acoustic_augmentation"],
            spec_aug_config=self._get_augmentation_config(),
            spectrogram_dir=spectrogram_dir,
            mmap_spectrograms=mmap_spectrograms,
        )
        val_dataset = SimCLRDataset(
            df=val_df,
            segment_size=segment_size,
            min_db=self.config["audio"]["min_db"],
            max_db=self.config["audio"]["max_db"],
            train=False,
            apply_augmentation=True,
            window_config={"strategy": "sliding", "stride": segment_size},
            acoustic_aug_config=self.config["acoustic_augmentation"],
            spec_aug_config=self._get_augmentation_config(),
            spectrogram_dir=spectrogram_dir,
            mmap_spectrograms=mmap_spectrograms,
        )

        loader_kw = dict(
            batch_size=batch_size,
            num_workers=num_workers,
            pin_memory=(self.device.type == "cuda"),
            persistent_workers=num_workers > 0,
            collate_fn=simclr_collate_fn,
        )
        self.train_loader = DataLoader(
            train_dataset, shuffle=True, drop_last=True, **loader_kw
        )
        self.val_loader = DataLoader(
            val_dataset, shuffle=False, drop_last=True, **loader_kw
        )

        # ── k-NN eval loaders ──────────────────────────────────────────
        knn_enabled = bool(knn_cfg["enabled"])
        label_col = data_cfg["label_column"]
        recording_col = data_cfg["recording_id_column"]
        fallback_col = data_cfg["recording_id_fallback_column"]

        if recording_col not in df.columns and fallback_col in df.columns:
            logger.info(
                "SSL: recording_id_column=%r not in df; falling back to %r.",
                recording_col,
                fallback_col,
            )
            recording_col = fallback_col

        has_labels = (
            knn_enabled and label_col in df.columns and df[label_col].notna().any()
        )
        has_recording_ids = recording_col in df.columns

        self.train_eval_loader = None
        self.val_eval_loader = None

        if knn_enabled and has_labels and has_recording_ids:
            train_eval_df = train_df[train_df[label_col].notna()].reset_index(drop=True)
            val_eval_df = val_df[val_df[label_col].notna()].reset_index(drop=True)

            train_species = set(train_eval_df[label_col].unique())
            val_eval_df = val_eval_df[
                val_eval_df[label_col].isin(train_species)
            ].reset_index(drop=True)

            if len(train_eval_df) > 0 and len(val_eval_df) > 0:
                agg = knn_cfg["aggregation"]
                if agg != "mean":
                    raise ValueError(
                        f"ssl.knn_eval.aggregation only supports 'mean' "
                        f"currently; got {agg!r}"
                    )

                window_strategy = knn_cfg["window_strategy"]
                eval_dataset_kwargs = dict(
                    segment_size=segment_size,
                    min_db=self.config["audio"]["min_db"],
                    max_db=self.config["audio"]["max_db"],
                    train=False,
                    label_column=label_col,
                    recording_id_column=recording_col,
                    window_strategy=window_strategy,
                    windows_per_recording=int(knn_cfg["windows_per_recording"]),
                    adaptive=bool(knn_cfg["adaptive"]),
                    adaptive_min_windows=int(knn_cfg["adaptive_min_windows"]),
                    adaptive_max_windows=int(knn_cfg["adaptive_max_windows"]),
                    adaptive_max_spacing_seconds=float(
                        knn_cfg["adaptive_max_spacing_seconds"]
                    ),
                    frames_per_second=(
                        float(self.config["audio"]["sr"])
                        / float(self.config["audio"]["hop_length"])
                    ),
                    spectrogram_dir=spectrogram_dir,
                    mmap_spectrograms=mmap_spectrograms,
                )

                train_eval_ds = SimCLREvalDataset(
                    df=train_eval_df, **eval_dataset_kwargs
                )
                val_eval_ds = SimCLREvalDataset(df=val_eval_df, **eval_dataset_kwargs)

                eval_num_workers = int(knn_cfg.get("num_workers", num_workers))
                eval_loader_kw = dict(
                    batch_size=batch_size,
                    num_workers=eval_num_workers,
                    pin_memory=(self.device.type == "cuda"),
                    persistent_workers=eval_num_workers > 0,
                    collate_fn=simclr_eval_collate_fn,
                )
                self.train_eval_loader = DataLoader(
                    train_eval_ds, shuffle=False, drop_last=False, **eval_loader_kw
                )
                self.val_eval_loader = DataLoader(
                    val_eval_ds, shuffle=False, drop_last=False, **eval_loader_kw
                )
                logger.info(
                    "SimCLR k-NN eval: train=%d val=%d windows "
                    "(strategy=%s, %d recs ref / %d recs query, %d ref species)",
                    len(train_eval_ds),
                    len(val_eval_ds),
                    window_strategy,
                    train_eval_df[recording_col].nunique(),
                    val_eval_df[recording_col].nunique(),
                    len(train_species),
                )
            else:
                logger.info(
                    "SimCLR: labeled eval rows missing on one side "
                    "(train=%d, val=%d); k-NN eval disabled.",
                    len(train_eval_df),
                    len(val_eval_df),
                )
        else:
            if not knn_enabled:
                reason = "ssl.knn_eval.enabled=False"
            elif label_col not in df.columns:
                reason = f"label_column={label_col!r} absent from df"
            elif not has_labels:
                reason = f"no non-null labels in {label_col!r}"
            else:
                reason = f"recording_id_column={recording_col!r} absent from df"
            logger.info("SimCLR: k-NN eval disabled (%s); monitoring val_loss.", reason)

        # ── Upgrade monitor & rebuild callbacks if k-NN is available ───
        if self._user_callbacks is None and self.val_eval_loader is not None:
            self.best_monitor = "val_knn_acc"
            self.best_mode = "max"

            epochs = int(self.config["training"]["epochs"])
            knn_k = int(knn_cfg["k"])
            every_n = int(knn_cfg["every_n_epochs"])

            base_cbs = self._get_default_callbacks(
                eval_every_n_epochs=every_n
            )  # picks up new monitor + eval cadence
            base_cbs.append(
                SSLKNNEvalCallback(
                    train_eval_loader=self.train_eval_loader,
                    val_eval_loader=self.val_eval_loader,
                    k=knn_k,
                    every_n_epochs=every_n,
                    epochs=epochs,
                    apply_layer_norm=bool(knn_cfg.get("apply_layer_norm", False)),
                )
            )
            self.cb_runner = CallbackRunner(base_cbs)
            logger.info(
                "SimCLR: best_monitor upgraded to 'val_knn_acc' (max); "
                "k=%d, every_n_epochs=%d, strategy=%s",
                knn_k,
                every_n,
                knn_cfg["window_strategy"],
            )

    # ------------------------------------------------------------------ #
    # Model
    # ------------------------------------------------------------------ #
    def _build_model(self):
        """Build a SimCLR model around the same ``Encoder`` used by
        ``SupervisedTransformer``.

        All architecture parameters come from the standard config paths
        (``audio.*``, ``model.*``, ``ssl.*``) — no SSL-specific overrides,
        so the trained weights are transferable without renaming.
        """
        audio_cfg = self.config["audio"]
        model_cfg = self.config["model"]
        ssl_cfg = self.config["ssl"]

        n_mels = audio_cfg["n_mels"]
        patch_size = model_cfg["patch_size"]
        embed_dim = model_cfg["embed_dim"]
        segment_size = audio_cfg["segment_size"]

        num_patches = segment_size // patch_size
        if num_patches < 1:
            raise ValueError(
                f"segment_size={segment_size} < patch_size={patch_size}; "
                f"no patches would be produced."
            )
        max_len = num_patches + 1 + 10  # +1 CLS + buffer

        inner_encoder = Encoder(
            n_mels=n_mels,
            patch_size=patch_size,
            embed_size=embed_dim,
            num_layers=model_cfg["num_layers"],
            heads=model_cfg["heads"],
            device=str(self.device),
            forward_expansion=model_cfg["forward_expansion"],
            dropout=model_cfg["dropout"],
            norm_type=model_cfg["norm_type"],
            max_len=max_len,
        )

        # Match SupervisedTransformer._init_weights so identical seeds produce
        # identical starting encoder weights across supervised and SSL runs.
        init_std = validate_init_std(model_cfg.get("init_std"))
        if init_std is not None:
            init_linear_and_layernorm(inner_encoder.modules(), init_std)

        encoder = PooledTransformerEncoder(inner_encoder)

        projection = ProjectionHead(
            input_dim=embed_dim,
            hidden_dim=ssl_cfg["projection_hidden_dim"],
            output_dim=ssl_cfg["projection_dim"],
        )

        model = SimCLR(
            encoder=encoder,
            projection=projection,
            temperature=ssl_cfg["temperature"],
        )
        return model.to(self.device)

    def _print_train_init(self):
        super()._print_train_init()
        print(f"    Temperature: {self.model.temperature}")
        print(f"    Encoder:     PooledTransformerEncoder (transferable)")
        if self.train_eval_loader is not None and self.val_eval_loader is not None:
            knn_cfg = self.config["ssl"]["knn_eval"]
            print(
                f"    kNN eval:    train={len(self.train_eval_loader.dataset)} "
                f"val={len(self.val_eval_loader.dataset)} windows "
                f"(monitor={self.best_monitor}, k={knn_cfg['k']}, "
                f"every={knn_cfg['every_n_epochs']}, "
                f"strategy={knn_cfg['window_strategy']})"
            )
        else:
            print(f"    kNN eval:    disabled (monitor={self.best_monitor})")

    # ------------------------------------------------------------------ #
    # Epochs
    # ------------------------------------------------------------------ #
    def _train_epoch(self, epoch: int) -> Dict[str, float]:
        self.model.train()
        epochs = self.config["training"]["epochs"]
        loss_total = 0.0
        acc_total = 0.0
        grad_sum = 0.0
        n_grad_steps = 0
        skipped_steps = 0
        total_samples = 0

        pbar = tqdm(
            self.train_loader, desc=f"Epoch {epoch+1}/{epochs} [Train]", leave=False
        )
        for batch_idx, (x1, x2) in enumerate(pbar):
            self.cb_runner.on_batch_begin(self, batch_idx, {"batch": batch_idx})

            x1 = x1.to(self.device)
            x2 = x2.to(self.device)
            self.optimizer.zero_grad(set_to_none=True)
            with self.precision.autocast():
                loss, acc = self.model.training_step(x1, x2)
            grad_norm = self._backward_and_step(loss)
            stepped = getattr(self, "_last_step_applied", True)
            if stepped and math.isfinite(grad_norm):
                grad_sum += grad_norm
                n_grad_steps += 1
            elif not stepped:
                skipped_steps += 1
            bs = x1.size(0)
            loss_total += loss.item() * bs
            acc_total += acc.item() * bs
            total_samples += bs
            pbar.set_postfix(loss=loss.item(), acc=acc.item())

            self.cb_runner.on_batch_end(
                self,
                batch_idx,
                {
                    "loss": loss.item(),
                    "grad_norm": grad_norm,
                    "stepped": stepped,
                    "lr": self.optimizer.param_groups[0]["lr"],
                },
            )

        n = max(total_samples, 1)
        metrics = {
            "train_loss": loss_total / n,
            "train_contrastive_acc": acc_total / n,
            "avg_grad_norm": (
                grad_sum / n_grad_steps if n_grad_steps > 0 else float("nan")
            ),
            "skipped_steps": skipped_steps,
            "train_total": total_samples,
        }
        grad_scale = self.precision.get_scale()
        if grad_scale is not None:
            metrics["grad_scale"] = grad_scale
        return metrics

    def _validate_epoch(self, epoch: int) -> Dict[str, float]:
        if (
            getattr(self, "val_loader", None) is None
            or len(self.val_loader.dataset) == 0
        ):
            return {}

        self.model.eval()
        epochs = self.config["training"]["epochs"]
        loss_total = 0.0
        acc_total = 0.0
        total_samples = 0

        with torch.no_grad():
            for x1, x2 in tqdm(
                self.val_loader, desc=f"Epoch {epoch+1}/{epochs} [Val]", leave=False
            ):
                x1 = x1.to(self.device)
                x2 = x2.to(self.device)
                with self.precision.autocast():
                    loss, acc = self.model.training_step(x1, x2)
                bs = x1.size(0)
                loss_total += loss.item() * bs
                acc_total += acc.item() * bs
                total_samples += bs

        n = max(total_samples, 1)
        val_loss = loss_total / n

        if self.best_val_loss is None or val_loss < self.best_val_loss:
            self.best_val_loss = val_loss

        return {
            "val_loss": val_loss,
            "val_contrastive_acc": acc_total / n,
        }

    # ------------------------------------------------------------------ #
    # Post-training
    # ------------------------------------------------------------------ #
    def _post_train(self) -> Dict[str, Any]:
        best_val_knn_acc = (
            self.best_metric_value
            if (self._has_best and self.best_monitor == "val_knn_acc")
            else None
        )
        return {
            "val_loss": self._last_val_metrics.get("val_loss"),
            "val_contrastive_acc": self._last_val_metrics.get("val_contrastive_acc"),
            "train_loss": self._last_train_metrics.get("train_loss"),
            "train_contrastive_acc": self._last_train_metrics.get(
                "train_contrastive_acc"
            ),
            "best_val_loss": self.best_val_loss,
            "best_val_knn_acc": best_val_knn_acc,
            "val_knn_acc": self._last_val_metrics.get("val_knn_acc"),
            "val_knn_macro_f1": self._last_val_metrics.get("val_knn_macro_f1"),
            "val_knn_balanced_acc": self._last_val_metrics.get("val_knn_balanced_acc"),
            "best_epoch": self.best_epoch,
        }
