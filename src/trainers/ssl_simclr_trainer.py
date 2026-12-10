# src/trainers/ssl_simclr_trainer.py

import logging
from typing import Dict, Any, List, Optional

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from sklearn.model_selection import train_test_split

from src.data.datasets.ssl import (
    SimCLRDataset,
    SimCLREvalDataset,
    simclr_collate_fn,
    simclr_eval_collate_fn,
)
from src.models.ssl.simclr import SimCLR
from src.models.encoder import Encoder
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

    k-NN monitoring
    ---------------
    When the training dataframe exposes species labels, ``get_dataloaders``
    builds two additional unaugmented loaders (reference/query) and
    upgrades ``best_monitor`` from ``val_loss`` (min) to ``val_knn_acc``
    (max). This happens *before* ``cb_runner.on_train_begin``, so the
    checkpoint/early-stopping callbacks pick up the new monitor
    transparently. When no labels are available, the trainer falls back
    to ``val_loss`` and k-NN is disabled.
    """

    def __init__(self, config, run_dir, callbacks=None):
        # Provisional monitor; may be upgraded in get_dataloaders() if
        # labeled eval loaders can be built.
        self.best_monitor = "val_loss"
        self.best_mode = "min"
        self._user_callbacks = callbacks  # remember to avoid clobbering
        self.best_val_loss: Optional[float] = None
        super().__init__(config, run_dir, callbacks)
        self.trainer_state["objective"] = "simclr"

    # ------------------------------------------------------------------ #
    # Default callbacks
    # ------------------------------------------------------------------ #
    def _get_default_callbacks(self) -> List[Callback]:
        return [
            EarlyStoppingCallback(
                monitor=self.best_monitor,
                mode=self.best_mode,
                patience=self.config["training"]["patience"],
                min_delta=self.config["training"].get("min_delta", 0.0),
                below_lr=self.config["training"].get("early_stop_below_lr"),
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

        # ── Must: batch size >= 2 (NT-Xent needs a negative; BN1d needs B>1)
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

        # ── Must: each split must yield >= 1 batch after drop_last=True
        n_rows = len(df)
        if n_rows < 2 * batch_size:
            raise ValueError(
                f"Dataset has {n_rows} rows, but 2*batch_size = "
                f"{2 * batch_size} is required so both the train split "
                f"(95%) and val split (5%) yield >= 1 batch after "
                f"drop_last=True."
            )

        train_df, val_df = train_test_split(df, test_size=0.05, random_state=seed)

        if len(train_df) < batch_size:
            raise ValueError(
                f"train split has {len(train_df)} rows < batch_size="
                f"{batch_size}; drop_last=True would yield zero batches."
            )
        if len(val_df) < batch_size:
            raise ValueError(
                f"val split has {len(val_df)} rows < batch_size="
                f"{batch_size}; drop_last=True would yield zero batches."
            )

        # ── SSL training / val datasets (all rows, paired augmentation) ─
        train_dataset = SimCLRDataset(
            df=train_df,
            segment_size=segment_size,
            min_db=self.config["audio"]["min_db"],
            max_db=self.config["audio"]["max_db"],
            train=True,
            apply_augmentation=True,
            window_config=window_config,
            acoustic_aug_config=self.config.get("acoustic_augmentation", {}),
            spec_aug_config=self._get_augmentation_config(),
        )
        val_dataset = SimCLRDataset(
            df=val_df,
            segment_size=segment_size,
            min_db=self.config["audio"]["min_db"],
            max_db=self.config["audio"]["max_db"],
            train=False,
            apply_augmentation=True,
            window_config={"strategy": "sliding", "stride": segment_size},
            acoustic_aug_config=self.config.get("acoustic_augmentation", {}),
            spec_aug_config=self._get_augmentation_config(),
        )

        loader_kw = dict(
            batch_size=batch_size,
            num_workers=num_workers,
            pin_memory=(self.device.type == "cuda"),
            persistent_workers=num_workers > 0,
            collate_fn=simclr_collate_fn,
        )
        # drop_last=True on BOTH loaders:
        #   * train – prevents a trailing B=1 batch (BN1d crash, zero neg)
        #   * val   – prevents a trailing B=1 batch where NT-Xent
        #             degenerates to loss=0, acc=1 (inflated metric)
        self.train_loader = DataLoader(
            train_dataset, shuffle=True, drop_last=True, **loader_kw
        )
        self.val_loader = DataLoader(
            val_dataset, shuffle=False, drop_last=True, **loader_kw
        )

        # ── k-NN eval loaders (labels only, unaugmented, single-view) ──
        label_col = self.config.get("data", {}).get("label_column", "species")
        recording_col = self.config.get("data", {}).get("recording_id_column", "rc_id")

        has_labels = label_col in df.columns and df[label_col].notna().any()
        has_recording_ids = recording_col in df.columns

        self.train_eval_loader = None
        self.val_eval_loader = None

        if has_labels and has_recording_ids:
            train_eval_df = train_df[train_df[label_col].notna()].reset_index(drop=True)
            val_eval_df = val_df[val_df[label_col].notna()].reset_index(drop=True)

            # Drop val species not present in train (k-NN cannot predict
            # classes with no reference; those rows would only deflate
            # val_knn_acc).
            train_species = set(train_eval_df[label_col].unique())
            val_eval_df = val_eval_df[
                val_eval_df[label_col].isin(train_species)
            ].reset_index(drop=True)

            if len(train_eval_df) > 0 and len(val_eval_df) > 0:
                train_eval_ds = SimCLREvalDataset(
                    df=train_eval_df,
                    segment_size=segment_size,
                    min_db=self.config["audio"]["min_db"],
                    max_db=self.config["audio"]["max_db"],
                    train=False,
                    apply_augmentation=False,
                    window_config={
                        "strategy": "sliding",
                        "stride": segment_size,
                    },
                    label_column=label_col,
                    recording_id_column=recording_col,
                )
                val_eval_ds = SimCLREvalDataset(
                    df=val_eval_df,
                    segment_size=segment_size,
                    min_db=self.config["audio"]["min_db"],
                    max_db=self.config["audio"]["max_db"],
                    train=False,
                    apply_augmentation=False,
                    window_config={
                        "strategy": "sliding",
                        "stride": segment_size,
                    },
                    label_column=label_col,
                    recording_id_column=recording_col,
                )
                eval_loader_kw = dict(
                    batch_size=batch_size,
                    num_workers=0,  # infrequent, short-lived; no worker churn
                    pin_memory=(self.device.type == "cuda"),
                    collate_fn=simclr_eval_collate_fn,
                )
                self.train_eval_loader = DataLoader(
                    train_eval_ds, shuffle=False, drop_last=False, **eval_loader_kw
                )
                self.val_eval_loader = DataLoader(
                    val_eval_ds, shuffle=False, drop_last=False, **eval_loader_kw
                )
                logger.info(
                    "SimCLR k-NN eval: %d train-eval windows, %d val-eval windows, "
                    "%d reference species",
                    len(train_eval_ds),
                    len(val_eval_ds),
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
            reason = (
                f"label_column={label_col!r} absent from df"
                if label_col not in df.columns
                else (
                    f"no non-null labels in {label_col!r}"
                    if not has_labels
                    else f"recording_id_column={recording_col!r} absent from df"
                )
            )
            logger.info("SimCLR: k-NN eval disabled (%s); monitoring val_loss.", reason)

        # ── Upgrade best-monitor & rebuild callbacks if k-NN available ───
        if self._user_callbacks is None and self.val_eval_loader is not None:
            self.best_monitor = "val_knn_acc"
            self.best_mode = "max"

            every_n = int(self.config.get("ssl", {}).get("knn_eval_every_n_epochs", 5))
            k = int(self.config.get("ssl", {}).get("knn_k", 20))
            epochs = int(self.config["training"]["epochs"])

            base_cbs = self._get_default_callbacks()  # picks up new monitor
            base_cbs.append(
                SSLKNNEvalCallback(
                    train_eval_loader=self.train_eval_loader,
                    val_eval_loader=self.val_eval_loader,
                    k=k,
                    every_n_epochs=every_n,
                    epochs=epochs,
                )
            )
            self.cb_runner = CallbackRunner(base_cbs)
            logger.info(
                "SimCLR: best_monitor upgraded to 'val_knn_acc' (max); "
                "k=%d, every_n_epochs=%d",
                k,
                every_n,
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
            print(
                f"    kNN eval:    train={len(self.train_eval_loader.dataset)} "
                f"val={len(self.val_eval_loader.dataset)} windows "
                f"(monitor={self.best_monitor})"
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
        n_batches = 0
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
            grad_sum += grad_norm
            bs = x1.size(0)
            loss_total += loss.item() * bs
            acc_total += acc.item() * bs
            total_samples += bs
            n_batches += 1
            pbar.set_postfix(loss=loss.item(), acc=acc.item())

            self.cb_runner.on_batch_end(
                self,
                batch_idx,
                {
                    "loss": loss.item(),
                    "grad_norm": grad_norm,
                    "lr": self.optimizer.param_groups[0]["lr"],
                },
            )

        n = max(total_samples, 1)
        return {
            "train_loss": loss_total / n,
            "train_contrastive_acc": acc_total / n,
            "avg_grad_norm": grad_sum / max(n_batches, 1),
            "train_total": total_samples,
        }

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

        # Track best val_loss independently of self.best_metric_value,
        # since best_monitor may be val_knn_acc.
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
            self.best_metric_value if self.best_monitor == "val_knn_acc" else None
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
