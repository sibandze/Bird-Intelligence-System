# src/trainers/supervised_transformer_trainer.py

import json
import math
import warnings
from typing import Dict, Any, List
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import pandas as pd
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.splitting import build_split_units
from src.data.datasets import SupervisedBirdSongDataset
from src.evaluation.metrics_collector import MetricsCollector
from src.models import SupervisedTransformer
from .base_trainer import BaseTrainer
from .callbacks import (
    Callback,
    CheckpointCallback,
    EarlyStoppingCallback,
    JSONLoggerCallback,
    WandBLoggerCallback,
    PlotMetricsCallback,
    AutoReportCallback,
    _unwrap_compile,
)


def supervised_val_collate_fn(batch):
    """Collate for validation/test batches of (x, y, recording_id)."""
    mel_segments, labels, recording_ids = zip(*batch)
    mel_segments = torch.stack(mel_segments, dim=0)
    labels = torch.stack(labels, dim=0)
    return mel_segments, labels, list(recording_ids)


def aggregate_recordings(logits_all, labels_all, recording_ids_all):
    """Aggregate window-level logits to recording-level by mean."""
    groups: Dict[str, list] = defaultdict(list)
    for i, rec_id in enumerate(recording_ids_all):
        groups[str(rec_id)].append(i)

    rec_ids, rec_targets, rec_logits = [], [], []
    for rec_id, indices in groups.items():
        rec_ids.append(rec_id)
        rec_targets.append(labels_all[indices[0]].item())
        rec_logits.append(logits_all[indices].mean(dim=0))

    rec_targets = torch.tensor(rec_targets, dtype=torch.long)
    rec_logits = torch.stack(rec_logits, dim=0)
    return rec_ids, rec_targets, rec_logits


class SupervisedTransformerExperimentTrainer(BaseTrainer):
    """Supervised classifier over spectrogram windows.

    Class labels come from ``config["data"]["label_column"]`` (default
    ``"canonical_species"``). The train/val/test split is groupwise on
    individuals when ``data.split_by_individual`` is true, so val
    measures cross-individual generalization rather than recording-level
    memorization.
    """

    def __init__(self, config, run_dir, callbacks=None):
        self.val_acc_history: List[float] = []

        # Read smoothing from config to decide the monitored metric name.
        # With smoothing_window <= 1, we monitor raw "val_acc".
        smoothing_window = config["training"]["smoothing_window"]
        self.best_monitor = "val_acc_smoothed" if smoothing_window > 1 else "val_acc"
        self.best_mode = "max"

        # Smoothed loss used for training. Val loss uses plain CE so the
        # reported number is comparable across configs.
        self.criterion = nn.CrossEntropyLoss(
            label_smoothing=config["training"]["label_smoothing"]
        )
        self.val_criterion = nn.CrossEntropyLoss()

        # Override the class-level fallback with the config value so any
        # base-trainer code that reads _weight_decay_default sees the
        # resolved config, not the hardcoded 0.01.
        self._weight_decay_default = config["training"]["weight_decay"]

        super().__init__(config, run_dir, callbacks)
        self.trainer_state["objective"] = "supervised_transformer"

    def _get_default_callbacks(self) -> List[Callback]:
        return [
            EarlyStoppingCallback(
                monitor=self.best_monitor,
                mode=self.best_mode,
                patience=self.config["training"]["patience"],
                min_delta=self.config["training"].get("min_delta"),
                below_lr=self.config["training"].get("early_stop_below_lr"),
            ),
            JSONLoggerCallback(self.run_dir),
            PlotMetricsCallback(self.run_dir),
            CheckpointCallback(
                self.run_dir, monitor=self.best_monitor, mode=self.best_mode
            ),
            AutoReportCallback(),
            WandBLoggerCallback(self.config, self.run_dir),
        ]

    # ── Data loading ────────────────────────────────────────────────────

    def get_dataloaders(self, df: pd.DataFrame):
        batch_size = self.config["training"]["batch_size"]
        num_workers = self.config["training"]["num_workers"]
        segment_size = self.config["audio"]["segment_size"]
        window_config = self.config["window"]
        data_cfg = self.config["data"]
        label_col = data_cfg["label_column"]

        seed = self.config["experiment"]["seed"]
        val_fraction = data_cfg["val_fraction"]
        test_fraction = data_cfg["test_fraction"]

        if val_fraction <= 0:
            raise ValueError(f"data.val_fraction must be > 0; got {val_fraction}")
        if val_fraction + test_fraction > 1.0:
            raise ValueError(
                f"data.val_fraction + data.test_fraction must be <= 1.0; "
                f"got {val_fraction} + {test_fraction}"
            )
        if label_col not in df.columns:
            raise KeyError(
                f"data.label_column={label_col!r} not found in DataFrame. "
                f"Available: {sorted(df.columns)}. "
                f"Re-run the pipeline if the CSV predates canonicalization."
            )

        df = df.reset_index(drop=True).copy()

        # ── Build split units (individuals or recordings) ──────────────
        df["_split_unit"], using_individuals = build_split_units(
            df,
            split_by_individual=data_cfg["split_by_individual"],
            individual_cols=data_cfg["individual_id_columns"],
        )

        # ── Route classes with too few units to train-only ─────────────
        unit_per_class = df.groupby(label_col)["_split_unit"].nunique()
        # We need >= 2 units per class to guarantee train + val.
        min_units = max(2, int(np.ceil(1.0 / val_fraction)) + 1)
        eval_classes = unit_per_class[unit_per_class >= min_units].index
        rare_classes = unit_per_class[unit_per_class < min_units].index

        eval_df = df[df[label_col].isin(eval_classes)].copy()
        rare_df = df[df[label_col].isin(rare_classes)].copy()

        if len(rare_classes) > 0:
            unit_word = "individuals" if using_individuals else "recordings"
            print(
                f"⚠️  {len(rare_classes)} classes have <{min_units} "
                f"{unit_word}; routing them entirely to train "
                f"({len(rare_df)} rows)"
            )

        # ── Split eval classes by units ────────────────────────────────
        if len(eval_df) == 0:
            print(
                f"⚠️  All {len(rare_classes)} classes have <{min_units} "
                f"split units. Training without validation/test split."
            )
            train_df = rare_df.copy()
            val_df = eval_df.iloc[:0].copy()
            test_df = eval_df.iloc[:0].copy()
        else:
            rng = np.random.RandomState(seed)
            train_idx: List[int] = []
            val_idx: List[int] = []
            test_idx: List[int] = []

            for cls, group in eval_df.groupby(label_col):
                units = np.array(group["_split_unit"].unique())
                rng.shuffle(units)
                n = len(units)

                n_test = int(round(n * test_fraction)) if test_fraction > 0 else 0
                n_val = max(1, int(round(n * val_fraction)))

                # Guarantee at least 1 unit remains for train.
                while n_val + n_test >= n:
                    if n_test > 0:
                        n_test -= 1
                    elif n_val > 1:
                        n_val -= 1
                    else:
                        break

                val_units = set(units[:n_val])
                test_units = set(units[n_val : n_val + n_test]) if n_test > 0 else set()
                train_units = set(units[n_val + n_test :])

                train_idx.extend(
                    group.index[group["_split_unit"].isin(train_units)].tolist()
                )
                val_idx.extend(
                    group.index[group["_split_unit"].isin(val_units)].tolist()
                )
                test_idx.extend(
                    group.index[group["_split_unit"].isin(test_units)].tolist()
                )

            train_df = pd.concat([eval_df.loc[train_idx], rare_df], ignore_index=True)
            val_df = eval_df.loc[val_idx].copy()
            test_df = eval_df.loc[test_idx].copy()

            if len(val_df) == 0:
                warnings.warn(
                    "val split is empty after groupwise splitting. "
                    "Increase data.val_fraction or add more individuals "
                    "per class.",
                    stacklevel=2,
                )
            if test_fraction > 0 and len(test_df) == 0:
                warnings.warn(
                    "test split is empty after groupwise splitting. "
                    "Increase data.test_fraction or add more individuals "
                    "per class.",
                    stacklevel=2,
                )

        # ── Build datasets ─────────────────────────────────────────────
        spectrogram_dir = data_cfg.get("processed_npy_dir")
        mmap_spectrograms = bool(data_cfg.get("mmap_spectrograms", True))
        recording_id_col = data_cfg.get("recording_id_column", "rc_id")
        recording_id_fallback_col = data_cfg.get(
            "recording_id_fallback_column", "spectrogram_filename"
        )
        train_dataset = SupervisedBirdSongDataset(
            df=train_df,
            label_column=label_col,
            segment_size=segment_size,
            train=True,
            spec_aug_config=self._get_augmentation_config(),
            min_db=self.config["audio"]["min_db"],
            max_db=self.config["audio"]["max_db"],
            window_config=window_config,
            spectrogram_dir=spectrogram_dir,
            mmap_spectrograms=mmap_spectrograms,
        )

        self.label_to_idx = train_dataset.label_to_idx
        self.idx_to_label = train_dataset.idx_to_label
        self.class_names = [self.idx_to_label[i] for i in range(len(self.idx_to_label))]

        # Val/test always use sliding windows at stride=segment_size so
        # each recording contributes exactly ceil(T / segment_size)
        # deterministic windows. This matches how evaluate() aggregates.
        eval_window_config = {
            "strategy": "sliding",
            "stride": segment_size,
        }

        val_dataset = None
        if len(val_df) > 0:
            val_dataset = SupervisedBirdSongDataset(
                df=val_df,
                label_column=label_col,
                segment_size=segment_size,
                train=False,
                label_to_idx=self.label_to_idx,
                min_db=self.config["audio"]["min_db"],
                max_db=self.config["audio"]["max_db"],
                window_config=eval_window_config,
                return_recording_id=True,
                recording_id_column=recording_id_col,
                recording_id_fallback_column=recording_id_fallback_col,
                spectrogram_dir=spectrogram_dir,
                mmap_spectrograms=mmap_spectrograms,
            )

        test_dataset = None
        if len(test_df) > 0:
            test_dataset = SupervisedBirdSongDataset(
                df=test_df,
                label_column=label_col,
                segment_size=segment_size,
                train=False,
                label_to_idx=self.label_to_idx,
                min_db=self.config["audio"]["min_db"],
                max_db=self.config["audio"]["max_db"],
                window_config=eval_window_config,
                return_recording_id=True,
                recording_id_column=recording_id_col,
                recording_id_fallback_column=recording_id_fallback_col,
                spectrogram_dir=spectrogram_dir,
                mmap_spectrograms=mmap_spectrograms,
            )

        loader_kw = dict(
            batch_size=batch_size,
            num_workers=num_workers,
            pin_memory=(self.device.type == "cuda"),
            persistent_workers=num_workers > 0,
        )

        self.train_loader = DataLoader(train_dataset, shuffle=True, **loader_kw)

        self.val_loader = None
        if val_dataset is not None and len(val_dataset) > 0:
            self.val_loader = DataLoader(
                val_dataset,
                shuffle=False,
                collate_fn=supervised_val_collate_fn,
                **loader_kw,
            )

        self.test_loader = None
        if test_dataset is not None and len(test_dataset) > 0:
            self.test_loader = DataLoader(
                test_dataset,
                shuffle=False,
                collate_fn=supervised_val_collate_fn,
                **loader_kw,
            )

    # ── Model ──────────────────────────────────────────────────────────

    def _build_model(self):
        return SupervisedTransformer(
            config=self.config,
            device=str(self.device),
            num_classes=len(self.class_names),
        ).to(self.device)

    def _on_pre_train(self):
        (self.run_dir / "label_mappings.json").write_text(
            json.dumps(
                {
                    "label_to_idx": self.label_to_idx,
                    "idx_to_label": self.idx_to_label,
                },
                indent=2,
            )
        )
        if self.config["training"]["compile_model"]:
            self.model = torch.compile(self.model)

    def _print_train_init(self):
        super()._print_train_init()
        print(f"    Compiled:  {self.config['training']['compile_model']}")
        print(f"    Classes:   {len(self.class_names)}")
        print(
            f"    Test samples:  "
            f"{len(self.test_loader.dataset) if self.test_loader else 0}"
        )

    # ── Epochs ─────────────────────────────────────────────────────────

    def _train_epoch(self, epoch: int) -> Dict[str, float]:
        self.model.train()
        epochs = self.config["training"]["epochs"]
        loss_total = 0.0
        correct = 0
        total = 0
        grad_sum = 0.0
        n_grad_steps = 0
        skipped_steps = 0

        for batch_idx, (mel_segments, labels) in enumerate(
            tqdm(
                self.train_loader,
                desc=f"Epoch {epoch+1}/{epochs} [Train]",
                leave=False,
            )
        ):
            self.cb_runner.on_batch_begin(self, batch_idx, {"batch": batch_idx})
            mel_segments = mel_segments.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad(set_to_none=True)

            with self.precision.autocast():
                logits = self.model(mel_segments)
                loss = self.criterion(logits, labels)

            lr_used = self.optimizer.param_groups[0]["lr"]
            grad_norm = self._backward_and_step(loss)
            stepped = getattr(self, "_last_step_applied", True)
            if stepped and math.isfinite(grad_norm):
                grad_sum += grad_norm
                n_grad_steps += 1
            elif not stepped:
                skipped_steps += 1

            bs = labels.size(0)
            loss_total += loss.item() * bs
            correct += (torch.argmax(logits, dim=1) == labels).sum().item()
            total += bs

            self.cb_runner.on_batch_end(
                self,
                batch_idx,
                {
                    "loss": loss.item(),
                    "grad_norm": grad_norm,
                    "stepped": stepped,
                    "lr": lr_used,
                },
            )

        metrics = {
            "train_loss": loss_total / max(total, 1),
            "train_acc": correct / max(total, 1),
            "avg_grad_norm": (
                grad_sum / n_grad_steps if n_grad_steps > 0 else float("nan")
            ),
            "skipped_steps": skipped_steps,
            "train_total": total,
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
        all_logits, all_labels, all_rec_ids = [], [], []
        correct_window = 0
        total_windows = 0

        with torch.no_grad():
            for mel_segments, labels, recording_ids in tqdm(
                self.val_loader,
                desc=f"Epoch {epoch+1}/{epochs} [Val]",
                leave=False,
            ):
                mel_segments = mel_segments.to(self.device)
                labels = labels.to(self.device)
                with self.precision.autocast():
                    logits = self.model(mel_segments)
                preds = torch.argmax(logits, dim=1)
                correct_window += (preds == labels).sum().item()
                total_windows += labels.size(0)
                all_logits.append(logits.detach().cpu())
                all_labels.append(labels.cpu())
                all_rec_ids.extend(recording_ids)

        if total_windows == 0:
            return {}

        # ── Recording-level aggregation ────────────────────────────────
        all_logits_t = torch.cat(all_logits, dim=0)
        all_labels_t = torch.cat(all_labels, dim=0)
        _, rec_targets, rec_logits = aggregate_recordings(
            all_logits_t, all_labels_t, all_rec_ids
        )

        # Val loss uses plain CE (no label smoothing) so the number is
        # comparable across training configs.
        rec_loss = self.val_criterion(
            rec_logits.to(self.device), rec_targets.to(self.device)
        )

        rec_preds = rec_logits.argmax(dim=1)
        val_acc = (rec_preds == rec_targets).float().mean().item()
        val_window_acc = correct_window / total_windows

        # Top-5 on recording-level
        top5 = rec_logits.topk(min(5, rec_logits.size(1)), dim=1).indices
        val_top5 = (top5 == rec_targets.unsqueeze(1)).any(dim=1).float().mean().item()

        # Macro-F1 on recording-level
        try:
            val_macro_f1 = float(
                f1_score(
                    rec_targets.numpy(),
                    rec_preds.numpy(),
                    average="macro",
                    zero_division=0,
                )
            )
        except Exception:
            val_macro_f1 = float("nan")

        result = {
            "val_loss": rec_loss.item(),
            "val_acc": val_acc,
            "val_window_acc": val_window_acc,
            "val_top5_acc": val_top5,
            "val_macro_f1": val_macro_f1,
        }

        # ── Optional EMA smoothing for early stopping / checkpoints ────
        smoothing_window = self.config["training"]["smoothing_window"]
        if smoothing_window > 1:
            self.val_acc_history.append(val_acc)
            if len(self.val_acc_history) > smoothing_window:
                self.val_acc_history.pop(0)
            result["val_acc_smoothed"] = float(np.mean(self.val_acc_history))

        return result

    # ── Post-training evaluation ───────────────────────────────────────

    def _post_train(self) -> Dict[str, Any]:
        if self.test_loader is None or len(self.test_loader.dataset) == 0:
            print(
                "WARNING: Test set is empty "
                "(data.test_fraction=0 or all units routed to train). "
                "Skipping final evaluation."
            )
            return {
                "accuracy": 0.0,
                "macro_f1": 0.0,
                "weighted_f1": 0.0,
                "top5_accuracy": 0.0,
                "warning": "empty_test_set",
            }

        best_ckpt_path = self.run_dir / "checkpoint_best.pth"
        if not best_ckpt_path.exists():
            print("WARNING: No best checkpoint found. Using current model weights.")
        else:
            best_ckpt = torch.load(
                best_ckpt_path, map_location=self.device, weights_only=False
            )
            _unwrap_compile(self.model).load_state_dict(best_ckpt["model_state_dict"])

        return self._evaluate(self.model, self.test_loader, self.class_names)

    def _evaluate(
        self,
        model: nn.Module,
        test_loader: DataLoader,
        class_names: list,
    ) -> Dict:
        model.eval()
        data_cfg = self.config.get("data", {})
        exp_cfg = self.config.get("experiment", {})
        eval_metadata = {
            "split": "test",
            "seed": exp_cfg.get("seed"),
            "num_classes": len(class_names),
            "label_column": data_cfg.get("label_column"),
            "full_dataset": data_cfg.get("full_dataset"),
            "min_samples_per_species": data_cfg.get("min_samples_per_species"),
            "val_fraction": data_cfg.get("val_fraction"),
            "test_fraction": data_cfg.get("test_fraction"),
            "split_by_individual": data_cfg.get("split_by_individual"),
        }
        collector = MetricsCollector(
            self.run_dir, class_names, metadata=eval_metadata
        )
        all_logits, all_labels, all_rec_ids = [], [], []

        with torch.no_grad():
            for mel_segments, labels, recording_ids in tqdm(
                test_loader, desc="Evaluating", leave=False
            ):
                mel_segments = mel_segments.to(self.device)
                with self.precision.autocast():
                    logits = model(mel_segments)
                all_logits.append(logits.detach().cpu())
                all_labels.append(labels.cpu())
                all_rec_ids.extend(recording_ids)

        all_logits = torch.cat(all_logits, dim=0)
        all_labels = torch.cat(all_labels, dim=0)
        _, rec_targets, rec_logits = aggregate_recordings(
            all_logits, all_labels, all_rec_ids
        )

        probs = torch.softmax(rec_logits, dim=1).numpy()
        preds = rec_logits.argmax(dim=1).numpy()
        targets = rec_targets.numpy()

        collector.add_batch(preds, targets, probs)
        metrics = collector.compute_metrics()

        # Top-5 on recording-level (not part of MetricsCollector)
        top5 = rec_logits.topk(min(5, rec_logits.size(1)), dim=1).indices
        metrics["top5_accuracy"] = (
            (top5 == rec_targets.unsqueeze(1)).any(dim=1).float().mean().item()
        )

        collector.save_metrics_json()
        collector.plot_confusion_matrix()
        collector.plot_per_class_metrics()
        collector.generate_markdown_report()
        return metrics
