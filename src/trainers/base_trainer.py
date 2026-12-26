# src/trainers/base_trainer.py

import random
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, Any, Optional, List

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from .precision import PrecisionManager
from .scheduler import create_scheduler, get_scheduler_step_frequency
from src.utils.memory_utils import get_gpu_memory_info
from .callbacks import Callback, CallbackRunner
import logging

logger = logging.getLogger(__name__)


class BaseTrainer(ABC):
    """
    Abstract base trainer implementing shared training infrastructure.

    Subclasses must set ``best_monitor`` and ``best_mode`` *before* calling
    ``super().__init__()``, then implement the five abstract methods.

    Abstract hooks
    --------------
    _get_default_callbacks  – callback list for this trainer type
    get_dataloaders         – build data loaders (must set self.train_loader / self.val_loader)
    _build_model            – construct and return the model
    _train_epoch            – one training epoch → dict of train metrics
    _validate_epoch         – one validation epoch → dict of val metrics

    Overridable hooks (sensible defaults)
    --------------------------------------
    _on_pre_train           – runs after checkpoint resume, before the epoch loop
    _post_train             – post-training work (e.g. test evaluation) → result dict
    _print_train_init       – startup banner
    _print_epoch_summary    – one-line per-epoch log
    get_wandb_metrics       – trainer-owned filter deciding what's a W&B metric

    Scheduler horizon (``training.t_max``)
    --------------------------------------
    ``training.t_max`` (integer or null) controls how many epochs the
    LR schedule runs before bottoming out at ``min_lr``. When ``null``,
    it defaults to ``training.epochs`` (matching historical behavior).

    Setting ``t_max < epochs`` lets the cosine complete before early
    stopping fires; the epoch loop continues at ``min_lr`` for any
    remaining epochs. This file guards the scheduler step so cosine
    does not oscillate back up past its horizon.

    Optimizer param groups
    ----------------------
    LayerNorm weights, all biases, and any parameter with
    ``dim() <= 1`` are placed in a no-decay group. Everything else
    gets ``training.weight_decay``. This is standard transformer
    practice and prevents LN γ from collapsing under strong decay.
    """

    _weight_decay_default: float = 1e-4

    wandb_exclude_keys: frozenset = frozenset(
        {
            "attempt",
            "run_id",
            "objective",
            "global_epoch",
            "train_total",
        }
    )

    def __init__(
        self,
        config: Dict[str, Any],
        run_dir: Path,
        callbacks: Optional[List[Callback]] = None,
    ):
        self.config = config
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(exist_ok=True, parents=True)

        # ── device & precision ──────────────────────────────────────────
        self.device = self._resolve_device(config["training"].get("device", "cuda"))
        self.precision = PrecisionManager(
            enabled=config["training"].get("mixed_precision", {}).get("enabled", True),
            device=self.device.type,
            use_bfloat16=config["training"]
            .get("mixed_precision", {})
            .get("use_bfloat16", False),
        )

        # ── git hash (for checkpoint provenance) ────────────────────────
        try:
            import subprocess

            self.git_hash = (
                subprocess.check_output(["git", "rev-parse", "HEAD"]).decode().strip()
            )
        except Exception:
            self.git_hash = None

        # ── best-metric tracking ────────────────────────────────────────
        if not hasattr(self, "best_monitor"):
            self.best_monitor = "val_loss"
        if not hasattr(self, "best_mode"):
            self.best_mode = "min"

        if self.best_mode not in {"min", "max"}:
            raise ValueError(
                f"best_mode must be 'min' or 'max', got {self.best_mode!r}"
            )
        if not isinstance(self.best_monitor, str) or not self.best_monitor.strip():
            raise ValueError(
                f"best_monitor must be a non-empty string, got {self.best_monitor!r}"
            )

        self.best_metric_value: Optional[float] = None
        self.best_epoch: Optional[int] = None
        self._has_best: bool = False

        self.trainer_state: Dict[str, Any] = {
            "best_metric": self.best_metric_value,
            "best_epoch": self.best_epoch,
            "attempt": 0,
            "run_id": self.run_dir.name,
            "scheduler_batch_step_count": 0,
            "scheduler_epoch_step_count": 0,
        }
        self.stop_training = False

        # Scheduler-horizon tracking; populated by _setup_scheduler().
        # Zero guards mean "unset" — step calls are guarded by the
        # specific subclass or by _setup_scheduler always running first.
        self._effective_warmup_steps: Optional[int] = None
        self._warmup_source: str = "uninitialized"
        self._scheduler_step_freq: str = "epoch"
        self._scheduler_t_max_epochs: Optional[int] = None
        self._scheduler_max_batch_steps: int = 0
        self._scheduler_max_epoch_steps: int = 0

        # ── callbacks ───────────────────────────────────────────────────
        if callbacks is None:
            callbacks = self._get_default_callbacks()
        self.cb_runner = CallbackRunner(callbacks)

    # ==================================================================
    # Public API
    # ==================================================================

    def request_stop(self):
        """Clean external API for callbacks to trigger early stopping."""
        self.stop_training = True

    def train(self, df) -> Dict[str, Any]:
        """Main training loop — template method calling subclass hooks."""
        self._set_seed()

        self.get_dataloaders(df)
        self.model = self._build_model()
        self._print_train_init()

        self._setup_optimizer()
        self._setup_scheduler()

        resume_epoch = self._resume_checkpoint()

        self._on_pre_train()

        self.cb_runner.on_train_begin(self)

        try:
            epochs = self.config["training"]["epochs"]
            self._last_train_metrics: Dict[str, float] = {}
            self._last_val_metrics: Dict[str, float] = {}

            for epoch in range(resume_epoch, epochs):
                if self.stop_training:
                    break

                if hasattr(self.train_loader.dataset, "set_epoch"):
                    self.train_loader.dataset.set_epoch(epoch)

                self.cb_runner.on_epoch_begin(self, epoch)
                epoch_start = time.time()

                learning_rate_this_epoch = self.optimizer.param_groups[0]["lr"]
                train_metrics = self._train_epoch(epoch)
                val_metrics = self._validate_epoch(epoch)

                # Callbacks (e.g. SSLKNNEvalCallback) may inject extra
                # metrics (val_knn_acc, …) that _update_best / checkpointing
                # / early stopping then see. Must run *before* _update_best.
                self.cb_runner.on_validation_end(self, val_metrics)

                self._update_best(val_metrics, epoch)
                self._step_scheduler(val_metrics)

                self._last_train_metrics = train_metrics
                self._last_val_metrics = val_metrics

                epoch_duration = time.time() - epoch_start
                logs = self._build_logs(
                    epoch,
                    train_metrics,
                    val_metrics,
                    epoch_duration,
                    learning_rate_this_epoch,
                )
                self._print_epoch_summary(logs)
                self.cb_runner.on_epoch_end(self, epoch, logs)

            results = self._post_train()
            self.results = results
            self.trainer_state["test_results"] = results
            return results
        finally:
            try:
                self.cb_runner.on_train_end(self)
            except Exception:
                logger.exception("on_train_end callback failed")

    # ==================================================================
    # Abstract — subclasses MUST implement
    # ==================================================================

    @abstractmethod
    def _get_default_callbacks(self) -> List[Callback]: ...

    @abstractmethod
    def get_dataloaders(self, df): ...

    @abstractmethod
    def _build_model(self) -> nn.Module: ...

    @abstractmethod
    def _train_epoch(self, epoch: int) -> Dict[str, float]: ...

    @abstractmethod
    def _validate_epoch(self, epoch: int) -> Dict[str, float]: ...

    # ==================================================================
    # Overridable hooks — sensible defaults
    # ==================================================================

    def _on_pre_train(self):
        """Called after model/scheduler/checkpoint setup, before the
        epoch loop."""

    def _post_train(self) -> Dict[str, Any]:
        return {}

    def _print_train_init(self):
        num_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(
            p.numel() for p in self.model.parameters() if p.requires_grad
        )
        print(f"\n>>> Initializing {self.__class__.__name__}:")
        print(f"    Run:       {self.run_dir}")
        print(f"    Device:    {self.device}")
        print(f"    Precision: {self.precision.precision_name()}")
        print(f"    Params:    {num_params:,} (Trainable: {trainable_params:,})")
        print(f"    Train samples: {len(self.train_loader.dataset)}")
        if getattr(self, "val_loader", None) is not None:
            print(f"    Val samples:   {len(self.val_loader.dataset)}")

    def _print_epoch_summary(self, logs: Dict[str, Any]):
        """One-line epoch log. Override for custom formatting."""

        def _fmt(v, fmt=".4f"):
            if v is None:
                return "N/A"
            try:
                fv = float(v)
                if not np.isfinite(fv):
                    return "N/A"
                return format(fv, fmt)
            except (TypeError, ValueError):
                return str(v)

        best_str = (
            f"{self.best_metric_value:.4f} (ep {self.best_epoch})"
            if self._has_best
            else "None (no best yet)"
        )

        parts = [
            f"Epoch {logs['epoch']}/{self.config['training']['epochs']}",
            f"{logs['epoch_time_sec']:.1f}s",
            f"Train Loss: {_fmt(logs.get('train_loss'))}",
        ]
        if "train_acc" in logs:
            parts.append(f"Train Acc (window): {_fmt(logs['train_acc'])}")
        elif "train_contrastive_acc" in logs:
            parts.append(f"Train Cont Acc: {_fmt(logs['train_contrastive_acc'])}")

        if "val_loss" in logs:
            parts.append(f"Val Loss: {_fmt(logs['val_loss'])}")
        if "val_acc" in logs:
            parts.append(f"Val Acc (recording): {_fmt(logs['val_acc'])}")
        if "val_top5_acc" in logs:
            parts.append(f"Val Top5: {_fmt(logs['val_top5_acc'])}")
        if "val_macro_f1" in logs:
            parts.append(f"Val F1: {_fmt(logs['val_macro_f1'])}")
        if "val_acc_smoothed" in logs:
            parts.append(f"Val Acc (smoothed): {_fmt(logs['val_acc_smoothed'])}")
        if "val_window_acc" in logs:
            parts.append(f"Val Win Acc (window): {_fmt(logs['val_window_acc'])}")
        if "val_contrastive_acc" in logs:
            parts.append(f"Val Cont Acc: {_fmt(logs['val_contrastive_acc'])}")
        if "val_knn_acc" in logs:
            parts.append(f"Val kNN Acc: {_fmt(logs['val_knn_acc'])}")
        if "val_knn_macro_f1" in logs:
            parts.append(f"Val kNN F1: {_fmt(logs['val_knn_macro_f1'])}")

        if not any(
            k in logs
            for k in (
                "val_loss",
                "val_acc",
                "val_window_acc",
                "val_contrastive_acc",
                "val_knn_acc",
            )
        ):
            parts.append("Val: N/A")

        parts.append(f"Best: {best_str}")
        parts.append(f"LR: {_fmt(logs.get('learning_rate_this_epoch'), '.2e')}")

        print(" | ".join(parts))

    # ==================================================================
    # Shared infrastructure
    # ==================================================================

    def get_wandb_metrics(self, logs: Dict[str, Any]) -> Dict[str, Any]:
        """Trainer-owned filter: which keys from ``logs`` are W&B metrics."""
        epoch = logs.get("epoch")
        if epoch is None:
            raise ValueError("logs must contain 1-indexed 'epoch' for W&B logging")
        return {
            k: v
            for k, v in logs.items()
            if k not in self.wandb_exclude_keys and v is not None
        }

    def _resolve_device(self, requested: str) -> torch.device:
        """Resolve ``requested`` to an actual device, honoring explicit
        ``cpu`` / ``mps`` and only falling back when truly unavailable."""
        requested = str(requested).lower()
        if requested == "cuda":
            if torch.cuda.is_available():
                return torch.device("cuda")
            logger.warning("CUDA requested but not available; using CPU")
            return torch.device("cpu")
        if requested == "mps":
            mps_ok = (
                hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
            )
            if mps_ok:
                return torch.device("mps")
            logger.warning("MPS requested but not available; using CPU")
            return torch.device("cpu")
        return torch.device(requested)

    def _set_seed(self):
        seed = self.config.get("experiment", {}).get("seed")
        if seed is None:
            return
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    def _get_augmentation_config(self) -> Dict:
        aug = self.config.get("augmentation", {})
        return {
            "enabled": aug.get("enabled", True),
            "prob": aug.get("prob", 0.5),
            "num_freq_masks": aug.get("num_freq_masks", 2),
            "freq_mask_param": aug.get("freq_mask_param", 6),
            "num_time_masks": aug.get("num_time_masks", 2),
            "time_mask_param": aug.get("time_mask_param", 10),
        }

    def _setup_optimizer(self):
        """Create AdamW with parameter groups split by decay policy.

        LayerNorm weights, all biases, and any parameter with
        ``dim() <= 1`` are placed in a no-decay group. Everything else
        uses ``training.weight_decay``. Standard transformer practice —
        prevents LN γ collapse under strong L2.
        """
        weight_decay = float(
            self.config["training"].get("weight_decay", self._weight_decay_default)
        )

        decay_params: List[nn.Parameter] = []
        no_decay_params: List[nn.Parameter] = []
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            if param.dim() <= 1 or "norm" in name.lower():
                no_decay_params.append(param)
            else:
                decay_params.append(param)

        if not decay_params and not no_decay_params:
            raise RuntimeError(
                "Model has no trainable parameters; cannot build optimizer."
            )

        param_groups = []
        if decay_params:
            param_groups.append({"params": decay_params, "weight_decay": weight_decay})
        if no_decay_params:
            param_groups.append({"params": no_decay_params, "weight_decay": 0.0})

        self.optimizer = optim.AdamW(
            param_groups,
            lr=self.config["training"]["learning_rate"],
        )

        n_decay = sum(p.numel() for p in decay_params)
        n_no_decay = sum(p.numel() for p in no_decay_params)
        print(
            f"    Optimizer: AdamW | "
            f"decay: {len(decay_params)} tensors ({n_decay:,} params) "
            f"@ wd={weight_decay} | "
            f"no_decay: {len(no_decay_params)} tensors "
            f"({n_no_decay:,} params)"
        )

    def _setup_scheduler(self):
        """Create LR scheduler from config.

        Required keys:
            training.epochs          – positive int (loop horizon)
            training.warmup_epochs   – non-negative number (int or float)
            training.scheduler_type  – optional, default "cosine"
            training.min_lr          – optional, default 1e-6
            training.t_max           – optional; scheduler horizon in
                                       epochs. ``None`` → uses
                                       ``training.epochs``.
        """
        epochs = self.config["training"]["epochs"]
        if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs <= 0:
            raise ValueError("training.epochs must be a positive integer")

        steps_per_epoch = len(self.train_loader)
        if steps_per_epoch <= 0:
            raise ValueError("Training DataLoader must contain at least one batch")

        # ── t_max: scheduler horizon ───────────────────────────────────
        t_max_cfg = self.config["training"].get("t_max")
        if t_max_cfg is None:
            t_max_epochs = epochs
        else:
            if (
                isinstance(t_max_cfg, bool)
                or not isinstance(t_max_cfg, int)
                or t_max_cfg <= 0
            ):
                raise ValueError(
                    f"training.t_max must be a positive int or null; "
                    f"got {t_max_cfg!r}"
                )
            t_max_epochs = t_max_cfg

        total_steps = steps_per_epoch * t_max_epochs

        # ── warmup ─────────────────────────────────────────────────────
        warmup_epochs = self.config["training"]["warmup_epochs"]
        if isinstance(warmup_epochs, bool) or not isinstance(
            warmup_epochs, (int, float)
        ):
            raise ValueError(
                f"training.warmup_epochs must be a number; got {warmup_epochs!r}"
            )
        if warmup_epochs < 0:
            raise ValueError("training.warmup_epochs must be >= 0")

        warmup_steps = int(round(float(warmup_epochs) * steps_per_epoch))
        warmup_source = f"warmup_epochs={warmup_epochs}"

        if total_steps <= 1:
            warmup_steps = 0
            warmup_source += " (disabled: total_steps<=1)"
        elif warmup_steps >= total_steps:
            old = warmup_steps
            warmup_steps = max(1, total_steps // 10)
            logger.warning(
                "warmup_steps (%d) >= total_steps (%d); capping warmup to %d.",
                old,
                total_steps,
                warmup_steps,
            )
            warmup_source += " (capped)"

        self._effective_warmup_steps = warmup_steps
        self._warmup_source = warmup_source

        scheduler_type = self.config["training"].get("scheduler_type", "cosine")
        self.scheduler = create_scheduler(
            optimizer=self.optimizer,
            scheduler_type=scheduler_type,
            warmup_steps=warmup_steps,
            total_steps=total_steps,
            min_lr=self.config["training"].get("min_lr", 1e-6),
            mode=self.best_mode,
        )
        self._scheduler_step_freq = get_scheduler_step_frequency(scheduler_type)

        # ── horizon guards ─────────────────────────────────────────────
        # Prevent stepping past the schedule end. Without this, cosine
        # would oscillate back up when training continues past t_max.
        self._scheduler_t_max_epochs = t_max_epochs
        self._scheduler_max_batch_steps = total_steps
        self._scheduler_max_epoch_steps = t_max_epochs
        self.trainer_state["scheduler_batch_step_count"] = 0
        self.trainer_state["scheduler_epoch_step_count"] = 0

        if t_max_epochs == epochs:
            t_max_str = f"t_max={t_max_epochs} (=epochs)"
        else:
            t_max_str = (
                f"t_max={t_max_epochs} (epochs={epochs}, "
                f"LR holds at min_lr afterwards)"
            )
        print(
            f"    Scheduler: {scheduler_type} | {t_max_str} | "
            f"Warmup: {warmup_steps} steps (from {warmup_source}) | "
            f"Total: {total_steps} steps"
        )

    def _resume_checkpoint(self) -> int:
        path = self.run_dir / "checkpoint_last.pth"
        if not path.exists():
            return 0

        print(f"    ↻ Resuming from {path.name}")
        ckpt = torch.load(path, map_location=self.device, weights_only=False)

        ckpt_git = ckpt.get("git_commit")
        curr_git = getattr(self, "git_hash", None)
        if ckpt_git and curr_git and ckpt_git != curr_git:
            logger.warning(
                "Git hash mismatch on resume: checkpoint=%s current=%s. "
                "Resuming across code changes can cause architecture "
                "mismatches, optimizer/scheduler incompatibility, and "
                "non-reproducible metrics. Start fresh if you changed "
                "model or training code.",
                ckpt_git[:8],
                curr_git[:8],
            )
        elif ckpt_git is None and curr_git is not None:
            logger.warning(
                "Checkpoint has no git_commit; current git=%s. "
                "Cannot verify code compatibility on resume.",
                curr_git[:8],
            )

        self.model.load_state_dict(ckpt["model_state_dict"])
        self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if self.scheduler and ckpt.get("scheduler_state_dict"):
            self.scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if ckpt.get("precision_state_dict"):
            self.precision.load_state_dict(ckpt["precision_state_dict"])
        if "callbacks_state_dict" in ckpt:
            self.cb_runner.load_state_dict(ckpt["callbacks_state_dict"])

        if "torch_rng_state" in ckpt:
            torch.set_rng_state(ckpt["torch_rng_state"])
        if ckpt.get("cuda_rng_state") and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(ckpt["cuda_rng_state"])
        if ckpt.get("numpy_rng_state") is not None:
            np.random.set_state(ckpt["numpy_rng_state"])
        if ckpt.get("python_rng_state") is not None:
            random.setstate(ckpt["python_rng_state"])

        if "trainer_state" in ckpt:
            self.trainer_state.update(ckpt["trainer_state"])
            self.best_metric_value = self.trainer_state.get("best_metric")
            self.best_epoch = self.trainer_state.get("best_epoch")
            self._has_best = (
                self.best_metric_value is not None and self.best_epoch is not None
            )

        self.trainer_state["attempt"] = self.trainer_state.get("attempt", 0) + 1

        resume_epoch = ckpt["epoch"]
        print(
            f"    ✓ Resumed after {resume_epoch} epoch(s) — "
            f"starting epoch {resume_epoch + 1} "
            f"(attempt {self.trainer_state['attempt']})"
        )
        return resume_epoch

    def _backward_and_step(self, loss: torch.Tensor) -> float:
        """Shared backward → clip → step. Returns grad norm."""
        self.precision.scale_loss(loss).backward()
        self.precision.unscale_gradients(self.optimizer)

        grad_clip = self.config["training"].get("gradient_clip")
        grad_norm = torch.nn.utils.clip_grad_norm_(
            self.model.parameters(),
            max_norm=grad_clip if grad_clip is not None else float("inf"),
        ).item()

        stepped = self.precision.step(self.optimizer)
        self._last_step_applied = bool(stepped)

        if stepped and self.scheduler and self._scheduler_step_freq == "batch":
            count = self.trainer_state["scheduler_batch_step_count"]
            if (
                self._scheduler_max_batch_steps <= 0
                or count < self._scheduler_max_batch_steps
            ):
                self.scheduler.step()
                self.trainer_state["scheduler_batch_step_count"] = count + 1

        return grad_norm

    def _update_best(self, val_metrics: Dict[str, float], epoch: int) -> bool:
        current = val_metrics.get(self.best_monitor)
        if current is None:
            return False
        try:
            c = float(current)
            if not np.isfinite(c):
                return False
        except (TypeError, ValueError):
            return False

        if not self._has_best:
            improved = True
        else:
            improved = (self.best_mode == "min" and c < self.best_metric_value) or (
                self.best_mode == "max" and c > self.best_metric_value
            )

        if improved:
            self.best_metric_value = c
            self.best_epoch = epoch + 1
            self._has_best = True
            self.trainer_state["best_metric"] = self.best_metric_value
            self.trainer_state["best_epoch"] = self.best_epoch
            self.trainer_state[self.best_monitor] = self.best_metric_value
            # Record raw metrics alongside smoothed/monitored value at best epoch.
            for key, state_key in (
                ("val_acc", "best_val_acc_raw"),
                ("val_macro_f1", "best_val_macro_f1"),
                ("val_knn_acc", "best_val_knn_acc"),
            ):
                if key in val_metrics and val_metrics[key] is not None:
                    self.trainer_state[state_key] = val_metrics[key]
        return improved

    def _step_scheduler(self, val_metrics: Dict[str, float]):
        """Epoch-level scheduler step (if configured)."""
        if not self.scheduler or self._scheduler_step_freq != "epoch":
            return

        if isinstance(self.scheduler, optim.lr_scheduler.ReduceLROnPlateau):
            monitor = self.best_monitor
            monitor_val = val_metrics.get(monitor)
            if monitor_val is None:
                logger.warning(
                    "ReduceLROnPlateau: monitor %r missing; skipping step",
                    monitor,
                )
                return
            try:
                v = float(monitor_val)
                if not np.isfinite(v):
                    logger.warning(
                        "ReduceLROnPlateau: non-finite %r=%r, skipping",
                        monitor,
                        monitor_val,
                    )
                    return
            except (TypeError, ValueError) as e:
                logger.warning(
                    "ReduceLROnPlateau: monitor %r conversion failed "
                    "(%s=%r); skipping step",
                    monitor,
                    type(e).__name__,
                    monitor_val,
                )
                return
            self.scheduler.step(v)
        else:
            count = self.trainer_state["scheduler_epoch_step_count"]
            if (
                self._scheduler_max_epoch_steps > 0
                and count >= self._scheduler_max_epoch_steps
            ):
                return
            self.scheduler.step()
            self.trainer_state["scheduler_epoch_step_count"] = count + 1

    def _build_logs(
        self,
        epoch: int,
        train_metrics: Dict[str, float],
        val_metrics: Dict[str, float],
        epoch_duration: float,
        learning_rate_this_epoch: float,
    ) -> Dict[str, Any]:
        logs: Dict[str, Any] = {}
        logs.update(train_metrics)
        logs.update(val_metrics)

        logs.update(
            {
                "epoch": epoch + 1,
                "attempt": self.trainer_state["attempt"],
                "run_id": self.trainer_state["run_id"],
                "objective": self.trainer_state.get("objective", "unknown"),
                "learning_rate_this_epoch": learning_rate_this_epoch,
                "learning_rate_next": self.optimizer.param_groups[0]["lr"],
                "epoch_time_sec": epoch_duration,
                "best_metric": self.best_metric_value,
                "best_epoch": self.best_epoch,
            }
        )

        train_total = train_metrics.get("train_total", 0)
        if train_total > 0:
            logs["samples_per_sec"] = train_total / max(epoch_duration, 1e-9)

        logs.update(get_gpu_memory_info(self.device))
        return logs
