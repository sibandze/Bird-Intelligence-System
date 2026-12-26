# src/trainers/callbacks/early_stopping.py
import logging
import math
from typing import Any, Dict, Optional

import numpy as np

from .base import Callback

logger = logging.getLogger(__name__)


class EarlyStoppingCallback(Callback):
    """Stop training when a monitored metric stops improving.

    Args:
        monitor: Metric key in ``logs`` to track.
        mode: ``"min"`` or ``"max"``. Determines improvement direction.
        patience: Number of consecutive non-improving epochs before
            the stop request fires.
        min_delta: Minimum absolute change (in the monitored metric)
            required to count as an improvement. A change of exactly
            ``min_delta`` does not count. ``0.0`` (default) is the
            classic "any strict improvement resets patience".
        below_lr: If set, patience may only fire once
            ``logs["learning_rate_this_epoch"]`` is strictly below this
            value. Prevents early stopping during the high-LR plateau
            at the start of cosine schedules, where improvements are
            naturally sparse. ``None`` (default) disables the gate.

    The patience counter increments on any non-improving epoch. Once it
    reaches ``patience``, the LR gate (if set) is checked: if the
    current LR is still above ``below_lr``, the stop is deferred and a
    one-time info log is emitted. The counter is *not* reset — once LR
    decays below the threshold, the stop fires on the next epoch
    without waiting again.

    Improvement is measured against the actual best value seen (not
    ``best + min_delta``), which matches the Keras semantics: a series
    of sub-threshold improvements will eventually exhaust patience,
    and any single improvement exceeding ``min_delta`` resets it.
    """

    def __init__(
        self,
        monitor: str = "val_acc",
        mode: str = "max",
        patience: int = 15,
        min_delta: float = 0.0,
        below_lr: Optional[float] = None,
        every_n_epochs: int = 1,
    ):
        if mode not in {"min", "max"}:
            raise ValueError(f"mode must be 'min' or 'max', got {mode!r}")
        # `bool` is a subclass of `int`; reject it explicitly.
        if isinstance(patience, bool) or not isinstance(patience, int):
            raise ValueError(f"patience must be a positive integer, got {patience!r}")
        if patience <= 0:
            raise ValueError(f"patience must be positive, got {patience}")
        if isinstance(every_n_epochs, bool) or not isinstance(every_n_epochs, int):
            raise ValueError(
                f"every_n_epochs must be a positive integer, got {every_n_epochs!r}"
            )
        if every_n_epochs <= 0:
            raise ValueError(
                f"every_n_epochs must be positive, got {every_n_epochs}"
            )

        if isinstance(min_delta, bool) or not isinstance(min_delta, (int, float)):
            raise ValueError(
                f"min_delta must be a non-negative number, got {min_delta!r}"
            )
        if min_delta < 0:
            raise ValueError(f"min_delta must be >= 0, got {min_delta}")

        if below_lr is not None:
            if isinstance(below_lr, bool) or not isinstance(below_lr, (int, float)):
                raise ValueError(
                    f"below_lr must be a positive number or None, " f"got {below_lr!r}"
                )
            if below_lr <= 0:
                raise ValueError(f"below_lr must be > 0, got {below_lr}")

        self.monitor = monitor
        self.mode = mode
        self.patience = patience
        self.every_n_epochs = every_n_epochs
        self.effective_patience = math.ceil(patience / every_n_epochs)
        self.min_delta = float(min_delta)
        self.below_lr = float(below_lr) if below_lr is not None else None
        self.best_score: Optional[float] = None
        self.patience_counter = 0
        # Emit the deferral notice once per run, not once per epoch.
        self._deferred_warned = False

    def on_epoch_end(self, trainer, epoch: int, logs: Dict[str, Any]):
        score = logs.get(self.monitor)
        if score is None:
            return
        try:
            fv = float(score)
            if not np.isfinite(fv):
                return
        except (TypeError, ValueError):
            logger.warning("EarlyStopping: invalid %s=%r", self.monitor, score)
            return

        # First finite observation is always an improvement. After that,
        # require strictly > (max) or < (min) best ± min_delta.
        if self.best_score is None:
            improved = True
        elif self.mode == "max":
            improved = fv > self.best_score + self.min_delta
        else:
            improved = fv < self.best_score - self.min_delta

        if improved:
            self.best_score = fv
            self.patience_counter = 0
            return

        self.patience_counter += 1
        if self.patience_counter < self.effective_patience:
            return

        # ── Patience exhausted. Optional LR-phase gate. ────────────────
        if self.below_lr is not None:
            lr_now = logs.get("learning_rate_this_epoch")
            if lr_now is None:
                logger.warning(
                    "EarlyStopping: below_lr=%.2e set but "
                    "'learning_rate_this_epoch' missing from logs; "
                    "firing without the gate.",
                    self.below_lr,
                )
            else:
                try:
                    lr_val = float(lr_now)
                except (TypeError, ValueError):
                    logger.warning(
                        "EarlyStopping: cannot coerce "
                        "learning_rate_this_epoch=%r; firing without the gate.",
                        lr_now,
                    )
                    lr_val = None
                if lr_val is not None and np.isfinite(lr_val):
                    if lr_val >= self.below_lr:
                        if not self._deferred_warned:
                            logger.info(
                                "EarlyStopping: patience=%d exhausted at "
                                "epoch %d but LR=%.2e >= below_lr=%.2e; "
                                "deferring stop until the schedule decays.",
                                self.patience,
                                epoch + 1,
                                lr_val,
                                self.below_lr,
                            )
                            self._deferred_warned = True
                        return

        if self.every_n_epochs > 1:
            print(
                f"\n ⏹ Early stopping triggered! "
                f"No improvement in '{self.monitor}' for "
                f"{self.patience_counter} evals "
                f"(~{self.patience_counter * self.every_n_epochs} epochs, "
                f"patience={self.patience} epochs / every_n_epochs={self.every_n_epochs})."
            )
        else:
            print(
                f"\n ⏹ Early stopping triggered! "
                f"No improvement in '{self.monitor}' for {self.patience} epochs."
            )
        trainer.request_stop()

    def state_dict(self) -> Dict[str, Any]:
        return {
            "best_score": self.best_score,
            "patience_counter": self.patience_counter,
        }

    def load_state_dict(self, state_dict: Dict[str, Any]):
        if not isinstance(state_dict, dict) or not state_dict:
            return
        if "best_score" in state_dict:
            val = state_dict["best_score"]
            if val is None:
                self.best_score = None
            else:
                try:
                    fv = float(val)
                    if not np.isfinite(fv):
                        logger.warning(
                            "EarlyStopping: loaded non-finite best_score=%r, "
                            "resetting to None",
                            val,
                        )
                        self.best_score = None
                    else:
                        self.best_score = fv
                except (TypeError, ValueError):
                    logger.warning(
                        "EarlyStopping: invalid loaded best_score=%r, "
                        "resetting to None",
                        val,
                    )
                    self.best_score = None
        if "patience_counter" in state_dict:
            pc = state_dict["patience_counter"]
            try:
                pc_int = int(pc)
                if pc_int < 0:
                    raise ValueError
                self.patience_counter = pc_int
            except (TypeError, ValueError):
                logger.warning(
                    "EarlyStopping: invalid loaded patience_counter=%r, "
                    "resetting to 0",
                    pc,
                )
                self.patience_counter = 0
