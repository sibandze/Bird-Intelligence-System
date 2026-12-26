# src/trainers/callbacks/sslknnevalcallback.py

"""Recording-level k-NN evaluation callback for SSL trainers.

Runs in ``on_validation_end`` (not ``on_epoch_end``) so that
``val_knn_acc`` / ``val_knn_macro_f1`` / ``val_knn_balanced_acc`` are
written into ``val_metrics`` *before*:

  * ``BaseTrainer._update_best``  (checkpoint selection / early stop)
  * ``BaseTrainer._step_scheduler``
  * ``BaseTrainer._build_logs``  → ``_print_epoch_summary``
  * any ``Callback.on_epoch_end`` consumer

This is what makes ``best_monitor = "val_knn_acc"`` work transparently
with the existing ``CheckpointCallback`` / ``EarlyStoppingCallback``.
"""

import logging

from src.evaluation.knn import evaluate_knn
from .base import Callback

logger = logging.getLogger(__name__)


class SSLKNNEvalCallback(Callback):
    """Evaluate frozen encoder representations using recording-level k-NN.

    Uses:
        * Fixed, unaugmented training reference dataset (labels only)
        * Fixed, unaugmented validation query dataset (labels only)
        * Recording-level mean-pooled embeddings
        * Cosine-similarity top-k with majority vote
    """

    def __init__(
        self,
        train_eval_loader,
        val_eval_loader,
        k: int = 20,
        every_n_epochs: int = 5,
        epochs: int = None,
        apply_layer_norm: bool = False,
    ):
        """
        Args:
            train_eval_loader: DataLoader yielding (x, y, rc_id) for the
                reference split. Must be non-empty.
            val_eval_loader: DataLoader yielding (x, y, rc_id) for the
                query split. Must be non-empty.
            k: Number of nearest neighbors for majority vote.
            every_n_epochs: Evaluate every N epochs (>= 1). Clamped to
                ``epochs`` when provided so ``--quick`` runs still see at
                least one k-NN evaluation.
            epochs: Total training epochs (optional; used only for the
                clamp warning).
        """
        if every_n_epochs < 1:
            raise ValueError(f"every_n_epochs must be >= 1, got {every_n_epochs}")
        if epochs is not None and every_n_epochs > epochs:
            logger.warning(
                "SSLKNNEvalCallback: every_n_epochs=%d > epochs=%d; "
                "clamping to epochs so k-NN runs at least once.",
                every_n_epochs,
                epochs,
            )
            every_n_epochs = max(1, epochs)

        self.train_eval_loader = train_eval_loader
        self.val_eval_loader = val_eval_loader
        self.k = k
        self.every_n_epochs = every_n_epochs
        self.apply_layer_norm = bool(apply_layer_norm)

        self._current_epoch: int = -1
        self._disabled = (
            train_eval_loader is None
            or val_eval_loader is None
            or len(getattr(train_eval_loader, "dataset", [])) == 0
            or len(getattr(val_eval_loader, "dataset", [])) == 0
        )
        if self._disabled:
            logger.info("SSLKNNEvalCallback: disabled (empty or None eval loaders)")

    def on_epoch_begin(self, trainer, epoch):
        self._current_epoch = epoch

    def on_validation_end(self, trainer, val_metrics):
        if self._disabled:
            return
        epoch = self._current_epoch
        if epoch < 0:
            # Defensive: on_validation_end before on_epoch_begin.
            logger.debug(
                "SSLKNNEvalCallback: on_validation_end before on_epoch_begin; "
                "skipping."
            )
            return
        if (epoch + 1) % self.every_n_epochs != 0:
            return

        try:
            metrics = evaluate_knn(
                model=trainer.model,
                train_loader=self.train_eval_loader,
                val_loader=self.val_eval_loader,
                device=trainer.device,
                k=self.k,
                apply_layer_norm=self.apply_layer_norm,
            )
        except Exception:
            logger.exception(
                "SSLKNNEvalCallback: k-NN evaluation failed at epoch %d; "
                "skipping (training continues).",
                epoch + 1,
            )
            return

        if not metrics:
            logger.info(
                "SSLKNNEvalCallback: k-NN evaluation returned no metrics "
                "(empty splits) at epoch %d; skipping.",
                epoch + 1,
            )
            return

        # Inject BEFORE _update_best / scheduler / logging see val_metrics.
        val_metrics.update(metrics)
        logger.info(
            "SSLKNNEvalCallback: epoch %d — val_knn_acc=%.4f  "
            "val_knn_macro_f1=%.4f  val_knn_balanced_acc=%.4f",
            epoch + 1,
            metrics["val_knn_acc"],
            metrics["val_knn_macro_f1"],
            metrics["val_knn_balanced_acc"],
        )
