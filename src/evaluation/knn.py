# src/evaluation/knn.py

"""Recording-level k-NN evaluation on encoder embeddings.

Used by ``SSLKNNEvalCallback`` to score SimCLR checkpoints using a
label-bearing eval subset. Embeddings are mean-pooled per recording
(``rc_id``), L2-normalized AFTER pooling, then classified by
cosine-similarity k-NN against the reference (train-eval) split.
"""

from typing import Iterable, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score


def _to_pylist(v) -> list:
    if isinstance(v, torch.Tensor):
        return v.detach().cpu().tolist()
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, (list, tuple)):
        return list(v)
    return [v]


@torch.inference_mode()
def extract_embeddings(
    model: nn.Module,
    loader: Iterable,
    device: torch.device,
    *,
    apply_layer_norm: bool = False,
):
    """Return (embeddings, labels, recording_ids) as numpy arrays.

    ``model`` is temporarily switched to eval mode and restored in a
    ``finally`` block. Each batch must be ``(x, y, rc_id)``.

    Prefers ``model.encode`` when present (PooledTransformerEncoder
    exposes it), otherwise falls back to ``model.encoder`` or ``model``.
    """
    was_training = model.training
    model.eval()
    embs: list = []
    labs: list = []
    rids: list = []
    try:
        encode = getattr(model, "encode", None)
        if encode is None:
            encoder = getattr(model, "encoder", None)
            encode = encoder if encoder is not None else model

        for x, y, rc_id in loader:
            x = x.to(device, non_blocking=True)
            out = encode(x)
            if isinstance(out, tuple):
                out = out[0]
            if apply_layer_norm:
                out = F.layer_norm(out.float(), (out.shape[-1],))
            embs.append(out.detach().cpu().float().numpy())
            labs.extend(_to_pylist(y))
            rids.extend(_to_pylist(rc_id))
    finally:
        if was_training:
            model.train()

    if not embs:
        return (
            np.zeros((0, 0), dtype=np.float32),
            np.array([], dtype=object),
            np.array([], dtype=object),
        )
    return np.concatenate(embs, axis=0), np.asarray(labs), np.asarray(rids)


def aggregate_embeddings_by_recording(
    embeddings: np.ndarray,
    labels: Sequence,
    recording_ids: Sequence,
):
    """Mean-pool window embeddings per recording.

    Returns (rec_embs, rec_labels, rec_ids) with one entry per unique
    recording id, preserving first-seen order. Caller is responsible for
    the invariant "one label per recording id"; the last label seen wins
    if violated.
    """
    if embeddings.size == 0:
        return embeddings, np.asarray(labels), np.asarray(recording_ids)

    order: dict = {}
    sums: dict = {}
    counts: dict = {}
    lab_by_rid: dict = {}
    for i, rid in enumerate(recording_ids):
        if rid not in order:
            order[rid] = len(order)
        sums[rid] = sums.get(rid, 0.0) + embeddings[i]
        counts[rid] = counts.get(rid, 0) + 1
        lab_by_rid[rid] = labels[i]

    rids = sorted(order, key=order.get)
    rec_embs = np.stack([sums[r] / counts[r] for r in rids], axis=0)
    rec_labels = np.asarray([lab_by_rid[r] for r in rids])
    return rec_embs, rec_labels, np.asarray(rids)


def _safe_l2(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return x / n


@torch.inference_mode()
def evaluate_knn(
    model: nn.Module,
    train_loader: Iterable,
    val_loader: Iterable,
    device: torch.device,
    k: int = 5,
    *,
    l2_normalize: bool = True,
    apply_layer_norm: bool = False,
) -> dict:
    """Recording-level k-NN accuracy / macro-F1 / balanced accuracy.

    Normalization happens AFTER recording-level aggregation so the
    similarity is between normalized *recording* embeddings — a clearly
    defined "cosine similarity of mean-pooled window embeddings".

    When ``apply_layer_norm`` is true, a parameter-free LayerNorm is
    applied to each window embedding before aggregation (useful for
    Pre-LN transformer CLS tokens without altering encoder state dicts).

    Returns a dict with keys ``val_knn_acc``, ``val_knn_macro_f1``,
    ``val_knn_balanced_acc``. Returns an empty dict when either split
    is empty (e.g. no labeled recordings available).
    """
    tr_emb, tr_lab, tr_rid = extract_embeddings(
        model, train_loader, device, apply_layer_norm=apply_layer_norm
    )
    va_emb, va_lab, va_rid = extract_embeddings(
        model, val_loader, device, apply_layer_norm=apply_layer_norm
    )

    if tr_emb.size == 0 or va_emb.size == 0:
        return {}

    ref_e, ref_y, _ = aggregate_embeddings_by_recording(tr_emb, tr_lab, tr_rid)
    qry_e, qry_y, _ = aggregate_embeddings_by_recording(va_emb, va_lab, va_rid)

    if len(ref_e) == 0 or len(qry_e) == 0:
        return {}

    ref_e = np.asarray(ref_e, dtype=np.float32)
    qry_e = np.asarray(qry_e, dtype=np.float32)

    if l2_normalize:
        ref_e = _safe_l2(ref_e)
        qry_e = _safe_l2(qry_e)

    sims = qry_e @ ref_e.T  # cosine similarity of *recording* embeddings
    kk = int(min(max(k, 1), len(ref_e)))
    topk = np.argpartition(-sims, kth=kk - 1, axis=1)[:, :kk]

    preds = np.empty(len(qry_e), dtype=object)
    for i, idxs in enumerate(topk):
        # Sort neighbors by descending similarity: determines both the
        # ordering used to build the vote histogram and the tie-break
        # (the tied class with the higher-similarity member wins).
        sorted_idxs = sorted(idxs, key=lambda j: -sims[i, j])
        votes: dict = {}
        for j in sorted_idxs:
            cls = ref_y[j]
            votes[cls] = votes.get(cls, 0) + 1
        # max() on dict preserves insertion order on ties → earliest class
        # (highest-similarity member) wins.
        preds[i] = max(votes, key=lambda c: votes[c])

    y_true = np.asarray(qry_y)
    y_pred = np.asarray(preds)

    return {
        "val_knn_acc": float(accuracy_score(y_true, y_pred)),
        "val_knn_macro_f1": float(
            f1_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "val_knn_balanced_acc": float(balanced_accuracy_score(y_true, y_pred)),
    }
