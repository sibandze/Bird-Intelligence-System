# tests/test_bugfixes_handoff.py
"""Targeted regression tests for handoff bug fixes (Commits 1–3)."""

from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch
import warnings

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn

from src.data.datasets.ssl import SSLBirdSongDataset
from src.data.datasets.supervised import SupervisedBirdSongDataset
from src.data.process_audio import load_local_spectrogram
from src.data.splitting import build_split_units, groupwise_split
from src.evaluation.knn import evaluate_knn
from src.evaluation.metrics_collector import MetricsCollector
from src.models.encoder import Encoder
from src.models.init_utils import init_linear_and_layernorm
from src.models.ssl.simclr import SimCLR
from src.models.supervised_transformer import SupervisedTransformer
from src.trainers.callbacks.early_stopping import EarlyStoppingCallback
from src.trainers.precision import PrecisionManager
from src.trainers.scheduler import create_scheduler


def test_early_stopping_counts_eval_events_with_every_n_epochs():
    """patience=10 with every_n_epochs=5 should stop after 2 non-improving evals."""
    stopped = []
    trainer = SimpleNamespace(request_stop=lambda: stopped.append(True))
    cb = EarlyStoppingCallback(
        monitor="val_knn_acc",
        mode="max",
        patience=10,
        min_delta=0.0,
        below_lr=None,
        every_n_epochs=5,
    )
    assert cb.effective_patience == 2

    # Ep 5: first observation sets best
    cb.on_epoch_end(trainer, 4, {"val_knn_acc": 0.10})
    assert not stopped

    # Non-eval epochs ignored
    for ep in (5, 6, 7, 8):
        cb.on_epoch_end(trainer, ep, {})
    assert cb.patience_counter == 0
    assert not stopped

    # Ep 10: eval #1 without improvement
    cb.on_epoch_end(trainer, 9, {"val_knn_acc": 0.09})
    assert cb.patience_counter == 1
    assert not stopped

    # Ep 15: eval #2 without improvement -> triggers stop
    cb.on_epoch_end(trainer, 14, {"val_knn_acc": 0.08})
    assert cb.patience_counter == 2
    assert stopped == [True]


def test_early_stopping_rejects_invalid_every_n_epochs():
    with pytest.raises(ValueError):
        EarlyStoppingCallback(every_n_epochs=0)
    with pytest.raises(ValueError):
        EarlyStoppingCallback(every_n_epochs=True)


def test_load_local_spectrogram_uses_mmap_by_default(tmp_path: Path):
    arr = np.linspace(-80.0, 0.0, 128 * 256, dtype=np.float32).reshape(128, 256)
    npy_path = tmp_path / "spec.npy"
    np.save(npy_path, arr)

    loaded = load_local_spectrogram(npy_path)
    assert isinstance(loaded, np.memmap)
    assert loaded.shape == (128, 256)
    assert np.allclose(loaded, arr)

    eager = load_local_spectrogram(npy_path, mmap_mode=None)
    assert not isinstance(eager, np.memmap)
    assert np.allclose(eager, arr)


def test_ssl_dataset_loads_npy_once_per_pair_and_no_readonly_warning(tmp_path: Path):
    arr = np.linspace(-80.0, 0.0, 128 * 300, dtype=np.float32).reshape(128, 300)
    npy_path = tmp_path / "XC1.npy"
    np.save(npy_path, arr)

    df = pd.DataFrame(
        [
            {
                "rc_id": "XC1",
                "spectrogram_filename": "XC1.npy",
                "total_frames": 300,
                "canonical_species": "Sp A",
            }
        ]
    )

    ds = SSLBirdSongDataset(
        df=df,
        segment_size=128,
        min_db=-80.0,
        max_db=0.0,
        window_config={"strategy": "sliding", "stride": 128},
        train=False,
        apply_augmentation=False,
        spectrogram_dir=tmp_path,
        mmap_spectrograms=True,
    )

    with (
        patch(
            "src.data.datasets.base.load_local_spectrogram",
            wraps=load_local_spectrogram,
        ) as spy,
        warnings.catch_warnings(record=True) as caught,
    ):
        warnings.simplefilter("always")
        x1, x2 = ds[0]

    assert spy.call_count == 1
    assert spy.call_args.kwargs.get("mmap_mode") == "r"
    assert torch.allclose(x1, x2)
    assert x1.shape == (128, 128)
    assert not any("not writable" in str(w.message) for w in caught)


def test_groupwise_split_prevents_individual_leakage_and_holds_out_test():
    rows = []
    for sp in ("Sp A", "Sp B"):
        for ind in range(10):
            for rep in range(2):
                rows.append(
                    {
                        "rc_id": f"{sp}_{ind}_{rep}",
                        "canonical_species": sp,
                        "recordist": f"r{ind}",
                        "date": "2024-01-01",
                        "country": "BR",
                    }
                )
    df = pd.DataFrame(rows)

    tr, va, te, used_ind = groupwise_split(
        df,
        val_fraction=0.2,
        test_fraction=0.2,
        seed=42,
        split_by_individual=True,
        individual_cols=["recordist", "date", "country"],
        label_column="canonical_species",
    )
    assert used_ind is True
    assert len(tr) > 0 and len(va) > 0 and len(te) > 0
    assert len(tr) + len(va) + len(te) == len(df)

    # Check (species, individual) keys never overlap across splits.
    key = lambda d: set(zip(d["canonical_species"], d["recordist"]))
    assert key(tr).isdisjoint(key(va))
    assert key(tr).isdisjoint(key(te))
    assert key(va).isdisjoint(key(te))


def test_build_split_units_warns_on_missing_individual_columns():
    df = pd.DataFrame({"rc_id": ["a", "b"]})
    with pytest.warns(UserWarning, match="Falling back to per-recording split"):
        units, used = build_split_units(df, True, ["recordist", "date", "country"])
    assert used is False
    assert list(units) == ["0", "1"]


def test_simclr_nt_xent_runs_in_fp32_under_fp16_autocast():
    encoder = Encoder(
        n_mels=128,
        patch_size=25,
        embed_size=64,
        num_layers=1,
        heads=4,
        device="cpu",
        forward_expansion=2,
        dropout=0.0,
        norm_type="pre",
        max_len=20,
    )

    class _Pooled(nn.Module):
        def __init__(self, enc):
            super().__init__()
            self.enc = enc

        def forward(self, x):
            return self.enc(x)[:, 0]

        def get_output_dim(self):
            return 64

    model = SimCLR(encoder=_Pooled(encoder), temperature=0.07)
    z1 = torch.randn(8, 32, dtype=torch.float16)
    z2 = torch.randn(8, 32, dtype=torch.float16)
    loss = model.nt_xent_loss(z1, z2)
    assert loss.dtype == torch.float32
    assert torch.isfinite(loss)


def test_init_linear_and_layernorm_matches_supervised_and_ssl():
    audio_cfg = {"n_mels": 128, "segment_size": 100}
    model_cfg = {
        "embed_dim": 64,
        "num_layers": 2,
        "heads": 4,
        "patch_size": 25,
        "forward_expansion": 2,
        "dropout": 0.0,
        "norm_type": "pre",
        "init_std": 0.02,
    }
    torch.manual_seed(123)
    sup = SupervisedTransformer(
        {"audio": audio_cfg, "model": model_cfg},
        num_classes=5,
        device="cpu",
    )
    # Re-apply init with a fixed seed to verify exact parity of the init path
    # (SupervisedTransformer.__init__ consumes extra RNG draws constructing head).
    torch.manual_seed(999)
    init_linear_and_layernorm(sup.encoder.modules(), 0.02)

    enc = Encoder(
        n_mels=128,
        patch_size=25,
        embed_size=64,
        num_layers=2,
        heads=4,
        device="cpu",
        forward_expansion=2,
        dropout=0.0,
        norm_type="pre",
        max_len=(100 // 25) + 1 + 10,
    )
    torch.manual_seed(999)
    init_linear_and_layernorm(enc.modules(), 0.02)

    for (k1, v1), (k2, v2) in zip(
        sup.encoder.state_dict().items(), enc.state_dict().items()
    ):
        assert k1 == k2
        if "weight" in k1 and "norm" in k1:
            assert torch.allclose(v1, torch.ones_like(v1))
            assert torch.allclose(v1, v2), f"Mismatch in {k1}"
        elif "bias" in k1:
            assert torch.allclose(v1, torch.zeros_like(v1))
            assert torch.allclose(v1, v2), f"Mismatch in {k1}"
        elif "cls_token" not in k1 and "position_embeddings" not in k1:
            assert torch.allclose(v1, v2), f"Mismatch in {k1}"
            assert 0.01 < v1.std().item() < 0.03


def test_precision_get_scale_cpu_is_none():
    pm = PrecisionManager(enabled=False, device="cpu")
    assert pm.get_scale() is None


def test_reduce_on_plateau_respects_mode():
    param = nn.Parameter(torch.zeros(1))
    opt = torch.optim.SGD([param], lr=0.1)
    sched_max = create_scheduler(
        opt,
        scheduler_type="reduce_on_plateau",
        warmup_steps=0,
        total_steps=100,
        min_lr=1e-6,
        mode="max",
    )
    assert sched_max.mode == "max"
    with pytest.raises(ValueError):
        create_scheduler(
            opt,
            scheduler_type="reduce_on_plateau",
            warmup_steps=0,
            total_steps=100,
            min_lr=1e-6,
            mode="invalid",
        )


def test_metrics_collector_records_metadata_and_zero_support(tmp_path: Path):
    mc = MetricsCollector(
        tmp_path,
        class_names=["A", "B", "C"],
        metadata={"split": "test", "seed": 42},
    )
    mc.add_batch(np.array([0, 1, 0]), np.array([0, 1, 1]))
    metrics = mc.compute_metrics()
    assert metrics["metadata"] == {"split": "test", "seed": 42}
    assert metrics["num_classes"] == 3
    assert metrics["num_samples"] == 3
    assert metrics["zero_support_classes"] == ["C"]


def test_supervised_dataset_recording_id_fallback(tmp_path: Path):
    arr = np.zeros((128, 128), dtype=np.float32)
    np.save(tmp_path / "rec_001.npy", arr)
    df = pd.DataFrame(
        [
            {
                "spectrogram_filename": "rec_001.npy",
                "total_frames": 128,
                "canonical_species": "Sp A",
            }
        ]
    )
    ds = SupervisedBirdSongDataset(
        df=df,
        label_column="canonical_species",
        segment_size=128,
        min_db=-80.0,
        max_db=0.0,
        window_config={"strategy": "sliding", "stride": 128},
        train=False,
        return_recording_id=True,
        recording_id_column="rc_id",
        recording_id_fallback_column="spectrogram_filename",
        spectrogram_dir=tmp_path,
    )
    _, _, rid = ds[0]
    assert rid == "rec_001.npy"


def test_evaluate_knn_apply_layer_norm_option():
    class _FixedEncoder(nn.Module):
        def encode(self, x):
            return x  # [B, D]

    # Constant offset dominates cosine similarity without LayerNorm,
    # whereas LayerNorm centers each embedding and separates the classes.
    tr_batches = [
        (torch.tensor([[100.0, 100.0, 102.0, 98.0]]), ["Sp A"], ["r0"]),
        (torch.tensor([[100.0, 100.0, 98.0, 102.0]]), ["Sp B"], ["r1"]),
    ]
    va_batches = [
        (torch.tensor([[50.0, 50.0, 52.0, 48.0]]), ["Sp A"], ["v0"]),
        (torch.tensor([[50.0, 50.0, 48.0, 52.0]]), ["Sp B"], ["v1"]),
    ]
    m_ln = evaluate_knn(
        _FixedEncoder(),
        tr_batches,
        va_batches,
        device=torch.device("cpu"),
        k=1,
        apply_layer_norm=True,
    )
    assert m_ln["val_knn_acc"] == 1.0
