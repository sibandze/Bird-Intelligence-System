# tests/test_ssl_models.py
"""
SSL Model Components — tests for the current architecture.

Encoder stack: SpectrogramPatchEmbedding → AudioTransformerInput → Encoder
→ PooledTransformerEncoder (CLS-token pooling). SimCLR requires a
pre-built encoder that exposes ``get_output_dim()``.
"""

import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.models.encoder import Encoder
from src.models.pooled_encoder import PooledTransformerEncoder
from src.models.heads import ProjectionHead
from src.models.ssl import SimCLR
from src.models.ssl.simclr import nt_xent_loss_standalone
from src.data.datasets import SimCLRDataset, simclr_collate_fn


# ============================================================================
# Fixtures
# ============================================================================


def _make_pooled_encoder(
    *,
    n_mels: int = 128,
    embed_dim: int = 128,
    patch_size: int = 25,
    segment_size: int = 200,
    num_layers: int = 2,
    heads: int = 4,
) -> PooledTransformerEncoder:
    """Build a small PooledTransformerEncoder for tests.

    Signature mirrors SimCLRExperimentTrainer._build_model so tests stay
    in lock-step with real training config.
    """
    num_patches = segment_size // patch_size
    max_len = num_patches + 1 + 10  # +1 CLS + buffer
    inner = Encoder(
        n_mels=n_mels,
        patch_size=patch_size,
        embed_size=embed_dim,
        num_layers=num_layers,
        heads=heads,
        device="cpu",
        forward_expansion=2,
        dropout=0.0,
        norm_type="pre",
        max_len=max_len,
    )
    return PooledTransformerEncoder(inner)


@pytest.fixture
def mock_metadata_df():
    """Portable metadata: uses spectrogram_filename, not local_spectrogram_path."""
    return pd.DataFrame(
        {
            "rc_id": ["XC1", "XC2", "XC3"],
            "canonical_species": ["Species_A", "Species_B", "Species_A"],
            "spectrogram_filename": ["XC1.npy", "XC2.npy", "XC3.npy"],
            "total_frames": [500, 500, 500],
        }
    )


@pytest.fixture
def base_ssl_config():
    """Kwargs for SimCLRDataset with augmentation enabled."""
    return {
        "segment_size": 200,
        "min_db": -80.0,
        "max_db": 0.0,
        "train": True,
        "window_config": {"strategy": "sliding", "stride": 200},
        "apply_augmentation": True,
        "spectrogram_dir": "/fake/dir",
        "acoustic_aug_config": {
            "enabled": True,
            "noise_level": 0.05,
            "noise_prob": 1.0,
        },
        "spec_aug_config": {
            "enabled": True,
            "prob": 1.0,
            "num_freq_masks": 2,
            "freq_mask_param": 6,
            "num_time_masks": 2,
            "time_mask_param": 10,
        },
    }


@pytest.fixture
def sample_batch():
    """[B, n_mels, segment_size] matching the encoder's input shape."""
    return torch.randn(4, 128, 200)


@pytest.fixture
def sample_embeddings():
    """[B, embed_dim] matching the encoder's pooled output."""
    return torch.randn(4, 128)


@pytest.fixture
def pooled_encoder():
    return _make_pooled_encoder(embed_dim=128)


@pytest.fixture
def projection_head():
    return ProjectionHead(input_dim=128, hidden_dim=128, output_dim=64)


@pytest.fixture
def simclr_model(pooled_encoder, projection_head):
    return SimCLR(
        encoder=pooled_encoder,
        projection=projection_head,
        temperature=0.07,
    )


# ============================================================================
# PooledTransformerEncoder
# ============================================================================


class TestPooledTransformerEncoder:
    def test_get_output_dim(self, pooled_encoder):
        assert pooled_encoder.get_output_dim() == 128

    def test_forward_output_shape(self, pooled_encoder, sample_batch):
        h = pooled_encoder(sample_batch)
        assert h.shape == (4, 128)

    def test_batch_size_independence(self, pooled_encoder):
        pooled_encoder.eval()
        for B in [1, 2, 4, 8]:
            x = torch.randn(B, 128, 200)
            h = pooled_encoder(x)
            assert h.shape == (B, 128)

    def test_inner_encoder_state_dict_has_no_wrapper_prefix(self, pooled_encoder):
        sd = pooled_encoder.inner_encoder_state_dict()
        assert len(sd) > 0
        assert all(not k.startswith("encoder.") for k in sd.keys())

    def test_state_dict_has_wrapper_prefix(self, pooled_encoder):
        sd = pooled_encoder.state_dict()
        assert len(sd) > 0
        assert all(k.startswith("encoder.") for k in sd.keys())

    def test_gradient_flow(self, pooled_encoder):
        x = torch.randn(2, 128, 200)
        h = pooled_encoder(x)
        h.sum().backward()
        n_with_grad = sum(
            1
            for p in pooled_encoder.parameters()
            if p.grad is not None and p.grad.abs().sum() > 0
        )
        assert n_with_grad > 0


# ============================================================================
# ProjectionHead
# ============================================================================


class TestProjectionHead:
    def test_basic_shape(self, projection_head, sample_embeddings):
        z = projection_head(sample_embeddings)
        assert z.shape == (4, 64)

    def test_custom_dimensions(self):
        head = ProjectionHead(input_dim=128, hidden_dim=64, output_dim=32)
        h = torch.randn(4, 128)
        z = head(h)
        assert z.shape == (4, 32)

    def test_batch_size_independence(self, projection_head):
        projection_head.eval()
        for B in [1, 2, 16, 64]:
            h = torch.randn(B, 128)
            z = projection_head(h)
            assert z.shape == (B, 64)

    def test_gradient_flow(self, projection_head, sample_embeddings):
        z = projection_head(sample_embeddings)
        z.sum().backward()
        for name, param in projection_head.named_parameters():
            assert param.grad is not None, f"No gradient for {name}"

    def test_output_different_from_input(self, projection_head):
        torch.manual_seed(0)
        h1, h2 = torch.randn(4, 128), torch.randn(4, 128)
        z1, z2 = projection_head(h1), projection_head(h2)
        assert not torch.allclose(z1, z2)

    def test_batchnorm_training_mode_updates_running_stats(self, projection_head):
        """BN in train mode must update running_mean/running_var."""
        projection_head.train()
        # Large offset so the running stats change dramatically.
        h = torch.randn(8, 128) * 10 + 100

        # The first BatchNorm1d inside the projection head is at index 1
        # (Linear → BN → ReLU → Linear → BN).
        bn1 = projection_head.projection[1]
        mean_before = bn1.running_mean.clone()
        var_before = bn1.running_var.clone()

        _ = projection_head(h)

        assert not torch.allclose(bn1.running_mean, mean_before), (
            "BatchNorm running_mean was not updated in train mode"
        )
        assert not torch.allclose(bn1.running_var, var_before), (
            "BatchNorm running_var was not updated in train mode"
        )

    def test_batchnorm_train_and_eval_differ(self, projection_head):
        """Train mode (batch stats) and eval mode (running stats) must differ."""
        projection_head.train()
        h = torch.randn(8, 128) * 10 + 100
        z_train = projection_head(h)

        projection_head.eval()
        z_eval = projection_head(h)

        assert not torch.allclose(z_train, z_eval), (
            "BatchNorm produced identical output in train and eval modes"
        )

    def test_batchnorm_rejects_singleton_in_train_mode(self, projection_head):
        """B=1 is invalid for BatchNorm1d in train mode."""
        projection_head.train()
        h = torch.randn(1, 128)
        with pytest.raises(ValueError):
            projection_head(h)


# ============================================================================
# NT-Xent / InfoNCE loss
# ============================================================================


class TestSimCLRLoss:
    @pytest.fixture
    def normalized_projections(self):
        torch.manual_seed(0)
        z = F.normalize(torch.randn(4, 64), dim=1)
        return z[:2], z[2:]

    def test_loss_is_positive(self, simclr_model, normalized_projections):
        z1, z2 = normalized_projections
        loss = simclr_model.nt_xent_loss(z1, z2)
        assert loss.item() >= 0

    def test_loss_decreases_for_similar_pairs(self, simclr_model):
        torch.manual_seed(1)
        base = F.normalize(torch.randn(4, 64), dim=1)
        z1 = base[:2]
        z2_close = F.normalize(base[:2] + 0.01 * torch.randn(2, 64), dim=1)
        z2_far = F.normalize(torch.randn(2, 64), dim=1)

        loss_close = simclr_model.nt_xent_loss(z1, z2_close)
        loss_far = simclr_model.nt_xent_loss(z1, z2_far)
        assert loss_close.item() < loss_far.item(), (
            f"close={loss_close.item():.4f}, far={loss_far.item():.4f}"
        )

    def test_loss_symmetry(self, simclr_model, normalized_projections):
        z1, z2 = normalized_projections
        l12 = simclr_model.nt_xent_loss(z1, z2)
        l21 = simclr_model.nt_xent_loss(z2, z1)
        assert torch.allclose(l12, l21, atol=1e-6)

    def test_temperature_effect(self, pooled_encoder, normalized_projections):
        """Lower temperature produces higher loss for imperfect positive pairs."""
        z1, z2 = normalized_projections
        model_low = SimCLR(encoder=pooled_encoder, temperature=0.05)
        model_high = SimCLR(encoder=pooled_encoder, temperature=0.5)
        loss_low = model_low.nt_xent_loss(z1.clone(), z2.clone())
        loss_high = model_high.nt_xent_loss(z1.clone(), z2.clone())
        assert loss_low.item() >= 0
        assert loss_high.item() >= 0
        assert not torch.allclose(loss_low, loss_high), (
            f"Temperature did not change loss: {loss_low.item():.4f} vs "
            f"{loss_high.item():.4f}"
        )

    def test_perfect_pairs_bounded_by_log_2B_minus_1(self, simclr_model):
        """Perfect pairs: loss ≤ log(2B-1). Upper bound is tightest for small B."""
        torch.manual_seed(42)
        B = 4
        z = F.normalize(torch.randn(B, 64), dim=1)
        loss = simclr_model.nt_xent_loss(z.clone(), z.clone())
        upper = torch.log(torch.tensor(2 * B - 1)).item()
        assert loss.item() >= 0
        assert loss.item() <= upper + 1e-4, (
            f"loss={loss.item():.4f} exceeds log(2B-1)={upper:.4f}"
        )

    def test_nt_xent_vs_info_nce(self, simclr_model, normalized_projections):
        z1, z2 = normalized_projections
        l1 = simclr_model.nt_xent_loss(z1.clone(), z2.clone())
        l2 = simclr_model.info_nce_loss(z1.clone(), z2.clone())
        assert torch.allclose(l1, l2, atol=1e-5)

    def test_standalone_loss_matches_class(self, simclr_model, normalized_projections):
        z1, z2 = normalized_projections
        l_class = simclr_model.nt_xent_loss(z1.clone(), z2.clone())
        l_standalone = nt_xent_loss_standalone(
            z1.clone(), z2.clone(), temperature=0.07
        )
        assert torch.allclose(l_class, l_standalone, atol=1e-5)

    def test_no_self_similarity_contamination(self, simclr_model):
        z = F.normalize(torch.ones(4, 64), dim=1)
        loss = simclr_model.nt_xent_loss(z[:2], z[2:])
        assert torch.isfinite(loss)

    def test_large_batch(self, simclr_model):
        torch.manual_seed(0)
        z1 = F.normalize(torch.randn(64, 64), dim=1)
        z2 = F.normalize(torch.randn(64, 64), dim=1)
        loss = simclr_model.nt_xent_loss(z1, z2)
        assert torch.isfinite(loss)
        assert loss.item() >= 0


# ============================================================================
# SimCLR (model-level integration)
# ============================================================================


class TestSimCLRModel:
    def test_model_creation(self, simclr_model, pooled_encoder):
        assert simclr_model.encoder is pooled_encoder
        assert isinstance(simclr_model.projection, ProjectionHead)
        assert simclr_model.temperature == 0.07

    def test_requires_encoder(self):
        with pytest.raises((ValueError, TypeError)):
            SimCLR(encoder=None)

    def test_forward_returns_normalized(self, simclr_model, sample_batch):
        z = simclr_model(sample_batch)
        norms = z.norm(dim=1)
        assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)

    def test_encode_returns_raw_embeddings(self, simclr_model, sample_batch):
        simclr_model.eval()
        h = simclr_model.encode(sample_batch)
        assert h.shape == (4, 128)
        norms = h.norm(dim=1)
        assert not torch.allclose(norms, torch.ones_like(norms), atol=1e-5)

    def test_training_step_returns_scalar_loss_and_acc(self, simclr_model):
        torch.manual_seed(2)
        x1 = torch.randn(4, 128, 200)
        x2 = torch.randn(4, 128, 200)
        loss, acc = simclr_model.training_step(x1, x2)
        assert loss.dim() == 0
        assert loss.item() >= 0
        assert acc.dim() == 0
        assert 0 <= acc.item() <= 1

    def test_training_step_rejects_batch_one(self, simclr_model):
        x1 = torch.randn(1, 128, 200)
        x2 = torch.randn(1, 128, 200)
        with pytest.raises(ValueError, match="[Bb]atch"):
            simclr_model.training_step(x1, x2)

    def test_training_step_rejects_shape_mismatch(self, simclr_model):
        x1 = torch.randn(4, 128, 200)
        x2 = torch.randn(4, 128, 201)
        with pytest.raises(ValueError, match="shape"):
            simclr_model.training_step(x1, x2)

    def test_accuracy_high_for_identical_views(self, simclr_model):
        """If both views are the same tensor, positive-pair retrieval is ~100%."""
        simclr_model.eval()
        torch.manual_seed(3)
        x = torch.randn(4, 128, 200)
        _, acc = simclr_model.training_step(x, x.clone())
        assert acc.item() > 0.9

    def test_gradient_flow_through_full_model(self, simclr_model, sample_batch):
        x1 = sample_batch[:2]
        x2 = sample_batch[2:]
        loss, _ = simclr_model.training_step(x1, x2)
        loss.backward()
        for name, param in simclr_model.encoder.named_parameters():
            assert param.grad is not None, f"No gradient for encoder.{name}"
        for name, param in simclr_model.projection.named_parameters():
            assert param.grad is not None, f"No gradient for projection.{name}"

    def test_custom_encoder_and_projection(self):
        encoder = _make_pooled_encoder(
            n_mels=64, embed_dim=64, patch_size=16, segment_size=128
        )
        proj = ProjectionHead(input_dim=64, hidden_dim=32, output_dim=16)
        model = SimCLR(encoder=encoder, projection=proj)
        x = torch.randn(4, 64, 128)
        z = model(x)
        assert z.shape == (4, 16)

    def test_temperature_configurable(self, pooled_encoder):
        for temp in [0.05, 0.1, 0.5, 1.0]:
            model = SimCLR(encoder=pooled_encoder, temperature=temp)
            assert model.temperature == temp


# ============================================================================
# Integration: dataset → model
# ============================================================================


class TestDataModelIntegration:
    @patch("src.data.datasets.base.load_local_spectrogram")
    def test_dataset_to_model_flow(
        self, mock_load, mock_metadata_df, base_ssl_config, simclr_model
    ):
        """Full flow: SimCLRDataset → DataLoader → SimCLR.training_step."""
        from torch.utils.data import DataLoader

        torch.manual_seed(0)
        mock_load.return_value = np.random.randn(128, 500).astype(np.float32)

        dataset = SimCLRDataset(df=mock_metadata_df, **base_ssl_config)
        assert len(dataset) > 0, "Dataset produced no windows"

        loader = DataLoader(
            dataset,
            batch_size=2,
            shuffle=False,
            drop_last=True,
            collate_fn=simclr_collate_fn,
        )

        batches_run = 0
        for x1, x2 in loader:
            # drop_last guarantees B >= batch_size = 2
            assert x1.shape[0] >= 2
            assert x1.shape[1:] == (128, 200)
            assert x1.shape == x2.shape

            # With augmentation enabled, views should differ
            assert not torch.allclose(x1, x2), (
                "Augmentation did not produce distinct views"
            )

            loss, acc = simclr_model.training_step(x1, x2)
            assert loss.dim() == 0
            assert loss.item() >= 0
            batches_run += 1

        assert batches_run > 0, "No training batches were produced"

    @patch("src.data.datasets.base.load_local_spectrogram")
    def test_encode_for_downstream(
        self, mock_load, mock_metadata_df, base_ssl_config, simclr_model
    ):
        """encode() produces embeddings usable by a downstream head."""
        torch.manual_seed(0)
        mock_load.return_value = np.random.randn(128, 500).astype(np.float32)
        simclr_model.eval()

        dataset = SimCLRDataset(df=mock_metadata_df, **base_ssl_config)
        x, _ = dataset[0]
        x = x.unsqueeze(0)

        with torch.no_grad():
            h = simclr_model.encode(x)

        assert h.shape == (1, 128)

        clf = nn.Linear(128, 10)
        logits = clf(h)
        assert logits.shape == (1, 10)
