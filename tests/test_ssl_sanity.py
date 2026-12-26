# tests/test_ssl_sanity.py
"""
Sanity checks: tiny overfitting loops to verify the SSL pipeline works
end-to-end with the current architecture (PooledTransformerEncoder + SimCLR).
"""

import sys
from pathlib import Path

import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.models.encoder import Encoder
from src.models.pooled_encoder import PooledTransformerEncoder
from src.models.heads import ProjectionHead
from src.models.ssl import SimCLR


def _tiny_simclr(embed_dim: int = 64, temperature: float = 0.1) -> SimCLR:
    """Small SimCLR model for sanity tests (2 layers, 4 heads, no dropout)."""
    segment_size = 200
    patch_size = 25
    num_patches = segment_size // patch_size
    max_len = num_patches + 1 + 10
    inner = Encoder(
        n_mels=128,
        patch_size=patch_size,
        embed_size=embed_dim,
        num_layers=2,
        heads=4,
        device="cpu",
        forward_expansion=2,
        dropout=0.0,
        norm_type="pre",
        max_len=max_len,
    )
    encoder = PooledTransformerEncoder(inner)
    projection = ProjectionHead(
        input_dim=embed_dim,
        hidden_dim=embed_dim,
        output_dim=max(16, embed_dim // 2),
    )
    return SimCLR(encoder=encoder, projection=projection, temperature=temperature)


def test_simclr_overfit_small_batch():
    """Loss should decrease on a tiny fixed batch when views are paired."""
    torch.manual_seed(42)

    n_samples = 4
    n_mels, n_frames = 128, 200
    x1 = torch.randn(n_samples, n_mels, n_frames)
    x2 = x1 + 0.01 * torch.randn(n_samples, n_mels, n_frames)

    model = _tiny_simclr(embed_dim=64, temperature=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    model.train()
    initial_loss = None
    final_loss = None
    for step in range(50):
        optimizer.zero_grad()
        loss, _ = model.training_step(x1, x2)
        loss.backward()
        optimizer.step()
        if step == 0:
            initial_loss = loss.item()
        final_loss = loss.item()

    print(f"Initial loss: {initial_loss:.4f}, final: {final_loss:.4f}")
    assert final_loss < initial_loss, (
        f"Loss did not decrease: {initial_loss:.4f} -> {final_loss:.4f}"
    )
    assert final_loss < 1.0, f"Loss too high: {final_loss:.4f}"


def test_simclr_accuracy_improves():
    """Positive-pair retrieval accuracy should improve with training.

    Guards against the previous tautology: an untrained encoder could
    already hit ``initial_acc == 1.0`` if views were too similar, making
    ``final_acc > initial_acc`` impossible. Uses noisier views, a larger
    batch, and a non-degenerate seed so ``initial_acc`` starts low and
    ``final_acc`` is meaningfully higher.
    """
    torch.manual_seed(7)

    n_samples = 8
    n_mels, n_frames = 128, 200

    # Base signal + strong per-view noise → views correlated but not identical.
    base = torch.randn(n_samples, n_mels, n_frames)
    x1 = base + 0.5 * torch.randn(n_samples, n_mels, n_frames)
    x2 = base + 0.5 * torch.randn(n_samples, n_mels, n_frames)

    model = _tiny_simclr(embed_dim=64, temperature=0.07)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)

    model.train()
    initial_acc = None
    final_acc = None
    for step in range(100):
        optimizer.zero_grad()
        loss, acc = model.training_step(x1, x2)
        loss.backward()
        optimizer.step()
        if step == 0:
            initial_acc = acc.item()
        final_acc = acc.item()

    print(f"Initial acc: {initial_acc:.4f}, final: {final_acc:.4f}")

    # Tautology guard: if init was already near-perfect the test data is
    # too easy to make the comparison informative.
    assert initial_acc < 0.9, (
        f"Initial accuracy too high ({initial_acc:.4f}); "
        f"test data too easy to be informative"
    )
    assert final_acc > initial_acc, (
        f"Accuracy did not improve: {initial_acc:.4f} -> {final_acc:.4f}"
    )
    # Floor: after 100 Adam steps, should be well above the ~0.067 random
    # baseline for N=8.
    assert final_acc > 0.3, f"Final accuracy too low: {final_acc:.4f}"


def test_embedding_extraction():
    """encode() returns raw embeddings; forward() returns normalized projections."""
    torch.manual_seed(0)
    model = _tiny_simclr(embed_dim=128)
    model.eval()

    x = torch.randn(4, 128, 200)
    with torch.no_grad():
        z = model(x)
        h = model.encode(x)

    # Projections have projection dim (64) and are L2-normalized
    assert z.shape == (4, 64)
    norms = z.norm(dim=1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)

    # Raw embeddings have encoder dim (128) and are not L2-normalized
    assert h.shape == (4, 128)
    h_norms = h.norm(dim=1)
    assert h_norms.min() > 0
    assert not torch.allclose(h_norms, torch.ones_like(h_norms), atol=1e-5)

    # A linear classifier head can be attached (shape-consistent)
    classifier = torch.nn.Linear(128, 10)
    logits = classifier(h)
    assert logits.shape == (4, 10)
