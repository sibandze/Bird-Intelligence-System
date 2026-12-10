# src/models/ssl/simclr.py

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.heads import ProjectionHead


class SimCLR(nn.Module):
    """
    SimCLR: A Simple Framework for Contrastive Learning of Visual Representations.

    Adapted for audio spectrograms.
    Uses InfoNCE (NT-Xent) loss: normalized temperature-scaled cross entropy.

    Architecture:
        x → Encoder f → h → Projection g → z → L2 normalize → NT-Xent loss

    The loss maximizes agreement between differently augmented views
    of the same sample while minimizing agreement with all other samples
    in the batch.
    """

    def __init__(
        self,
        encoder: nn.Module,
        projection: nn.Module = None,
        temperature: float = 0.07,
    ):
        """
        Args:
            encoder: Pre-built encoder exposing ``get_output_dim()``. Must
                produce a ``(B, embed_dim)`` tensor from ``(B, 1, F, T)``
                input (e.g. ``PooledTransformerEncoder``).
            projection: Pre-built projection head. If ``None``, a
                ``ProjectionHead`` is built from ``encoder.get_output_dim()``
                with defaults (hidden=256, out=128).
            temperature: Temperature parameter τ for NT-Xent loss
                         Lower τ → harder assignments, higher τ → softer
                         Typical range: 0.05 - 0.5
        """
        super().__init__()

        if encoder is None:
            raise ValueError(
                "SimCLR requires a pre-built encoder (e.g. "
                "PooledTransformerEncoder wrapping src.models.encoder.Encoder). "
                "There is no default CNNEncoder fallback in this codebase."
            )

        self.encoder = encoder

        if projection is None:
            if not hasattr(encoder, "get_output_dim"):
                raise ValueError(
                    "projection=None requires encoder.get_output_dim(); "
                    f"{type(encoder).__name__} does not implement it. "
                    "Pass a projection explicitly."
                )
            projection = ProjectionHead(
                input_dim=encoder.get_output_dim(),
                hidden_dim=256,
                output_dim=128,
            )
        self.projection = projection

        self.temperature = temperature

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass returning normalized projected embeddings.

        Args:
            x: Input spectrograms [B, n_mels, time]

        Returns:
            z: L2-normalized projected embeddings [B, proj_dim]
        """
        h = self.encoder(x)
        z = self.projection(h)
        z = F.normalize(z, dim=1, p=2)  # L2 normalize to unit hypersphere
        return z

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """
        Get encoder embeddings only (without projection).
        Useful for downstream tasks like linear evaluation.

        Args:
            x: Input spectrograms [B, n_mels, time]

        Returns:
            h: Encoder embeddings [B, embed_dim]
        """
        return self.encoder(x)

    def nt_xent_loss(self, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
        """
        NT-Xent (Normalized Temperature-scaled Cross Entropy) Loss.

        Efficient single-pass implementation using cross_entropy.

        For each positive pair (z1[i], z2[i]), the loss is:
            ℓ(i,j) = -log( exp(sim(z_i, z_j) / τ) / Σ_{k≠i} exp(sim(z_i, z_k) / τ) )

        where sim(u,v) = u^T v (cosine similarity since vectors are normalized)

        Args:
            z1: First view projections [B, proj_dim] (should be normalized)
            z2: Second view projections [B, proj_dim] (should be normalized)

        Returns:
            loss: Scalar loss averaged over all 2B samples
        """
        B = z1.shape[0]
        device = z1.device

        # Concatenate all representations
        z = torch.cat([z1, z2], dim=0)  # [2B, proj_dim]

        # Compute similarity matrix: S[i][j] = z_i^T z_j / τ
        sim_matrix = torch.matmul(z, z.T) / self.temperature  # [2B, 2B]

        # Mask to remove self-similarity (diagonal)
        # Set diagonal to -inf so it doesn't contribute to softmax denominator
        self_mask = torch.eye(2 * B, dtype=torch.bool, device=device)
        sim_matrix.masked_fill_(self_mask, float("-inf"))

        # Create labels for positive pairs
        # For view1[i], positive is view2[i] (index i+B in concatenated tensor)
        # For view2[i], positive is view1[i] (index i in concatenated tensor)
        positive_indices = torch.cat(
            [
                torch.arange(B, 2 * B, device=device),  # view1 positives: i+B
                torch.arange(0, B, device=device),  # view2 positives: i
            ]
        )

        # Cross-entropy with softmax over all 2B-1 negatives
        loss = F.cross_entropy(sim_matrix, positive_indices)

        return loss

    def info_nce_loss(self, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
        """
        InfoNCE loss implementation (symmetric version).

        Explicitly computes the loss for both views separately
        for comparison and debugging purposes.

        Returns same result as nt_xent_loss but is more explicit.
        """
        B = z1.shape[0]
        device = z1.device

        # Positive pair similarities (z1[i] · z2[i])
        pos_sim = torch.sum(z1 * z2, dim=1) / self.temperature  # [B]

        # Concatenate all embeddings
        z_all = torch.cat([z1, z2], dim=0)  # [2B, proj_dim]

        # Loss for view1 → view2
        # Compute z1[i] · z_all[j] for all i, j
        sim_1 = torch.matmul(z1, z_all.T) / self.temperature  # [B, 2B]

        # Mask self-similarity: z1[i] vs z1[i]
        mask_1 = torch.zeros(B, 2 * B, dtype=torch.bool, device=device)
        mask_1[:, :B] = torch.eye(
            B, dtype=torch.bool, device=device
        )  # Mask diagonal in left block
        sim_1.masked_fill_(mask_1, float("-inf"))

        loss_1 = -pos_sim + torch.logsumexp(sim_1, dim=1)  # [B]

        # Loss for view2 → view1
        sim_2 = torch.matmul(z2, z_all.T) / self.temperature  # [B, 2B]

        # Mask self-similarity: z2[i] vs z2[i] (in right block, shifted by B)
        mask_2 = torch.zeros(B, 2 * B, dtype=torch.bool, device=device)
        mask_2[:, B:] = torch.eye(
            B, dtype=torch.bool, device=device
        )  # Mask diagonal in right block
        sim_2.masked_fill_(mask_2, float("-inf"))

        loss_2 = -pos_sim + torch.logsumexp(sim_2, dim=1)  # [B]

        # Average over both views and batch
        loss = (loss_1.mean() + loss_2.mean()) / 2

        return loss

    def training_step(self, x1: torch.Tensor, x2: torch.Tensor) -> tuple:
        """
        Single training step returning loss and accuracy.

        Args:
            x1: First augmented views [B, n_mels, time]
            x2: Second augmented views [B, n_mels, time]

        Returns:
            loss: NT-Xent loss
            accuracy: Positive pair retrieval accuracy (for monitoring)

        Raises:
            ValueError: if the batch is too small (B < 2), because
                NT-Xent requires at least one negative per positive and
                ProjectionHead uses BatchNorm1d (crashes at B=1). Also
                raised if x1 and x2 shapes mismatch.
        """
        # ── Step 1: batch/shape guards ────────────────────────────────
        if x1.shape != x2.shape:
            raise ValueError(
                f"SimCLR.training_step: x1 and x2 must have matching shapes; "
                f"got {tuple(x1.shape)} vs {tuple(x2.shape)}."
            )
        if x1.size(0) < 2:
            raise ValueError(
                f"SimCLR.training_step: batch size must be >= 2 for NT-Xent "
                f"(requires at least one negative per positive) and for "
                f"ProjectionHead's BatchNorm1d; got B={x1.size(0)}. "
                f"Ensure DataLoader(drop_last=True) and batch_size>=2."
            )

        # Forward pass with normalization
        z1 = self.forward(x1)  # [B, proj_dim], normalized
        z2 = self.forward(x2)  # [B, proj_dim], normalized

        # Compute loss
        loss = self.nt_xent_loss(z1, z2)

        # Compute accuracy for monitoring
        with torch.no_grad():
            acc = self._compute_accuracy(z1, z2)

        return loss, acc

    @torch.no_grad()
    def _compute_accuracy(self, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
        """
        Compute positive pair retrieval accuracy.

        For each view, checks if the most similar embedding
        is the corresponding positive pair.

        Returns fraction of correctly identified positive pairs.
        """
        B = z1.shape[0]

        # Concatenate all embeddings
        z = torch.cat([z1, z2], dim=0)  # [2B, proj_dim]

        # Cosine similarity matrix (already normalized, so dot product = cosine sim)
        sim = torch.matmul(z1, z.T)  # [B, 2B]

        # Mask out self (z1[i] vs z1[i])
        mask = torch.zeros(B, 2 * B, dtype=torch.bool, device=z1.device)
        mask[:, :B] = torch.eye(B, dtype=torch.bool, device=z1.device)
        sim.masked_fill_(mask, float("-inf"))

        # For view1[i], positive is at index i+B
        _, predicted = sim.max(dim=1)  # [B]
        correct = (predicted == torch.arange(B, 2 * B, device=z1.device)).float()

        return correct.mean()


def nt_xent_loss_standalone(z1, z2, temperature=0.07):
    """
    Standalone NT-Xent loss function for external use.

    This can be used with any framework, not just SimCLR class.
    Uses numerical stability tricks.

    Args:
        z1: First view projections [B, D]
        z2: Second view projections [B, D]
        temperature: Temperature parameter

    Returns:
        loss: Scalar loss
    """
    B, D = z1.shape
    device = z1.device

    # Ensure normalization
    z1 = F.normalize(z1, dim=1, p=2)
    z2 = F.normalize(z2, dim=1, p=2)

    # Concatenate
    z = torch.cat([z1, z2], dim=0)  # [2B, D]

    # Cosine similarity / temperature
    sim = torch.mm(z, z.t()) / temperature  # [2B, 2B]

    # Extract positive similarities
    # z1[i] vs z2[i] → diagonal offset by B
    # z2[i] vs z1[i] → diagonal offset by -B
    pos_sim = torch.cat(
        [
            torch.diag(sim, B),  # z1[i] vs z2[i]
            torch.diag(sim, -B),  # z2[i] vs z1[i]
        ]
    )  # [2B]

    # Remove self-similarities for softmax denominator
    sim = sim - torch.eye(2 * B, device=device) * 1e9

    # NT-Xent: -log( exp(pos/τ) / Σ exp(all/τ) )
    loss = -pos_sim + torch.logsumexp(sim, dim=1)  # [2B]

    return loss.mean()
