# src/models/pooled_encoder.py
"""Transformer encoder wrapped with CLS-token pooling for SSL training.

SimCLR and similar SSL frameworks consume fixed-dimensional embeddings
per view. The transformer ``Encoder`` produces ``(B, num_patches+1,
embed_dim)``. This wrapper takes the CLS token (position 0), which is the
same pooling the supervised path uses (``SupervisedTransformer.forward``).
That keeps the SSL encoder weights directly compatible with
``SupervisedTransformer.encoder.load_state_dict()``.

The wrapper's own ``state_dict()`` prefixes all inner keys with
``encoder.`` — use ``inner_encoder_state_dict()`` to get the raw
``Encoder`` state dict when saving for downstream transfer.
"""

from typing import Optional

import torch
import torch.nn as nn

from .encoder import Encoder


class PooledTransformerEncoder(nn.Module):
    """Wrap a transformer ``Encoder`` and pool its CLS token.

    Args:
        encoder: A constructed ``Encoder``. The wrapper does not
            initialize any parameters of its own.
    """

    def __init__(self, encoder: Encoder) -> None:
        super().__init__()
        self.encoder = encoder

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Return the CLS-token embedding for each sample.

        Args:
            x: ``(B, n_mels, time)``
            mask: Optional attention mask forwarded to the encoder.

        Returns:
            ``(B, embed_dim)`` — the CLS token from the encoder output.
        """
        out = self.encoder(x, mask)
        return out[:, 0]

    def get_output_dim(self) -> int:
        """Match ``CNNEncoder.get_output_dim()`` so ``SimCLR`` and the
        projection head can build without changes."""
        return self.encoder.get_output_dim()

    def inner_encoder_state_dict(self):
        """Return the raw ``Encoder.state_dict()`` (no ``encoder.`` prefix).

        Compatible with ``SupervisedTransformer.encoder.load_state_dict``
        for downstream fine-tuning or linear probing.
        """
        return self.encoder.state_dict()
