# src/models/transformer_block.py
from typing import Optional

import torch
import torch.nn as nn

from .self_attention import SelfAttention


class TransformerBlock(nn.Module):
    """Single transformer encoder block with configurable norm placement.

    ``norm_type`` selects between two standard layouts:

    - ``"pre"`` (default, GPT-2 style, recommended):
        x  = x + Dropout(Attention(LayerNorm(x)))
        x  = x + Dropout(FFN(LayerNorm(x)))

      LayerNorm is applied *before* each sublayer. Gradients stay well-
      conditioned across many blocks, training is stable at higher
      learning rates, and warmup is less critical. Encoder output is an
      unnormalized residual stream — the downstream head must apply its
      own final LayerNorm (``SupervisedTransformer.head`` does).

    - ``"post"`` (original Transformer style, current pre-fix behavior):
        x  = LayerNorm(x + Dropout(Attention(x)))
        x  = LayerNorm(x + Dropout(FFN(x)))

      LayerNorm is applied *after* the residual add. Requires careful
      learning-rate warmup; less stable on long runs. Kept for ablation
      only — do not use for new runs.

    In both modes the residual dropouts sit on the sublayer *output*,
    not on the residual stream. This matches standard practice (GPT-2,
    ViT) and keeps the identity path clean.

    The ``value`` / ``key`` / ``query`` arguments mirror the multi-head
    attention signature. In self-attention they are the same tensor —
    ``Encoder`` calls ``layer(out, out, out, mask)``. Both modes here
    therefore use the same tensor for Q/K/V; the only question is
    whether that tensor is normalized first.
    """

    def __init__(
        self,
        embed_size: int,
        heads: int,
        dropout: float,
        forward_expansion: int,
        norm_type: str = "pre",
    ) -> None:
        super().__init__()
        if norm_type not in {"pre", "post"}:
            raise ValueError(f"norm_type must be 'pre' or 'post', got {norm_type!r}")
        self.norm_type = norm_type

        self.attention: SelfAttention = SelfAttention(
            embed_size, heads, dropout=dropout
        )

        self.norm1: nn.LayerNorm = nn.LayerNorm(embed_size)
        self.norm2: nn.LayerNorm = nn.LayerNorm(embed_size)

        self.feed_forward: nn.Sequential = nn.Sequential(
            nn.Linear(embed_size, forward_expansion * embed_size),
            nn.GELU(),
            nn.Linear(forward_expansion * embed_size, embed_size),
        )

        self.dropout: nn.Dropout = nn.Dropout(dropout)

    def forward(
        self,
        value: torch.Tensor,
        key: torch.Tensor,
        query: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.norm_type == "post":
            return self._forward_post_ln(value, key, query, mask)
        return self._forward_pre_ln(value, key, query, mask)

    def _forward_post_ln(
        self,
        value: torch.Tensor,
        key: torch.Tensor,
        query: torch.Tensor,
        mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Original layout: norm AFTER residual. Preserves old behavior."""
        attention = self.attention(value, key, query, mask)
        x = self.dropout(self.norm1(attention + query))
        forward = self.feed_forward(x)
        out = self.dropout(self.norm2(forward + x))
        return out

    def _forward_pre_ln(
        self,
        value: torch.Tensor,
        key: torch.Tensor,
        query: torch.Tensor,
        mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Pre-LN: norm BEFORE residual. Uses normed tensor for Q/K/V."""
        # Self-attention: Q/K/V are the same tensor. Normalize once and
        # use the same normalized tensor for all three — do NOT mix
        # normalized Q with raw K/V, that produces inconsistent
        # attention and was the bug in an earlier proposal.
        #
        # If a future cross-attention variant passes distinct Q/K/V,
        # this branch should normalize each separately. The `value` /
        # `key` args are kept in the signature for that future use;
        # they're currently equal to `query` in Encoder.
        normed_q = self.norm1(query)
        # value/key tensors are the same as query in current callers;
        # normalize them identically to avoid Q/K/V stream mismatch.
        normed_k = normed_q if key is query else self.norm1(key)
        normed_v = normed_q if value is query else self.norm1(value)

        attention = self.attention(normed_v, normed_k, normed_q, mask)
        x = query + self.dropout(attention)

        forward = self.feed_forward(self.norm2(x))
        out = x + self.dropout(forward)
        return out
