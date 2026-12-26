# src/models/init_utils.py
"""Shared weight initialization helpers for transformer models."""

from typing import Iterable, Optional

import torch.nn as nn


def init_linear_and_layernorm(
    modules: Iterable[nn.Module],
    std: float,
) -> None:
    """Initialize ``nn.Linear`` and ``nn.LayerNorm`` layers uniformly.

    Matches the GPT-2 / supervised transformer convention:
    - ``nn.Linear``: normal(mean=0, std=``std``), zero bias.
    - ``nn.LayerNorm``: unit weight, zero bias.
    """
    for m in modules:
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=std)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)


def validate_init_std(init_std: Optional[float]) -> Optional[float]:
    """Validate ``model.init_std`` config value (positive float or None)."""
    if init_std is None:
        return None
    if isinstance(init_std, bool) or not isinstance(init_std, (int, float)):
        raise TypeError(
            f"model.init_std must be a positive float or null; "
            f"got {init_std!r} ({type(init_std).__name__})"
        )
    if init_std <= 0:
        raise ValueError(f"model.init_std must be > 0; got {init_std}")
    return float(init_std)
