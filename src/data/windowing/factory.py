# src/data/windowing/factory.py

from typing import Any, Dict

from .base import BaseWindowStrategy
from .strategies import (
    CenterWindowStrategy,
    QueueWindowStrategy,
    RandomWindowStrategy,
    SlidingWindowStrategy,
)


def build_window_strategy(config: Dict[str, Any]) -> BaseWindowStrategy:
    """Construct a window strategy from a config dict.

    The config is expected to be ``config["window"]`` from the resolved
    defaults + user config. All default values for the ``window``
    section live in ``configs/default_configs.yaml``; this factory has
    **no hardcoded fallbacks**, so a missing or partial config fails
    loudly rather than silently producing unexpected behavior.

    Required keys per strategy:

    ==========  ======================================
    strategy    required keys
    ==========  ======================================
    sliding     stride
    random      (none)
    center      (none)
    queue       n_per_epoch, stride
    ==========  ======================================

    Args:
        config: ``config["window"]`` from the resolved config. Must be
            a dict containing at least ``strategy``.

    Returns:
        An initialized :class:`BaseWindowStrategy`.

    Raises:
        TypeError: If ``config`` is not a dict.
        ValueError: If ``strategy`` is missing/unrecognized, or if any
            required per-strategy key is missing.
    """
    if config is None:
        raise ValueError(
            "window config is required. Pass config['window'] from the "
            "resolved config (configs/default_configs.yaml supplies the "
            "defaults). Earlier versions silently defaulted to "
            "sliding/256; that fallback was removed."
        )
    if not isinstance(config, dict):
        raise TypeError(
            f"window config must be a dict, got {type(config).__name__}. "
            f"Check that 'window' is present in configs/default_configs.yaml."
        )

    strategy_type = config.get("strategy")
    if not isinstance(strategy_type, str):
        raise ValueError(
            f"window.strategy must be a string; got {strategy_type!r}. "
            f"Expected one of: sliding, random, queue, center."
        )
    strategy_type = strategy_type.lower()

    if strategy_type == "sliding":
        if "stride" not in config:
            raise ValueError(
                "window.stride is required for strategy='sliding'. "
                "Add it to configs/config.yaml or rely on the default in "
                "configs/default_configs.yaml."
            )
        return SlidingWindowStrategy(stride=config["stride"])

    if strategy_type == "random":
        return RandomWindowStrategy()

    if strategy_type == "center":
        return CenterWindowStrategy()

    if strategy_type == "queue":
        if "n_per_epoch" not in config:
            raise ValueError(
                "window.n_per_epoch is required for strategy='queue'. "
                "Add it to configs/config.yaml or rely on the default in "
                "configs/default_configs.yaml."
            )
        if "stride" not in config:
            raise ValueError("window.stride is required for strategy='queue'.")
        return QueueWindowStrategy(
            n_per_epoch=config["n_per_epoch"],
            stride=config["stride"],
        )

    raise ValueError(
        f"Unknown windowing strategy: {strategy_type!r}. "
        f"Expected one of: sliding, random, queue, center."
    )
