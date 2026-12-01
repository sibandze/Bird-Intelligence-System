# src/utils/configs.py

"""Configuration loading and resolution utilities."""

import copy
import math
import warnings
from pathlib import Path

import yaml

# Where the shipped defaults live, relative to project root.
# Callers can override this or pass None to skip defaults entirely.
DEFAULT_CONFIG_REL_PATH = "configs/default_configs.yaml"

_REQUIRED_DATA_PATH_KEYS = (
    "raw_audio_dir",
    "processed_npy_dir",
    "metadata_dir",
    "data_csv",
)
_REQUIRED_AUDIO_KEYS = ("sr", "n_fft", "hop_length", "n_mels")


def get_nested_config(config: dict, dotted_path: str, default=None):
    """
    Retrieve a value from a nested dict using a dotted path.

    Args:
        config: Root config dict
        dotted_path: Dot-separated key path, e.g. "training.mixed_precision.enabled"
        default: Value to return if path doesn't exist

    Returns:
        The value at the path, or default if not found.
    """
    keys = dotted_path.split(".")
    d = config
    for key in keys:
        if not isinstance(d, dict) or key not in d:
            return default
        d = d[key]
    return d


def set_nested_config(config: dict, dotted_path: str, value):
    """
    Set a value in a nested dict using a dotted path.
    Creates intermediate dicts as needed.

    Args:
        config: Root config dict (modified in place)
        dotted_path: Dot-separated key path, e.g. "training.mixed_precision.enabled"
        value: Value to set
    """
    keys = dotted_path.split(".")
    d = config
    for key in keys[:-1]:
        if key not in d or not isinstance(d[key], dict):
            d[key] = {}
        d = d[key]
    d[keys[-1]] = value


def deep_merge(base: dict, override: dict) -> dict:
    """Return a new dict = base deep-merged with override.

    Semantics:
      - Both sides dict at the same key  -> recurse
      - Otherwise                        -> override wins (including on type mismatch)
      - Lists and scalars                -> replaced, never merged element-wise
      - Neither `base` nor `override` is mutated

    This is the only merge primitive. Per-run dotted-path overrides are
    handled by ``merge_config_with_overrides`` on top of this.
    """
    result = copy.deepcopy(base)
    for key, value in override.items():
        existing = result.get(key)
        if isinstance(existing, dict) and isinstance(value, dict):
            result[key] = deep_merge(existing, value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def merge_config_with_overrides(base: dict, overrides: dict) -> dict:
    """Return a new config with per-run overrides applied on top of ``base``.

    - Keys containing "." are treated as dotted paths and applied via
      ``set_nested_config``.
    - Keys without "." are set at the top level.
    - ``base`` is never mutated.

    Successor to the inline deep-copy + dotted-path loop that used to live
    in ``experiments/experiment_runner.py::_merge_config_with_hyperparams``.
    Uses ``copy.deepcopy`` instead of the YAML round-trip, which is both
    faster and handles non-YAML-serializable values (e.g. None sentinels).
    """
    result = copy.deepcopy(base)
    for key, value in overrides.items():
        if "." in key:
            set_nested_config(result, key, value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _load_yaml(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {path}")
    with open(path, "r") as f:
        data = yaml.safe_load(f)
    return data if data is not None else {}


def load_and_resolve_config(
    root_dir: str | Path,
    config_rel_path: str,
    defaults_rel_path: str | None = DEFAULT_CONFIG_REL_PATH,
) -> dict:
    """
    Load defaults + user config, deep-merge, resolve paths, derive audio params.

    Precedence (low -> high):
      1. ``defaults_rel_path``   (configs/default_configs.yaml)
      2. ``config_rel_path``     (configs/config.yaml or custom)

    After merge, this function:
      - Adds ``project_root`` and ``config_path``
      - Resolves ``data.*`` path fields to absolute paths
      - Derives ``audio.segment_size`` from ``audio.segment_seconds`` unless
        the user explicitly opted into direct ``segment_size`` control

    Args:
        root_dir: Project root directory
        config_rel_path: Path to the user config relative to root_dir,
            e.g. "configs/config.yaml"
        defaults_rel_path: Path to the shipped defaults relative to root_dir.
            Pass ``None`` to skip the defaults layer (testing / advanced use).

    Returns:
        Fully resolved config dict.

    Segment-size resolution rules:
      - ``segment_size`` set in the user's raw config AND ``segment_seconds``
        NOT set there -> user's ``segment_size`` is used directly (must be a
        multiple of ``model.patch_size``; warns otherwise).
      - Otherwise -> ``segment_size`` is derived from ``segment_seconds``.
      - ``segment_seconds: null`` in the user config disables derivation;
        an explicit ``segment_size`` is then required.
    """
    ROOT_DIR = Path(root_dir).resolve()
    user_path = ROOT_DIR / config_rel_path

    defaults = (
        _load_yaml(ROOT_DIR / defaults_rel_path)
        if defaults_rel_path is not None
        else {}
    )
    user = _load_yaml(user_path)

    config = deep_merge(defaults, user)

    config["project_root"] = str(ROOT_DIR)
    config["config_path"] = str(user_path)

    # ── Required sections ──────────────────────────────────────────────
    for section in ("data", "audio", "model"):
        if section not in config:
            raise KeyError(
                f"Missing '{section}' section after merging defaults "
                f"({defaults_rel_path}) and user config ({config_rel_path})"
            )

    # ── Resolve data paths to absolute ─────────────────────────────────
    for key in _REQUIRED_DATA_PATH_KEYS:
        if key not in config["data"]:
            raise KeyError(
                f"Missing 'data.{key}' — add it to {defaults_rel_path} "
                f"or {config_rel_path}"
            )
        raw = config["data"][key]
        p = Path(raw)
        config["data"][key] = str(p if p.is_absolute() else ROOT_DIR / p)

    # ── Audio / model validation ───────────────────────────────────────
    for k in _REQUIRED_AUDIO_KEYS:
        if k not in config["audio"]:
            raise KeyError(f"Missing 'audio.{k}' in config")
    if "patch_size" not in config["model"]:
        raise KeyError("Missing 'model.patch_size' in config")

    # ── Derive segment_size ────────────────────────────────────────────
    audio_cfg = config["audio"]
    patch_size = config["model"]["patch_size"]

    user_audio = (user or {}).get("audio") or {}
    user_has_only_segment_size = (
        "segment_size" in user_audio and "segment_seconds" not in user_audio
    )
    user_has_both = "segment_size" in user_audio and "segment_seconds" in user_audio

    if user_has_both:
        warnings.warn(
            "Both audio.segment_seconds and audio.segment_size were set in "
            "the user config; segment_seconds wins and segment_size will be "
            "recomputed. Remove one to silence this warning.",
            stacklevel=2,
        )

    if user_has_only_segment_size:
        # User explicitly opted into direct segment_size control.
        if audio_cfg["segment_size"] % patch_size != 0:
            warnings.warn(
                f"audio.segment_size={audio_cfg['segment_size']} is not a "
                f"multiple of model.patch_size={patch_size}; the patch "
                f"embedding will trim the tail.",
                stacklevel=2,
            )
    elif audio_cfg.get("segment_seconds") is not None:
        # Derive from segment_seconds (default or user-provided).
        sr = audio_cfg["sr"]
        hop_length = audio_cfg["hop_length"]
        segment_seconds = audio_cfg["segment_seconds"]

        frames = int(segment_seconds * sr / hop_length)
        segment_size = math.ceil(frames / patch_size) * patch_size

        audio_cfg["segment_size"] = segment_size
        audio_cfg["n_frames_raw"] = frames
        audio_cfg["segment_seconds_actual"] = segment_size * hop_length / sr

        print(
            f"✓ segment_seconds={segment_seconds}s -> {frames} frames "
            f"-> segment_size={segment_size} "
            f"({segment_size * hop_length / sr:.2f}s) [patch={patch_size}]"
        )
    elif "segment_size" not in audio_cfg:
        raise KeyError(
            "config['audio'] must contain either a non-null "
            "'segment_seconds' or an explicit 'segment_size'"
        )

    return config


def resolve_metadata_csv_path(config):
    """Return the metadata CSV path with EXACT audio configuration match."""
    data_cfg = config.get("data", {})
    metadata_dir = data_cfg.get("metadata_dir")

    if not metadata_dir:
        raise FileNotFoundError(
            "No metadata directory configured in config['data']['metadata_dir']"
        )

    metadata_dir_path = Path(metadata_dir)
    if not metadata_dir_path.is_dir():
        raise FileNotFoundError(
            f"Metadata directory does not exist: {metadata_dir_path}"
        )

    audio_cfg = config.get("audio", {})
    required_keys = ["sr", "n_fft", "hop_length", "n_mels"]
    missing = [k for k in required_keys if k not in audio_cfg]
    if missing:
        raise KeyError(f"Missing keys in config['audio']: {missing}")

    # Build exact expected filename signature
    signature = (
        f"sr{audio_cfg['sr']}_nfft{audio_cfg['n_fft']}_"
        f"hop{audio_cfg['hop_length']}_nmel{audio_cfg['n_mels']}"
    )

    expected_name_part = signature.lower()

    csv_files = sorted(metadata_dir_path.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No metadata CSV files found in {metadata_dir_path}")

    matches = [p for p in csv_files if expected_name_part in p.stem.lower()]

    if len(matches) == 0:
        raise FileNotFoundError(
            f"No metadata CSV found with EXACT signature: {signature}\n"
            f"Looked in: {metadata_dir_path}\n"
            f"Available: {[p.name for p in csv_files]}"
        )

    if len(matches) > 1:
        raise FileNotFoundError(
            f"Multiple CSVs found with signature {signature}. Be explicit.\n"
            f"Matches: {[p.name for p in matches]}"
        )

    return str(matches[0])


def bootstrap_config_path(root_dir: str | Path) -> str:
    """Resolve the user config path from defaults when --config isn't passed.

    Reads ``experiment.default_config_path`` from ``default_configs.yaml``.
    Both ``experiments/experiment_runner.py`` and
    ``pipeline/pipeline_runner.py`` use this to avoid hardcoding a fallback
    config path in their own argparse defaults.

    Args:
        root_dir: Project root directory.

    Returns:
        The default user config path, relative to ``root_dir``.

    Raises:
        FileNotFoundError: If ``default_configs.yaml`` is missing. Callers
            should pass ``--config`` explicitly in that case.
    """
    root = Path(root_dir).resolve()
    defaults_path = root / DEFAULT_CONFIG_REL_PATH
    if not defaults_path.exists():
        raise FileNotFoundError(
            f"Cannot bootstrap: default config file missing at "
            f"{defaults_path}. Pass --config explicitly or restore "
            f"{DEFAULT_CONFIG_REL_PATH}."
        )
    with open(defaults_path, "r") as f:
        defaults = yaml.safe_load(f) or {}
    return (defaults.get("experiment") or {}).get(
        "default_config_path"
    ) or "configs/config.yaml"
