# experiments/sweep_configs.py
"""Hyperparameter sweep definitions loaded from YAML.

Definitions live in ``configs/sweeps.yaml`` (overridable via the
``BIS_SWEEPS_PATH`` environment variable). This module parses that file
into ``HyperparameterSweep`` objects and exposes two module attributes:

    SWEEP_SUITES : Dict[str, List[HyperparameterSweep]]
        Suite name -> ordered list of sweeps in that suite.
    SWEEPS : Dict[str, HyperparameterSweep]
        Every sweep defined in the YAML, whether or not it appears in a
        suite. Useful for running a single sweep without wrapping it.

Public API is identical to the previous hardcoded version, so
``experiments/experiment_runner.py`` requires no changes.

To add, remove, or edit a sweep: edit ``configs/sweeps.yaml``. No code
changes are needed.

The loader:
  - Rejects duplicate YAML keys (silent overwrite is a common footgun).
  - Validates that every suite references a sweep that exists.
  - Warns when a param value is a string that looks like bare scientific
    notation (e.g. ``"1e-4"``), which PyYAML parses as a string, not a
    float. Write ``1.0e-4`` instead.
  - Warns when a param key has no dot (likely a missing config prefix).
  - If the YAML file is missing, both dicts are empty and a warning is
    emitted. ``experiment_runner.py`` still works in single-run mode;
    ``--suite`` choices will simply be unavailable.
"""

import itertools
import os
import re
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

# =============================================================================
# Sweep data model
# =============================================================================


@dataclass
class HyperparameterSweep:
    """Defines a hyperparameter sweep over a configuration space.

    Each key in ``params`` should be a dotted config path matching the
    experiment runner's config structure. Values are applied directly
    via ``set_nested_config()`` without a separate mapping dict.

    Each sweep generates the Cartesian product of its parameter values.
    """

    name: str
    params: Dict[str, List[Any]]
    description: str = ""

    def generate_configs(self) -> List[Dict[str, Any]]:
        """Generate all combinations of hyperparameters."""
        keys = list(self.params.keys())
        values = list(self.params.values())

        configs = []
        for combo in itertools.product(*values):
            configs.append(dict(zip(keys, combo)))

        return configs


# =============================================================================
# YAML loading
# =============================================================================

# Matches bare scientific notation like ``1e-4``, ``3E-5``, ``2e5`` — the
# exact strings PyYAML parses as *strings* even though users mean floats.
# Requires the mantissa to be integer (no decimal point), which is what
# makes ``1.0e-4`` (correct) distinct from ``1e-4`` (footgun).
_BARE_SCIENTIFIC_RE = re.compile(r"^[-+]?\d+[eE][-+]?\d+$")


class _UniqueKeyLoader(yaml.SafeLoader):
    """SafeLoader that raises on duplicate mapping keys.

    Default PyYAML behavior silently keeps the last value, which hides
    typos like defining ``baseline_lr_sweep`` twice.
    """


def _construct_mapping(loader, node, deep=False):
    loader.flatten_mapping(node)
    seen = set()
    for key_node, _ in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in seen:
            raise yaml.constructor.ConstructorError(
                "while constructing a mapping",
                node.start_mark,
                f"found duplicate key {key!r}",
                key_node.start_mark,
            )
        seen.add(key)
    return yaml.SafeLoader.construct_mapping(loader, node, deep=deep)


_UniqueKeyLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_mapping,
)


def _validate_sweep_spec(
    name: str,
    spec: Any,
    yaml_path: Path,
) -> HyperparameterSweep:
    """Turn one ``sweeps[name]`` entry into a HyperparameterSweep."""
    if not isinstance(spec, dict):
        raise ValueError(
            f"Sweep {name!r} in {yaml_path} must be a mapping with "
            f"'params' (and optional 'description'); got "
            f"{type(spec).__name__}."
        )
    params = spec.get("params")
    if not isinstance(params, dict) or not params:
        raise ValueError(
            f"Sweep {name!r} in {yaml_path} must have a non-empty " f"'params' mapping."
        )

    for param_key, values in params.items():
        if not isinstance(values, list) or not values:
            raise ValueError(
                f"Sweep {name!r}, param {param_key!r} in {yaml_path}: "
                f"value must be a non-empty list; got "
                f"{type(values).__name__}."
            )
        if "." not in param_key:
            warnings.warn(
                f"Sweep {name!r}, param {param_key!r}: key has no dot. "
                f"Sweep keys are usually dotted config paths "
                f"(e.g. 'training.learning_rate'). If this is intentional "
                f"(top-level key), ignore this warning.",
                stacklevel=3,
            )
        for v in values:
            if isinstance(v, str) and _BARE_SCIENTIFIC_RE.match(v):
                warnings.warn(
                    f"Sweep {name!r}, param {param_key!r}: value {v!r} "
                    f"was parsed as a STRING. PyYAML treats bare scientific "
                    f"notation as a string. If you meant a float, use a "
                    f"decimal in the mantissa (e.g. '1.0e-4' not '1e-4').",
                    stacklevel=3,
                )

    return HyperparameterSweep(
        name=name,
        description=spec.get("description", "") or "",
        params=params,
    )


def _load_sweeps_yaml(
    yaml_path: Path,
) -> Tuple[Dict[str, HyperparameterSweep], Dict[str, List[HyperparameterSweep]]]:
    """Parse the sweeps YAML into sweep objects and suite lists."""
    if not yaml_path.exists():
        raise FileNotFoundError(f"Sweeps file not found: {yaml_path}")

    with open(yaml_path, "r") as f:
        data = yaml.load(f, Loader=_UniqueKeyLoader) or {}

    raw_sweeps = data.get("sweeps") or {}
    raw_suites = data.get("suites") or {}

    if not isinstance(raw_sweeps, dict):
        raise ValueError(
            f"'sweeps' in {yaml_path} must be a mapping; "
            f"got {type(raw_sweeps).__name__}."
        )
    if not isinstance(raw_suites, dict):
        raise ValueError(
            f"'suites' in {yaml_path} must be a mapping; "
            f"got {type(raw_suites).__name__}."
        )

    # ── Build sweep objects ───────────────────────────────────────────
    sweeps: Dict[str, HyperparameterSweep] = {}
    for name, spec in raw_sweeps.items():
        sweeps[name] = _validate_sweep_spec(name, spec, yaml_path)

    # ── Resolve suites ────────────────────────────────────────────────
    suites: Dict[str, List[HyperparameterSweep]] = {}
    for suite_name, sweep_names in raw_suites.items():
        if not isinstance(sweep_names, list):
            raise ValueError(
                f"Suite {suite_name!r} in {yaml_path} must be a list of "
                f"sweep names; got {type(sweep_names).__name__}."
            )
        resolved: List[HyperparameterSweep] = []
        for sn in sweep_names:
            if not isinstance(sn, str):
                raise ValueError(
                    f"Suite {suite_name!r}: entries must be sweep name "
                    f"strings; got {type(sn).__name__} ({sn!r})."
                )
            if sn not in sweeps:
                raise ValueError(
                    f"Suite {suite_name!r} references unknown sweep "
                    f"{sn!r}. Defined sweeps: {sorted(sweeps.keys())}"
                )
            resolved.append(sweeps[sn])

        if not resolved:
            warnings.warn(
                f"Suite {suite_name!r} in {yaml_path} is empty; it will "
                f"produce 0 configurations.",
                stacklevel=3,
            )
        suites[suite_name] = resolved

    return sweeps, suites


# =============================================================================
# Module-level load
# =============================================================================

#: Path to the sweeps YAML. Override with the ``BIS_SWEEPS_PATH`` env var.
SWEEPS_PATH: Path = Path(
    os.environ.get(
        "BIS_SWEEPS_PATH",
        str(Path(__file__).resolve().parent.parent / "configs" / "sweeps.yaml"),
    )
)

#: Every sweep defined in the YAML, keyed by name.
SWEEPS: Dict[str, HyperparameterSweep] = {}

#: Suites, keyed by suite name, each an ordered list of sweeps.
#: This is what ``experiments/experiment_runner.py`` iterates.
SWEEP_SUITES: Dict[str, List[HyperparameterSweep]] = {}


def reload_sweeps(path: Optional[Path] = None) -> None:
    """(Re)load sweeps from YAML. Safe to call multiple times.

    Useful from notebooks or REPL after editing ``configs/sweeps.yaml``.
    On missing file: clears both ``SWEEPS`` and ``SWEEP_SUITES`` and
    warns. Single-run mode in ``experiment_runner.py`` continues to work;
    ``--suite`` choices are simply unavailable until the file exists.
    """
    global SWEEPS, SWEEP_SUITES

    target = path if path is not None else SWEEPS_PATH
    if not target.exists():
        warnings.warn(
            f"Sweeps file not found at {target}. "
            f"SWEEP_SUITES is empty; --suite is unavailable. "
            f"Set BIS_SWEEPS_PATH or create the file.",
            stacklevel=2,
        )
        SWEEPS = {}
        SWEEP_SUITES = {}
        return

    SWEEPS, SWEEP_SUITES = _load_sweeps_yaml(target)


# Load on import so that ``from experiments.sweep_configs import SWEEP_SUITES``
# behaves exactly like the previous hardcoded module.
reload_sweeps()
