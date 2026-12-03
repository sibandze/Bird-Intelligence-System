# pipeline/pipeline_runner.py
"""Runner script for data downloading and preprocessing pipeline.

All defaults live in ``configs/default_configs.yaml``. This script only
resolves the config path (from ``--config`` if provided, otherwise from
``experiment.default_config_path``), then delegates to
``run_data_pipeline(config)``.

Precedence:
    configs/default_configs.yaml  <  configs/config.yaml

The pipeline is a batch step: canonicalize species, download audio,
preprocess spectrograms, write the metadata CSV. It does NOT filter by
class count or split data — those decisions live in
``experiments/experiment_runner.load_data`` (``data.full_dataset``,
``data.num_classes``, ``data.num_samples_per_class``,
``data.min_samples_per_species``) and change per experiment.
"""

import argparse
import sys
from pathlib import Path

# Add project root to sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.data.run_pipeline import run_data_pipeline
from src.utils.configs import (
    bootstrap_config_path,
    load_and_resolve_config,
)


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Run the Bird Intelligence System data downloading and "
            "preprocessing pipeline."
        )
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help=(
            "Path to user config file (relative to project root). "
            "Defaults to experiment.default_config_path from "
            "configs/default_configs.yaml."
        ),
    )

    args = parser.parse_args()

    # ── Resolve config path (CLI > default_configs.yaml) ───────────────
    config_path = args.config
    if config_path is None:
        config_path = bootstrap_config_path(ROOT_DIR)

    resolved_config = load_and_resolve_config(ROOT_DIR, config_path)

    run_data_pipeline(resolved_config)


if __name__ == "__main__":
    main()
