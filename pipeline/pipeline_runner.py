# pipeline/pipeline_runner.py
"""Runner script for data downloading and preprocessing pipeline.

All defaults live in ``configs/default_configs.yaml``. This script only
resolves the config path (from ``--config`` if provided, otherwise from
``experiment.default_config_path``) and applies explicit runtime
overrides on top.

Precedence:
    configs/default_configs.yaml  <  configs/config.yaml  <  CLI flags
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
    parser.add_argument(
        "--full-dataset",
        action="store_true",
        help=(
            "Force full-dataset processing for this invocation, overriding "
            "data.full_dataset from the config. Ignored if the config "
            "already sets data.full_dataset=true."
        ),
    )

    args = parser.parse_args()

    # ── Resolve config path (CLI > default_configs.yaml) ───────────────
    config_path = args.config
    if config_path is None:
        config_path = bootstrap_config_path(ROOT_DIR)

    resolved_config = load_and_resolve_config(ROOT_DIR, config_path)

    # ── Apply runtime overrides ────────────────────────────────────────
    # `--full-dataset` can only *enable* full-dataset mode, never disable
    # it — that direction would require a `--no-full-dataset` flag that
    # isn't worth adding while data.full_dataset is the single source of
    # truth in config. If you need to force it off for a single run,
    # pass a custom config file with full_dataset: false.
    #
    # NOTE: `run_data_pipeline` still accepts `use_full_dataset` as a kwarg
    # in addition to reading `config["data"]["full_dataset"]`. That
    # redundancy predates this refactor. Once `run_data_pipeline` reads
    # only from config, the kwarg (and this OR expression) can go away.
    use_full_dataset = args.full_dataset or resolved_config.get("data", {}).get(
        "full_dataset", False
    )

    run_data_pipeline(resolved_config, use_full_dataset=use_full_dataset)


if __name__ == "__main__":
    main()
