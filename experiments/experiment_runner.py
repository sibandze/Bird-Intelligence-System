# experiments/experiment_runner.py
"""Orchestrate multiple training experiments with different configurations."""

import os
import sys
import json
import traceback
import yaml
import argparse
from pathlib import Path
from datetime import datetime
import random
import warnings

import numpy as np
import pandas as pd
import torch
from typing import Dict, Any, Optional
import csv

# Add project root to path
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.utils.configs import (
    load_and_resolve_config,
    resolve_metadata_csv_path,
    merge_config_with_overrides,
    DEFAULT_CONFIG_REL_PATH,
    bootstrap_config_path,
)
from experiments.sweep_configs import SWEEP_SUITES

# Adjust this import to wherever `canonical_species` lives in your tree.
from src.data.canonical_species import canonical_species
from src.trainers import SupervisedTransformerExperimentTrainer
from src.trainers import SimCLRExperimentTrainer

# Which suites are SSL vs supervised (by naming convention)
SSL_SUITE_PREFIXES = ("ssl_",)


def is_ssl_suite(sweep_name: str) -> bool:
    """Check if a sweep suite name indicates SSL training."""
    return any(sweep_name.startswith(prefix) for prefix in SSL_SUITE_PREFIXES)


class ExperimentManager:
    """Manages experiment runs and result collection."""

    ROOT_DIR = Path(__file__).parent.parent

    def __init__(
        self,
        base_config_path: Optional[str] = None,
        results_dir: Optional[str] = None,
        mode: Optional[str] = None,
        seed: Optional[int] = None,
        quick: bool = False,
    ):
        """Initialize an experiment manager.

        Every argument defaults to ``None`` (except ``quick``), meaning
        "use the value from ``configs/default_configs.yaml``". Passing a
        non-``None`` value overrides the corresponding default.

        Args:
            base_config_path: Path to the user config. ``None`` -> resolved
                from ``experiment.default_config_path``.
            results_dir: Root dir for outputs. ``None`` -> from
                ``experiment.results_dir``.
            mode: ``"supervised"``, ``"ssl"``, or ``"auto"``. ``None`` ->
                from ``experiment.mode``.
            seed: Base seed for the sweep. ``None`` -> from
                ``experiment.base_seed``.
            quick: If True, smoke-test mode. Overrides training hyperparams
                and data sampling with values from the ``quick`` config
                section (``epochs``, ``patience``, ``warmup_epochs``,
                ``max_samples_per_class``).
        """
        # ── Load config first (needed to resolve remaining args) ────────
        if base_config_path is None:
            base_config_path = _bootstrap_config_path(self.ROOT_DIR)
        self.base_config_path = Path(base_config_path)

        config_rel_path = (
            str(self.base_config_path.relative_to(self.ROOT_DIR))
            if self.base_config_path.is_absolute()
            else str(self.base_config_path)
        )
        self.base_config = load_and_resolve_config(self.ROOT_DIR, config_rel_path)

        exp_cfg = self.base_config["experiment"]

        # ── Resolve optional args from config ───────────────────────────
        resolved_results_dir = (
            results_dir if results_dir is not None else exp_cfg["results_dir"]
        )
        self.results_dir = Path(resolved_results_dir)
        self.results_dir.mkdir(exist_ok=True, parents=True)

        self.mode = mode if mode is not None else exp_cfg["mode"]
        self.base_seed = seed if seed is not None else exp_cfg["base_seed"]
        self.seed = self.base_seed
        self.quick = quick

        if self.quick:
            q = self.base_config["quick"]
            print(
                f"⚡ QUICK MODE: forcing {q['epochs']} epochs, "
                f"patience={q['patience']}, "
                f"warmup_epochs={q['warmup_epochs']} "
                f"+ max {q['max_samples_per_class']} samples per class"
            )

        self.set_seed(self.base_seed)

        self.experiment_name = None
        self.experiment_dir = None
        self.results_csv = None
        self.run_counter = 0

        self.df = None

    def set_seed(self, seed: int = 42):
        """Set RNG seeds for reproducibility. Updates self.seed (the
        current run's seed) but never self.base_seed."""
        self.seed = seed
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    def load_data(self):
        """Load and distill the dataset.

        Pipeline:
          1. Read the metadata CSV.
          2. Canonicalize species labels if configured
             (``data.canonicalize_species``).
          3. Drop species with < ``data.min_samples_per_species`` recordings.
          4. If quick mode: cap at ``quick.max_samples_per_class`` per class.
          5. If not ``data.full_dataset``: distill to
             ``data.num_classes`` x ``data.num_samples_per_class``.
          6. Otherwise: use the full (post-filter) dataset.
        """
        if self.df is not None:
            return self.df

        # Reset global RNGs to base seed before any sampling. load_data()
        # may be called after run_experiment() has already mutated self.seed
        # to a per-run seed, so without this the distillation / quick-sample
        # would depend on call order.
        self.set_seed(self.base_seed)

        csv_path = resolve_metadata_csv_path(self.base_config)
        if not os.path.exists(csv_path):
            raise FileNotFoundError(
                f"Processed CSV not found at {csv_path}. "
                f"Run data pipeline first: python main.py --pipeline"
            )
        full_df = pd.read_csv(csv_path)
        print(f"✓ Loaded {len(full_df)} samples from {csv_path}")

        data_cfg = self.base_config["data"]
        label_col = data_cfg["label_column"]
        if label_col not in full_df.columns:
            raise KeyError(
                f"Label column {label_col!r} missing from {csv_path}. "
                f"This usually means the metadata CSV predates the "
                f"canonicalization step. Re-run the pipeline:\n"
                f"  python pipeline/pipeline_runner.py"
            )

        # ── Filter long-tail species ────────────────────────────────────
        min_samples = data_cfg["min_samples_per_species"]
        if min_samples > 0:
            counts = full_df.groupby(label_col).size()
            keep = counts[counts >= min_samples].index
            dropped_species = len(counts) - len(keep)
            dropped_rows = int((~full_df[label_col].isin(keep)).sum())
            if dropped_species > 0:
                print(
                    f"✓ Filtered {dropped_species} species with <"
                    f"{min_samples} recordings ({dropped_rows} rows dropped)"
                )
            full_df = full_df[full_df[label_col].isin(keep)].reset_index(drop=True)

        if len(full_df) == 0:
            raise RuntimeError(
                f"No samples remain after canonicalization + "
                f"min_samples_per_species={min_samples} filter. "
                f"Lower data.min_samples_per_species."
            )

        # ── Quick mode: cap samples per class ───────────────────────────
        if self.quick:
            q = self.base_config["quick"]
            max_per = q["max_samples_per_class"]
            n_classes = full_df[label_col].nunique()
            print(
                f"⚡ Quick mode: sampling up to {max_per} per class "
                f"across {n_classes} classes"
            )
            sampled_dfs = [
                g.sample(n=min(max_per, len(g)), random_state=self.base_seed)
                for _, g in full_df.groupby(label_col)
            ]
            self.df = pd.concat(sampled_dfs, ignore_index=True)
            self.df = self.df.sample(frac=1, random_state=self.base_seed).reset_index(
                drop=True
            )
            print(f"✓ Quick dataset: {len(self.df)} samples")
            return self.df

        # ── Standard distillation (optional) ────────────────────────────
        use_full_dataset = data_cfg["full_dataset"]

        if not use_full_dataset:
            requested_classes = data_cfg["num_classes"]
            requested_samples = data_cfg["num_samples_per_class"]
            print(
                f"🔬 Distilling dataset to {requested_classes} classes x "
                f"{requested_samples} samples each"
            )

            grouped = full_df.groupby(label_col)
            class_counts = grouped.size().sort_values(ascending=False)
            eligible_classes = class_counts[class_counts >= requested_samples]

            if len(eligible_classes) < requested_classes:
                top_class_counts = class_counts.head(requested_classes)
                max_possible = int(top_class_counts.min())

                warnings.warn(
                    f"Only {len(eligible_classes)} classes have at least "
                    f"{requested_samples} samples. Auto-reducing samples "
                    f"per class to {max_possible} (max common across top "
                    f"{requested_classes} classes)."
                )
                requested_samples = max_possible
                eligible_classes = class_counts[class_counts >= requested_samples]

                if len(eligible_classes) < requested_classes:
                    new_num_classes = len(eligible_classes)
                    warnings.warn(
                        f"Still only {len(eligible_classes)} classes "
                        f"available with {requested_samples} samples. "
                        f"Auto-reducing num_classes to {new_num_classes}."
                    )
                    requested_classes = new_num_classes

            selected_classes = sorted(
                eligible_classes.index[:requested_classes].tolist()
            )
            print(
                f"   Selected {len(selected_classes)} classes with "
                f"{requested_samples} samples each"
            )
            print(f"   Classes: {selected_classes}")

            sampled_dfs = []
            rng = np.random.RandomState(self.base_seed)
            for cls in selected_classes:
                cls_df = full_df[full_df[label_col] == cls]
                sampled = cls_df.sample(n=requested_samples, random_state=rng)
                sampled_dfs.append(sampled)

            self.df = pd.concat(sampled_dfs, ignore_index=True)
            print(f"✓ Final distilled dataset: {len(self.df)} samples")

            self.df = self.df.sample(frac=1, random_state=rng).reset_index(drop=True)

            self.base_config["data"]["num_classes"] = requested_classes
            self.base_config["data"]["num_samples_per_class"] = requested_samples
        else:
            self.df = full_df

        return self.df

    def _resolve_mode(self, sweep_name: Optional[str] = None) -> str:
        """Determine training mode for a given sweep.

        Single source of truth for mode resolution. ``main()`` and
        ``run_experiment()`` must both go through here — do not
        re-implement the decision inline.

        Args:
            sweep_name: Suite/sweep name, or ``None`` for a single run
                (no suite). ``None`` + ``mode="auto"`` defaults to
                ``"supervised"`` — there is no suite name to infer from.
        """
        if self.mode != "auto":
            return self.mode
        if sweep_name is not None:
            return "ssl" if is_ssl_suite(sweep_name) else "supervised"
        return "supervised"

    def _write_run_status(
        self,
        run_dir: Path,
        status: str,
        metrics: Dict = None,
        error: str = None,
        start_time: str = None,
        seed: int = None,
    ):
        """Write per-run run_status.json - local source of truth for Colab
        recovery. `seed` should be passed explicitly (run_seed) so the
        artifact is correct regardless of call ordering; falls back to the
        current self.seed when omitted."""
        payload = {
            "status": status,
            "run_dir": str(run_dir),
            "start_time": start_time,
            "end_time": datetime.now().isoformat(),
            "seed": seed if seed is not None else self.seed,
            "error": error,
            "metrics": metrics or {},
        }
        with open(Path(run_dir) / "run_status.json", "w") as f:
            json.dump(payload, f, indent=2, default=str)

    def create_experiment_run(
        self,
        sweep_name: str,
        run_index: int,
        hyperparams: Dict[str, Any],
        run_seed: int,
    ) -> tuple:
        """Create a unique directory and config for this experiment run."""
        if not self.experiment_dir:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            self.experiment_name = f"exp_{timestamp}"
            self.experiment_dir = self.results_dir / self.experiment_name
            self.experiment_dir.mkdir(parents=True, exist_ok=False)
            self.results_csv = self.experiment_dir / "results.csv"

        run_name = f"run_{run_index:04d}_{sweep_name}"
        run_dir = self.experiment_dir / run_name
        run_dir.mkdir(parents=True, exist_ok=False)

        run_config = self._merge_config_with_hyperparams(
            hyperparams, run_dir, run_name, run_seed
        )

        config_path = run_dir / "config.yaml"
        with open(config_path, "w") as f:
            yaml.dump(run_config, f, default_flow_style=False)

        return run_dir, run_config

    def _merge_config_with_hyperparams(
        self,
        hyperparams: Dict[str, Any],
        run_dir: Path,
        run_name: str,
        run_seed: int,
    ) -> Dict:
        """
        Merge base config with hyperparameter overrides.

        Uses ``merge_config_with_overrides`` (src/utils/configs.py) for
        the copy + dotted-path application. Every numeric value used in
        quick mode comes from ``config["quick"]``; there are no inline
        defaults in this method.
        """
        config = merge_config_with_overrides(self.base_config, hyperparams)

        # Defensive: ensure sections exist (defaults normally provide them,
        # but a caller using defaults_rel_path=None would miss them).
        for section in (
            "training",
            "model",
            "augmentation",
            "logging",
            "ssl",
            "experiment",
        ):
            if section not in config:
                config[section] = {}

        # ── Quick mode is authoritative — must win over sweep values ────
        if self.quick:
            q = self.base_config["quick"]
            config["training"]["epochs"] = q["epochs"]
            config["training"]["patience"] = q["patience"]
            config["training"]["warmup_epochs"] = q["warmup_epochs"]
            config["training"].pop("warmup_steps", None)

        # Per-run seed
        config["experiment"]["seed"] = run_seed

        # W&B identifiers. wandb_project comes from defaults — no fallback.
        config["logging"]["wandb_run_name"] = run_name
        config["logging"]["wandb_run_id"] = f"{self.experiment_name}_{run_name}"

        # Experiment metadata
        config["experiment"]["name"] = run_name
        config["experiment"]["experiment_group"] = self.experiment_name
        config["experiment"]["run_dir"] = str(run_dir)
        config["experiment"]["timestamp"] = datetime.now().isoformat()
        config["experiment"]["hyperparams"] = hyperparams
        if self.quick:
            config["experiment"]["quick_mode"] = True

        return config

    def log_run_result(
        self, run_index: int, sweep_name: str, hyperparams: Dict, metrics: Dict
    ):
        """Append run results to the results CSV."""
        row = {
            "run_id": run_index,
            "sweep_name": sweep_name,
            "timestamp": datetime.now().isoformat(),
        }
        row.update(hyperparams)
        row.update(metrics)

        if not self.results_csv.exists():
            with open(self.results_csv, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=row.keys())
                writer.writeheader()
                writer.writerow(row)
        else:
            existing_rows = []
            with open(self.results_csv, "r", newline="") as f:
                reader = csv.DictReader(f)
                existing_fieldnames = reader.fieldnames or []
                for r in reader:
                    existing_rows.append(r)

            all_fieldnames = list(dict.fromkeys(existing_fieldnames + list(row.keys())))

            with open(self.results_csv, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=all_fieldnames)
                writer.writeheader()
                for r in existing_rows:
                    writer.writerow(r)
                writer.writerow(row)

        self.run_counter += 1

    def run_experiment(
        self,
        run_index: int,
        sweep_name: str,
        hyperparams: Dict,
        dry_run: bool = False,
        mode: Optional[str] = None,
    ) -> Optional[Dict]:
        """Run a single training experiment.

        Args:
            run_index: 1-based run counter; determines the per-run seed
                (``base_seed + run_index - 1``) and the run directory suffix.
            sweep_name: Name used in the run directory and results CSV.
            hyperparams: Dotted-path overrides applied to the base config.
            dry_run: If True, skip training and only emit the resolved
                config + run_status.json.
            mode: Explicit trainer mode (``"supervised"`` or ``"ssl"``).
                When provided, ``_resolve_mode(sweep_name)`` is bypassed.
                This decouples trainer selection from the sweep name, which
                matters for single runs whose names (e.g. ``"single_ssl"``)
                do not match ``SSL_SUITE_PREFIXES`` and would therefore be
                mis-resolved to supervised under auto mode. When omitted,
                the mode is inferred from ``sweep_name`` via
                ``_resolve_mode`` — this preserves sweep behavior.
        """
        run_seed = self.base_seed + run_index - 1
        self.set_seed(run_seed)

        run_dir, run_config = self.create_experiment_run(
            sweep_name, run_index, hyperparams, run_seed
        )

        if mode is None:
            mode = self._resolve_mode(sweep_name)
        start_time = datetime.now().isoformat()

        if dry_run:
            print(f"  [{run_index}] [DRY RUN] [{mode}] Would train with: {hyperparams}")
            print(f"      Seed: {run_seed}")
            print(f"      Epochs: {run_config['training']['epochs']}")
            print(f"      Config: {run_dir}/config.yaml")
            self._write_run_status(
                run_dir, "dry_run", start_time=start_time, seed=run_seed
            )
            return None

        try:
            if mode == "ssl":
                trainer = SimCLRExperimentTrainer(run_config, run_dir)
            else:
                trainer = SupervisedTransformerExperimentTrainer(run_config, run_dir)

            print(f"\n  [{run_index}] [{mode}] Training: {hyperparams}")
            print(f"      Seed: {run_seed}")
            metrics = trainer.train(self.df)

            metrics = dict(metrics) if metrics else {}
            metrics["status"] = "success"
            metrics["experiment.seed"] = run_seed
            self.log_run_result(run_index, sweep_name, hyperparams, metrics)
            self._write_run_status(
                run_dir, "success", metrics, start_time=start_time, seed=run_seed
            )

            if mode == "ssl":
                print(
                    f"      ✓ Val Loss: {metrics.get('val_loss', 0):.4f} | "
                    f"Contrastive Acc: {metrics.get('val_contrastive_acc', 0):.4f}"
                )
            else:
                print(
                    f"      ✓ Accuracy: {metrics.get('accuracy', 0):.4f} | "
                    f"Macro F1: {metrics.get('macro_f1', 0):.4f}"
                )

            return metrics

        except Exception as e:
            tb = traceback.format_exc()
            print(f"      ✗ Error during training: {str(e)}\n{tb}")

            try:
                import wandb as _wandb

                if _wandb.run is not None:
                    _wandb.finish(exit_code=1)
            except Exception:
                pass

            error_metrics = {
                "status": "failed",
                "error": str(e),
                "error_traceback": tb,
                "experiment.seed": run_seed,
            }
            self.log_run_result(run_index, sweep_name, hyperparams, error_metrics)
            self._write_run_status(
                run_dir,
                "failed",
                error_metrics,
                error=str(e),
                start_time=start_time,
                seed=run_seed,
            )
            return None

    def save_experiment_summary(self, mode: str = "supervised"):
        """Generate a summary of the experiment."""
        summary_path = self.experiment_dir / "EXPERIMENT_SUMMARY.md"
        quick_note = " (⚡ quick)" if self.quick else ""
        summary = (
            f"# Experiment Summary\n"
            f"\n"
            f"**Experiment ID:** {self.experiment_name}\n"
            f"**Mode:** {mode}{quick_note}\n"
            f"**Date:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
            f"**Total Runs:** {self.run_counter}\n"
            f"**Base Seed:** {self.base_seed}\n"
            f"\n"
            f"## Results Location\n"
            f"- Detailed results: `{self.results_csv}`\n"
            f"- Run directories: `{self.experiment_dir}/run_XXXX_*/`\n"
            f"\n"
        )

        if self.results_csv.exists():
            try:
                df_results = pd.read_csv(self.results_csv)

                if "status" in df_results.columns:
                    df_results = df_results[df_results["status"] == "success"]

                if len(df_results) == 0:
                    summary += "### No successful runs to rank\n\n"
                elif mode == "ssl":
                    sort_col = "val_loss"
                    ascending = True
                    summary += "### Top 5 Runs by Val Loss (lowest first)\n\n"
                    summary += "| Run ID | Val Loss | Contrastive Acc | LR | Batch Size | Seed |\n"
                    summary += "|--------|----------|-----------------|-----|------------|------|\n"

                    df_sorted = df_results.sort_values(sort_col, ascending=ascending)
                    for _, row in df_sorted.head(5).iterrows():
                        summary += (
                            f"| {int(row['run_id'])} "
                            f"| {row.get('val_loss', 0):.4f} "
                            f"| {row.get('val_contrastive_acc', 0):.4f} "
                            f"| {row.get('training.learning_rate', 'N/A')} "
                            f"| {row.get('training.batch_size', 'N/A')} "
                            f"| {row.get('experiment.seed', 'N/A')} |\n"
                        )
                else:
                    sort_col = "accuracy"
                    ascending = False
                    summary += "### Top 5 Runs by Accuracy\n\n"
                    summary += "| Run ID | Accuracy | Macro F1 | Learning Rate | Batch Size | Seed |\n"
                    summary += "|--------|----------|----------|---------------|------------|------|\n"

                    df_sorted = df_results.sort_values(sort_col, ascending=ascending)
                    for _, row in df_sorted.head(5).iterrows():
                        summary += (
                            f"| {int(row['run_id'])} "
                            f"| {row.get('accuracy', 0):.4f} "
                            f"| {row.get('macro_f1', 0):.4f} "
                            f"| {row.get('training.learning_rate', 'N/A')} "
                            f"| {row.get('training.batch_size', 'N/A')} "
                            f"| {row.get('experiment.seed', 'N/A')} |\n"
                        )
            except Exception as e:
                summary += f"(Error reading results: {e})\n"

        summary += (
            f"\n"
            f"## Instructions\n"
            f"\n"
            f"1. Review `results.csv` for aggregate metrics across all runs\n"
            f"2. Inspect individual `run_XXXX_*/` directories for:\n"
            f"   - `config.yaml` - exact hyperparameters used\n"
            f"   - `label_mappings.json` - class name to index mapping\n"
            f"   - `checkpoint_best.pth` - trained model checkpoint\n"
            f"   - `training_metrics.json` - epoch-by-epoch training logs\n"
        )

        if mode == "ssl":
            summary += (
                f"   - `checkpoint_best.pth` - encoder-only weights (projection head excluded)\n"
                f"\n"
                f"## Next Steps\n"
                f"\n"
                f"After reviewing SSL results:\n"
                f"- Use best encoder checkpoint for linear probing evaluation\n"
                f"- Compare against supervised baseline\n"
            )
        else:
            summary += (
                f"   - `evaluation_metrics.json` - final test metrics\n"
                f"   - `confusion_matrix.png` - confusion matrix visualization\n"
                f"\n"
                f"## Next Steps\n"
                f"\n"
                f"After reviewing results:\n"
                f"- Identify best-performing configurations\n"
                f"- Use those as baseline for contrastive learning experiments\n"
            )

        if self.quick:
            q = self.base_config["quick"]
            summary += (
                f"\n"
                f"## ⚡ Quick Mode Notice\n"
                f"\n"
                f"This run was executed in **quick mode**:\n"
                f"- Epochs forced to {q['epochs']}\n"
                f"- Patience forced to {q['patience']}\n"
                f"- Warmup epochs forced to {q['warmup_epochs']} (warmup_steps removed)\n"
                f"- Max {q['max_samples_per_class']} samples per class\n"
                f"\n"
                f"These results are for **smoke-testing** only — do not\n"
                f"compare them against full-data baselines.\n"
            )

        with open(summary_path, "w") as f:
            f.write(summary)

        print(f"\n✓ Experiment summary saved to {summary_path}")


def main():
    parser = argparse.ArgumentParser(description="Run hyperparameter sweep experiments")
    parser.add_argument(
        "--suite",
        type=str,
        default=None,
        choices=list(SWEEP_SUITES.keys()),
        help=(
            "Which sweep suite to run. If omitted, runs a single experiment "
            "using --mode and --config."
        ),
    )
    parser.add_argument(
        "--mode",
        type=str,
        default=None,
        choices=["supervised", "ssl", "auto"],
        help=(
            "Training mode. Defaults to experiment.mode from "
            "configs/default_configs.yaml (usually 'auto')."
        ),
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help=(
            "Path to user config file. Defaults to "
            "experiment.default_config_path from configs/default_configs.yaml."
        ),
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        default=None,
        help=(
            "Directory to save experiment results. Defaults to "
            "experiment.results_dir from configs/default_configs.yaml."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print configurations without running training",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help=(
            "Smoke test: apply quick.* overrides from "
            "configs/default_configs.yaml (epochs, patience, warmup, data cap)"
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help=(
            "Base seed for reproducibility. Defaults to "
            "experiment.base_seed from configs/default_configs.yaml."
        ),
    )

    args = parser.parse_args()

    # Manager resolves every None from default_configs.yaml.
    manager = ExperimentManager(
        base_config_path=args.config,
        results_dir=args.results_dir,
        mode=args.mode,
        seed=args.seed,
        quick=args.quick,
    )

    # ── Single-run mode (no --suite provided) ────────────────────────────
    if args.suite is None:
        effective_mode = manager._resolve_mode(None)
        if manager.mode == "auto":
            print(
                "ℹ️  No --suite provided and mode=auto → defaulting to "
                "supervised. Pass --mode ssl for SSL training."
            )

        sweep_name = f"single_{effective_mode}"

        print(f"\n{'='*80}")
        print(f"🚀 Running Single Experiment")
        print(f"   Mode: {effective_mode}")
        print(f"   Config: {manager.base_config_path}")
        print(f"   Base Seed: {manager.base_seed}")
        if manager.quick:
            q = manager.base_config["quick"]
            print(
                f"   ⚡ QUICK MODE: {q['epochs']} epochs, "
                f"patience {q['patience']}, "
                f"warmup {q['warmup_epochs']}, "
                f"max {q['max_samples_per_class']}/class"
            )
        print(f"{'='*80}\n")

        if not args.dry_run:
            try:
                manager.load_data()
            except FileNotFoundError as e:
                print(f"❌ Error: {e}")
                sys.exit(1)

        manager.run_experiment(
            1,
            sweep_name,
            {},
            dry_run=args.dry_run,
            mode=effective_mode,
        )
        manager.save_experiment_summary(mode=effective_mode)

        print(f"\n{'='*80}")
        print(f"✅ Experiment complete!")
        print(f"📁 Results saved to: {manager.experiment_dir}")
        print(f"{'='*80}\n")

        print("📖 Next Steps:")
        print(f"   1. cd {manager.experiment_dir}")
        print(f"   2. Review EXPERIMENT_SUMMARY.md for overview")
        print(f"   3. Inspect run_0001_{sweep_name}/ for details")
        print()
        return

    # ── Sweep-suite mode ─────────────────────────────────────────────────
    sweep_suite = SWEEP_SUITES[args.suite]

    effective_mode = manager._resolve_mode(args.suite)

    print(f"\n{'='*80}")
    print(f"🚀 Running Experiment Suite: {args.suite}")
    print(f"   Mode: {effective_mode}")
    print(f"   Config: {manager.base_config_path}")
    print(f"   Base Seed: {manager.base_seed}")
    if manager.quick:
        q = manager.base_config["quick"]
        print(
            f"   ⚡ QUICK MODE: {q['epochs']} epochs, "
            f"patience {q['patience']}, "
            f"warmup {q['warmup_epochs']}, "
            f"max {q['max_samples_per_class']}/class"
        )
    print(f"{'='*80}\n")

    total_runs = sum(len(sweep.generate_configs()) for sweep in sweep_suite)
    print(f"📊 Total configurations to run: {total_runs}")

    if not args.dry_run:
        # Display-only estimates; not functional defaults.
        est_min = 1 if manager.quick else 10
        print(
            f"⚠️  This will take approximately {total_runs * est_min} minutes "
            f"(assuming ~{est_min} min/run)"
        )
        print(f"💾 Results will be saved to: {manager.results_dir}\n")

        try:
            manager.load_data()
        except FileNotFoundError as e:
            print(f"❌ Error: {e}")
            sys.exit(1)

    run_index = 1

    for sweep in sweep_suite:
        print(f"\n{'─'*80}")
        print(f"📋 Sweep: {sweep.name}")
        print(f"   Description: {sweep.description}")
        print(f"{'─'*80}")

        configs = sweep.generate_configs()
        print(f"   Configurations: {len(configs)}\n")

        for hyperparams in configs:
            manager.run_experiment(
                run_index, sweep.name, hyperparams, dry_run=args.dry_run
            )
            run_index += 1

    manager.save_experiment_summary(mode=effective_mode)

    print(f"\n{'='*80}")
    print(f"✅ Experiment complete!")
    print(f"📁 Results saved to: {manager.experiment_dir}")
    print(f"{'='*80}\n")

    print("📖 Next Steps:")
    print(f"   1. cd results/{manager.experiment_name}")
    print(f"   2. cat results.csv | head -20  # View top results")
    print(f"   3. Review EXPERIMENT_SUMMARY.md for overview")
    print(f"   4. Inspect individual run_XXXX_*/ directories for details")
    print()


if __name__ == "__main__":
    main()
