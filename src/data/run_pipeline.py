# src/data/run_pipeline.py
"""Data preparation: download audio, preprocess spectrograms, write metadata.

This script is a batch step, not an experiment step. It:

  1. Reads the source metadata CSV.
  2. Canonicalizes raw species labels to ``Genus species`` binomials
     (writes them to ``data.label_column``, e.g. ``canonical_species``).
  3. Downloads any missing audio into ``data.raw_audio_dir``.
  4. Preprocesses any missing spectrograms into ``data.processed_npy_dir``.
  5. Writes ONE metadata CSV per (sr, n_fft, hop_length, n_mels) signature,
     containing every row from the source that has the required fields.

It does NOT filter by class, min-sample count, or split. Those decisions
belong to ``experiments/experiment_runner.py::load_data`` because they
change per experiment while this script runs rarely.

Rerun this script when:
  - New recordings are added to the source CSV.
  - The audio config changes (sr, n_fft, hop_length, n_mels).
  - The source CSV schema changes (new columns to preserve).

Do NOT rerun it to change ``full_dataset``, ``num_classes``,
``num_samples_per_class``, ``min_samples_per_species``, ``window.stride``,
or anything else experiment-scoped — those are consumed downstream.
"""

import os
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from .download import download_audio
from .process_audio import preprocess_and_save
from .canonical_species import canonical_species

# Required in the source CSV; abort if any are missing.
_REQUIRED_SOURCE_COLUMNS = ("common_name", "Download_link", "xc_id")

# Optional — preserved in the output CSV if present (normalized to canonical
# lowercase names). These are needed by downstream split-by-individual logic;
# if a source CSV doesn't have them, split-by-individual will fall back to
# per-recording split with a warning.
_OPTIONAL_SOURCE_COLUMNS = (
    "recordist",
    "date",
    "location",
    "country",
    "latitude",
    "longitude",
)

# Canonical output name -> accepted source column aliases (checked in priority
# order, matching exact names first and then case-insensitive variants).
_OPTIONAL_COLUMN_ALIASES = {
    "recordist": ("recordist", "recordist_name"),
    "date": ("date",),
    "location": ("location",),
    "country": ("country",),
    "latitude": ("latitude",),
    "longitude": ("longitude",),
}


def _resolve_optional_columns(
    src_df: pd.DataFrame, excluded: set[str]
) -> dict[str, str]:
    """Map canonical optional column names to matching columns in ``src_df``."""
    lower_to_col: dict[str, str] = {}
    for col in src_df.columns:
        lower_to_col.setdefault(col.lower(), col)

    resolved: dict[str, str] = {}
    for target in _OPTIONAL_SOURCE_COLUMNS:
        if target in excluded:
            continue
        aliases = _OPTIONAL_COLUMN_ALIASES.get(target, (target,))
        for alias in aliases:
            if alias in src_df.columns and alias not in excluded:
                resolved[target] = alias
                break
            matched = lower_to_col.get(alias.lower())
            if matched is not None and matched not in excluded:
                resolved[target] = matched
                break
    return resolved


def get_spectrogram_frames(npy_path: str) -> int:
    """Read T dimension from a saved spectrogram via mmap (no full load)."""
    try:
        mel = np.load(npy_path, mmap_mode="r")
        return mel.shape[1]  # [n_mels, T]
    except Exception:
        return 0


def _metadata_csv_path(config, data_cfg, audio_cfg) -> Path:
    """Output metadata CSV path keyed by the audio-config signature.

    The filename contains the same ``sr{n}_nfft{n}_hop{n}_nmel{n}``
    signature that ``resolve_metadata_csv_path`` matches against, so
    downstream lookups work unchanged.
    """
    return Path(data_cfg["metadata_dir"]) / (
        f"metadata_sr{audio_cfg['sr']}_nfft{audio_cfg['n_fft']}"
        f"_hop{audio_cfg['hop_length']}_nmel{audio_cfg['n_mels']}.csv"
    )


def _warn_on_stale_csvs(output_path: Path, signature: str) -> None:
    """Warn if another metadata CSV shares the audio signature.

    ``resolve_metadata_csv_path`` raises on multiple matches, so surfacing
    the conflict here avoids a confusing error at the next step.
    """
    sig_lower = signature.lower()
    stale = [
        p
        for p in output_path.parent.glob("*.csv")
        if sig_lower in p.stem.lower() and p.name != output_path.name
    ]
    if stale:
        warnings.warn(
            f"Stale metadata CSVs with the same audio signature exist in "
            f"{output_path.parent}:\n"
            + "\n".join(f"  {p.name}" for p in stale)
            + "\nresolve_metadata_csv_path() will refuse to pick one. "
            "Delete the unused file(s).",
            stacklevel=2,
        )


def _build_processed_row(
    row: pd.Series, rc_id: str, npy_filename: str, total_frames: int
) -> dict:
    """Build an output metadata row without environment-specific absolute paths."""
    row_dict = row.to_dict()
    row_dict["rc_id"] = rc_id
    row_dict["spectrogram_filename"] = npy_filename
    row_dict["total_frames"] = total_frames
    return row_dict


def run_data_pipeline(config):
    """Download + preprocess + canonicalize + write metadata CSV.

    Args:
        config: Fully resolved config from
            ``src.utils.configs.load_and_resolve_config``.

    Required config keys:
        data.data_csv, data.raw_audio_dir, data.processed_npy_dir,
        data.metadata_dir, data.raw_label_column, data.label_column,
        data.canonicalize_species,
        audio.sr, audio.n_fft, audio.hop_length, audio.n_mels

    Output CSV columns:
        common_name, <raw_label_column>, <label_column>, Download_link,
        xc_id, rc_id, spectrogram_filename, total_frames, and any of
        recordist/date/location/country/latitude/longitude that exist in
        the source CSV.
    """
    start_time = time.time()
    data_cfg = config["data"]
    audio_cfg = config["audio"]

    RAW_AUDIO_DIR = Path(data_cfg["raw_audio_dir"])
    PROCESSED_NPY_DIR = Path(data_cfg["processed_npy_dir"])

    raw_label_col = data_cfg["raw_label_column"]
    label_col = data_cfg["label_column"]
    canonicalize = data_cfg["canonicalize_species"]

    if raw_label_col == label_col:
        raise ValueError(
            f"data.raw_label_column == data.label_column ({label_col!r}). "
            f"Set them to distinct columns (e.g. 'scientific_name' and "
            f"'canonical_species') so the raw annotation is preserved."
        )

    os.makedirs(RAW_AUDIO_DIR, exist_ok=True)
    os.makedirs(PROCESSED_NPY_DIR, exist_ok=True)

    print("==================================================")
    print("Starting Data Pipeline")
    print("==================================================")

    # ── Load source metadata ────────────────────────────────────────
    print("\nLoading metadata...")
    src_df = pd.read_csv(data_cfg["data_csv"])

    missing_required = [c for c in _REQUIRED_SOURCE_COLUMNS if c not in src_df.columns]
    if raw_label_col not in src_df.columns:
        missing_required.append(raw_label_col)
    if missing_required:
        raise KeyError(
            f"Source metadata CSV ({data_cfg['data_csv']}) is missing "
            f"required columns: {missing_required}. "
            f"Check data.raw_label_column and the CSV schema."
        )

    required_cols = list(_REQUIRED_SOURCE_COLUMNS) + [raw_label_col]
    optional_map = _resolve_optional_columns(src_df, excluded=set(required_cols))
    keep_cols = required_cols + list(optional_map.values())
    rename_map = {src: dst for dst, src in optional_map.items() if src != dst}

    n_before = len(src_df)
    df = (
        src_df[keep_cols]
        .rename(columns=rename_map)
        .dropna(subset=["Download_link", "xc_id", raw_label_col])
        .reset_index(drop=True)
    )
    n_dropped_na = n_before - len(df)
    print(
        f"✓ Loaded {n_before:,} rows "
        f"(dropped {n_dropped_na:,} with missing required fields)"
    )

    # ── Canonicalize (once) ─────────────────────────────────────────
    if canonicalize:
        df[label_col] = df[raw_label_col].apply(canonical_species)
        n_raw = df[raw_label_col].nunique()
        n_canon = df[label_col].nunique()
        print(
            f"✓ Canonicalized {raw_label_col} -> {label_col}: "
            f"{n_raw} raw labels -> {n_canon} species"
        )
    else:
        df[label_col] = df[raw_label_col]
        print(
            f"ℹ️  canonicalize_species=false; {label_col} mirrors "
            f"{raw_label_col} ({df[label_col].nunique()} labels)"
        )

    total_rows = len(df)
    print(f"\nRows to download/preprocess: {total_rows:,}")

    # ── Download + preprocess each row ─────────────────────────────
    processed_rows = []
    processed_count = 0
    skipped_count = 0
    failed_count = 0

    pbar = tqdm(
        df.iterrows(),
        total=total_rows,
        desc="Processing audio",
        unit="file",
    )

    for _, row in pbar:
        rc_id = str(row["xc_id"])
        url = row["Download_link"]

        audio_filename = f"{rc_id}.ogg"
        npy_filename = (
            f"{rc_id}_sr{audio_cfg['sr']}_nfft{audio_cfg['n_fft']}"
            f"_hop{audio_cfg['hop_length']}_nmel{audio_cfg['n_mels']}.npy"
        )
        local_audio_path = RAW_AUDIO_DIR / audio_filename
        local_npy_path = PROCESSED_NPY_DIR / npy_filename

        # ── A) Cached spectrogram? ────────────────────────────────
        if local_npy_path.exists():
            total_frames = get_spectrogram_frames(str(local_npy_path))
            if total_frames > 0:
                processed_rows.append(
                    _build_processed_row(row, rc_id, npy_filename, total_frames)
                )
                skipped_count += 1
                pbar.set_postfix(
                    proc=processed_count,
                    skip=skipped_count,
                    fail=failed_count,
                )
                continue
            tqdm.write(
                f"⚠️ Corrupted cached spectrogram for {rc_id}, " f"reprocessing..."
            )
            # Fall through to re-download / re-preprocess

        # ── B) Download audio if missing ──────────────────────────
        if not local_audio_path.exists():
            downloaded = download_audio(
                url, audio_filename, output_dir=str(RAW_AUDIO_DIR)
            )
            if not downloaded:
                tqdm.write(f"⚠️ Failed downloading {rc_id}")
                failed_count += 1
                pbar.set_postfix(
                    proc=processed_count,
                    skip=skipped_count,
                    fail=failed_count,
                )
                continue

        # ── C) Preprocess to .npy ─────────────────────────────────
        success = preprocess_and_save(
            str(local_audio_path),
            str(local_npy_path),
            sr=audio_cfg["sr"],
            n_fft=audio_cfg["n_fft"],
            hop_length=audio_cfg["hop_length"],
            n_mels=audio_cfg["n_mels"],
        )

        if success:
            total_frames = get_spectrogram_frames(str(local_npy_path))
            processed_rows.append(
                _build_processed_row(row, rc_id, npy_filename, total_frames)
            )
            processed_count += 1
        else:
            tqdm.write(f"⚠️ Could not create spectrogram for {rc_id}")
            failed_count += 1

        pbar.set_postfix(proc=processed_count, skip=skipped_count, fail=failed_count)

    # ── Write output CSV ───────────────────────────────────────────
    if not processed_rows:
        print("\n⚠️ No samples were successfully processed!")
        return

    output_metadata_csv = _metadata_csv_path(config, data_cfg, audio_cfg)
    output_metadata_csv.parent.mkdir(parents=True, exist_ok=True)

    signature = (
        f"sr{audio_cfg['sr']}_nfft{audio_cfg['n_fft']}"
        f"_hop{audio_cfg['hop_length']}_nmel{audio_cfg['n_mels']}"
    )
    _warn_on_stale_csvs(output_metadata_csv, signature)

    final_df = pd.DataFrame(processed_rows)
    final_df.to_csv(output_metadata_csv, index=False)

    # ── Summary ────────────────────────────────────────────────────
    elapsed_time = time.time() - start_time
    mins, secs = divmod(int(elapsed_time), 60)
    hrs, mins = divmod(mins, 60)
    time_str = f"{hrs}h {mins}m {secs}s" if hrs > 0 else f"{mins}m {secs}s"

    mean_frames = final_df["total_frames"].mean()
    min_frames = int(final_df["total_frames"].min())
    max_frames = int(final_df["total_frames"].max())

    print("\n==================================================")
    print("Pipeline Complete")
    print("==================================================")
    print(f"Species in output    : {final_df[label_col].nunique():,}")
    print(f"Requested rows       : {total_rows:,}")
    print(f"Processed            : {processed_count:,}")
    print(f"Skipped (cached)     : {skipped_count:,}")
    print(f"Failed               : {failed_count:,}")
    print(f"Total retained       : {len(final_df):,}")
    print(f"\nFrame statistics:")
    print(f"  Mean frames        : {mean_frames:.1f}")
    print(f"  Min frames         : {min_frames}")
    print(f"  Max frames         : {max_frames}")
    print(f"\nMetadata CSV         : {output_metadata_csv.name}")
    print(f"Raw audio retained   : {RAW_AUDIO_DIR}")
    print(f"Elapsed time         : {time_str}")
    print("==================================================")
    print(
        "\nNote: no class filtering or balancing was applied. "
        "Use data.min_samples_per_species / data.num_classes / "
        "data.num_samples_per_class in experiment_runner to curate."
    )
    print("==================================================\n")
