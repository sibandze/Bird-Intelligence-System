# tests/test_portable_metadata.py
"""Tests for environment-portable metadata CSVs and runtime path resolution."""

import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

# Ensure the repo root is importable when tests are run directly
# (e.g. `pytest tests/test_ssl_data_pipeline.py` without `PYTHONPATH=.`).
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from experiments.experiment_runner import ExperimentManager
from src.data.datasets import (
    BaseSpectrogramDataset,
    SimCLRDataset,
    SupervisedBirdSongDataset,
    resolve_spectrogram_paths,
)
from src.data.datasets.ssl import SimCLREvalDataset
from src.data.run_pipeline import run_data_pipeline
from src.trainers import (
    SimCLRExperimentTrainer,
    SupervisedTransformerExperimentTrainer,
)


def _write_dummy_npy(path: Path, n_mels: int = 128, n_frames: int = 200) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.full((n_mels, n_frames), -40.0, dtype=np.float32)
    np.save(path, arr)


def test_run_pipeline_omits_absolute_spectrogram_path(tmp_path):
    """Output CSV from run_data_pipeline must not contain local_spectrogram_path."""
    raw_dir = tmp_path / "raw_audio"
    npy_dir = tmp_path / "processed_spectrograms"
    meta_dir = tmp_path / "metadata"
    source_csv = tmp_path / "source.csv"

    pd.DataFrame(
        [
            {
                "common_name": "Common Ostrich",
                "scientific_name": "Struthio camelus",
                "Download_link": "https://example.com/1.ogg",
                "xc_id": "XC1001",
            },
            {
                "common_name": "Barn Owl",
                "scientific_name": "Tyto alba",
                "Download_link": "https://example.com/2.ogg",
                "xc_id": "XC1002",
            },
        ]
    ).to_csv(source_csv, index=False)

    # Pre-populate one cached spectrogram to exercise both cached & new paths.
    cached_name = "XC1001_sr32000_nfft2048_hop512_nmel128.npy"
    _write_dummy_npy(npy_dir / cached_name, n_frames=180)

    def fake_download(url, filename, output_dir):
        audio_path = Path(output_dir) / filename
        audio_path.parent.mkdir(parents=True, exist_ok=True)
        audio_path.write_bytes(b"fake-ogg")
        return True

    def fake_preprocess(audio_path, out_path, **kwargs):
        _write_dummy_npy(Path(out_path), n_frames=220)
        return True

    config = {
        "data": {
            "data_csv": str(source_csv),
            "raw_audio_dir": str(raw_dir),
            "processed_npy_dir": str(npy_dir),
            "metadata_dir": str(meta_dir),
            "raw_label_column": "scientific_name",
            "label_column": "canonical_species",
            "canonicalize_species": True,
        },
        "audio": {
            "sr": 32000,
            "n_fft": 2048,
            "hop_length": 512,
            "n_mels": 128,
        },
    }

    with (
        patch("src.data.run_pipeline.download_audio", side_effect=fake_download),
        patch(
            "src.data.run_pipeline.preprocess_and_save",
            side_effect=fake_preprocess,
        ),
    ):
        run_data_pipeline(config)

    out_csv = meta_dir / "metadata_sr32000_nfft2048_hop512_nmel128.csv"
    assert out_csv.exists()
    out_df = pd.read_csv(out_csv)

    assert len(out_df) == 2
    assert "local_spectrogram_path" not in out_df.columns
    assert list(out_df["spectrogram_filename"]) == [
        "XC1001_sr32000_nfft2048_hop512_nmel128.npy",
        "XC1002_sr32000_nfft2048_hop512_nmel128.npy",
    ]
    assert list(out_df["total_frames"]) == [180, 220]


def test_resolve_spectrogram_paths_adds_and_overrides_stale_paths(tmp_path):
    """resolve_spectrogram_paths computes paths for the current environment."""
    target_dir = tmp_path / "kaggle_specs"

    portable_df = pd.DataFrame(
        {
            "rc_id": ["XC1"],
            "spectrogram_filename": ["XC1_spec.npy"],
        }
    )
    resolved = resolve_spectrogram_paths(portable_df, target_dir)
    assert "local_spectrogram_path" not in portable_df.columns
    assert resolved["local_spectrogram_path"].iloc[0] == str(
        target_dir / "XC1_spec.npy"
    )

    stale_df = pd.DataFrame(
        {
            "rc_id": ["XC1"],
            "spectrogram_filename": ["XC1_spec.npy"],
            "local_spectrogram_path": [
                "/content/Bird-Intelligence-System/data/XC1_spec.npy"
            ],
        }
    )
    refreshed = resolve_spectrogram_paths(stale_df, target_dir)
    assert refreshed["local_spectrogram_path"].iloc[0] == str(
        target_dir / "XC1_spec.npy"
    )


def test_resolve_spectrogram_paths_legacy_and_error():
    legacy_df = pd.DataFrame({"local_spectrogram_path": ["/legacy/spec.npy"]})
    assert resolve_spectrogram_paths(legacy_df, "/ignored").equals(legacy_df)

    with pytest.raises(KeyError, match="spectrogram_filename"):
        resolve_spectrogram_paths(pd.DataFrame({"rc_id": ["XC1"]}), "/some/dir")


def test_datasets_load_from_spectrogram_dir_without_absolute_csv_path(tmp_path):
    """Datasets resolve files via spectrogram_dir + spectrogram_filename."""
    spec_dir = tmp_path / "specs"
    fname = "XC42_sr32000_nfft2048_hop512_nmel128.npy"
    _write_dummy_npy(spec_dir / fname, n_mels=128, n_frames=192)

    # Portable DataFrame (no total_frames, stale local_spectrogram_path) to
    # exercise both _get_total_frames fallback and _extract_window_tensor.
    df_portable = pd.DataFrame(
        {
            "rc_id": ["XC42"],
            "canonical_species": ["Tyto alba"],
            "spectrogram_filename": [fname],
            "local_spectrogram_path": ["/nonexistent/colab/path/wrong.npy"],
        }
    )

    common_kw = dict(
        df=df_portable,
        segment_size=128,
        min_db=-80.0,
        max_db=0.0,
        window_config={"strategy": "sliding", "stride": 128},
        spectrogram_dir=spec_dir,
    )

    base_ds = BaseSpectrogramDataset(**common_kw)
    assert len(base_ds) == 1
    assert base_ds._extract_window_tensor(base_ds.windows[0]).shape == (128, 128)

    sup_ds = SupervisedBirdSongDataset(
        label_column="canonical_species",
        return_recording_id=True,
        **common_kw,
    )
    x, y, rid = sup_ds[0]
    assert x.shape == (128, 128)
    assert int(y) == 0
    assert rid == "XC42"

    ssl_ds = SimCLRDataset(**common_kw)
    x1, x2 = ssl_ds[0]
    assert x1.shape == (128, 128)
    assert x2.shape == (128, 128)

    eval_ds = SimCLREvalDataset(
        label_column="canonical_species",
        recording_id_column="rc_id",
        **common_kw,
    )
    ex, ey, erid = eval_ds[0]
    assert ex.shape == (128, 128)
    assert ey == "Tyto alba"
    assert erid == "XC42"


def test_experiment_manager_load_data_resolves_paths(tmp_path):
    """ExperimentManager.load_data attaches local_spectrogram_path for current env."""
    meta_dir = tmp_path / "metadata"
    npy_dir = tmp_path / "processed_spectrograms"
    results_dir = tmp_path / "results"
    meta_dir.mkdir()
    npy_dir.mkdir()

    csv_path = meta_dir / "metadata_sr32000_nfft2048_hop512_nmel128.csv"
    pd.DataFrame(
        [
            {
                "common_name": "Barn Owl",
                "scientific_name": "Tyto alba",
                "canonical_species": "Tyto alba",
                "Download_link": "https://example.com/1.ogg",
                "xc_id": "XC1",
                "rc_id": "XC1",
                "spectrogram_filename": "XC1_sr32000_nfft2048_hop512_nmel128.npy",
                "total_frames": 256,
            }
        ]
    ).to_csv(csv_path, index=False)

    config = {
        "experiment": {
            "results_dir": str(results_dir),
            "base_seed": 42,
            "mode": "ssl",
        },
        "data": {
            "metadata_dir": str(meta_dir),
            "processed_npy_dir": str(npy_dir),
            "label_column": "canonical_species",
            "min_samples_per_species": 1,
            "full_dataset": True,
            "num_classes": 1,
            "num_samples_per_class": 1,
        },
        "audio": {
            "sr": 32000,
            "n_fft": 2048,
            "hop_length": 512,
            "n_mels": 128,
        },
        "quick": {"max_samples_per_class": 5},
    }

    with patch(
        "experiments.experiment_runner.load_and_resolve_config",
        return_value=config,
    ):
        mgr = ExperimentManager(base_config_path="configs/config.yaml", quick=False)

    df = mgr.load_data(mode="ssl")
    assert df["local_spectrogram_path"].iloc[0] == str(
        npy_dir / "XC1_sr32000_nfft2048_hop512_nmel128.npy"
    )


def test_trainers_accept_portable_dataframe_without_absolute_paths(tmp_path):
    """Both trainers build working dataloaders from CSVs lacking local_spectrogram_path."""
    npy_dir = tmp_path / "specs"
    rows = []
    for i in range(6):
        species = "Species A" if i < 3 else "Species B"
        fname = f"XC{i}.npy"
        _write_dummy_npy(npy_dir / fname, n_mels=128, n_frames=192)
        rows.append(
            {
                "rc_id": f"XC{i}",
                "canonical_species": species,
                "spectrogram_filename": fname,
                "total_frames": 192,
                "recordist": f"rec_{i}",
                "date": "2020-01-01",
                "country": "loc",
            }
        )
    portable_df = pd.DataFrame(rows)

    base_config = {
        "experiment": {"seed": 42},
        "data": {
            "processed_npy_dir": str(npy_dir),
            "label_column": "canonical_species",
            "split_by_individual": True,
            "individual_id_columns": ["recordist", "date", "country"],
            "val_fraction": 0.34,
            "test_fraction": 0.0,
            "recording_id_column": "rc_id",
            "recording_id_fallback_column": "spectrogram_filename",
        },
        "audio": {
            "sr": 32000,
            "hop_length": 512,
            "segment_size": 128,
            "min_db": -80.0,
            "max_db": 0.0,
        },
        "window": {"strategy": "sliding", "stride": 128},
        "training": {
            "device": "cpu",
            "mixed_precision": {"enabled": False, "use_bfloat16": False},
            "batch_size": 2,
            "num_workers": 0,
            "patience": 2,
            "min_delta": 0.0,
            "early_stop_below_lr": None,
            "smoothing_window": 1,
            "label_smoothing": 0.0,
            "weight_decay": 0.01,
        },
        "augmentation": {"enabled": False},
        "acoustic_augmentation": {"enabled": False},
        "ssl": {
            "knn_eval": {
                "enabled": True,
                "k": 1,
                "metric": "cosine",
                "aggregation": "mean",
                "window_strategy": "center",
                "windows_per_recording": 1,
                "adaptive": False,
                "adaptive_min_windows": 1,
                "adaptive_max_windows": 5,
                "adaptive_max_spacing_seconds": 10.0,
            }
        },
    }

    sup_trainer = SupervisedTransformerExperimentTrainer(
        base_config, tmp_path / "sup_run", callbacks=[]
    )
    sup_trainer.get_dataloaders(portable_df)
    xb, yb = next(iter(sup_trainer.train_loader))
    assert xb.shape[1:] == (128, 128)
    assert yb.shape[0] == xb.shape[0]

    ssl_trainer = SimCLRExperimentTrainer(
        base_config, tmp_path / "ssl_run", callbacks=[]
    )
    ssl_trainer.get_dataloaders(portable_df)
    x1, x2 = next(iter(ssl_trainer.train_loader))
    assert x1.shape[1:] == (128, 128)
    assert x2.shape[1:] == (128, 128)
    ex, ey, erids = next(iter(ssl_trainer.val_eval_loader))
    assert ex.shape[1:] == (128, 128)
    assert len(erids) == ex.shape[0]


def test_run_pipeline_preserves_and_normalizes_optional_metadata(tmp_path):
    """Source columns like recordist_name/Date/Country map to recordist/date/country."""
    raw_dir = tmp_path / "raw_audio"
    npy_dir = tmp_path / "processed_spectrograms"
    meta_dir = tmp_path / "metadata"
    source_csv = tmp_path / "birds_voices.csv"

    pd.DataFrame(
        [
            {
                "common_name": "Common Ostrich",
                "scientific_name": "Struthio camelus australis",
                "recordist_name": "Frank Lambert",
                "recording_length": "0:53",
                "Date": "2019-10-30",
                "TYPE": "call",
                "xc_id": "XC516153",
                "Time": "08:05",
                "Country": "South Africa",
                "Download_link": "https://xeno-canto.org/516153/download",
            }
        ]
    ).to_csv(source_csv, index=False)

    cached_name = "XC516153_sr32000_nfft2048_hop512_nmel128.npy"
    _write_dummy_npy(npy_dir / cached_name, n_frames=3349)

    config = {
        "data": {
            "data_csv": str(source_csv),
            "raw_audio_dir": str(raw_dir),
            "processed_npy_dir": str(npy_dir),
            "metadata_dir": str(meta_dir),
            "raw_label_column": "scientific_name",
            "label_column": "canonical_species",
            "canonicalize_species": True,
        },
        "audio": {
            "sr": 32000,
            "n_fft": 2048,
            "hop_length": 512,
            "n_mels": 128,
        },
    }

    run_data_pipeline(config)

    out_csv = meta_dir / "metadata_sr32000_nfft2048_hop512_nmel128.csv"
    out_df = pd.read_csv(out_csv)

    assert len(out_df) == 1
    assert out_df["recordist"].iloc[0] == "Frank Lambert"
    assert out_df["date"].iloc[0] == "2019-10-30"
    assert out_df["country"].iloc[0] == "South Africa"
    assert out_df["canonical_species"].iloc[0] == "Struthio camelus"
    assert "recordist_name" not in out_df.columns
    assert "Date" not in out_df.columns
    assert "Country" not in out_df.columns
