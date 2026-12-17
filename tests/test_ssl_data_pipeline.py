#testd/test_ssl_data_pipeline.py
"""Tests for SSL data pipeline: augmentations, windowing, datasets, collate fns."""

import sys
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader

# Ensure the repo root is importable when tests are run directly
# (e.g. `pytest tests/test_ssl_data_pipeline.py` without `PYTHONPATH=.`).
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.data.augmentations import (
    AcousticAugmentation,
    AugmentationPipeline,
    BaseAugmentation,
    SpecAugmentation,
)
from src.data.datasets import (
    BYOLDataset,
    MoCoDataset,
    SimCLRDataset,
    SSLBirdSongDataset,
    SupervisedBirdSongDataset,
)
from src.data.datasets.ssl import (
    SimCLREvalDataset,
    byol_collate_fn,
    moco_collate_fn,
    simclr_collate_fn,
    simclr_eval_collate_fn,
)
from src.data.windowing import (
    CenterWindowStrategy,
    RandomWindowStrategy,
    SlidingWindowStrategy,
    WindowIndex,
    build_window_strategy,
)
from src.data.windowing.strategies import QueueWindowStrategy, build_valid_starts


# ============================================================================
# Fixtures
# ============================================================================


@pytest.fixture
def mock_metadata_df():
    """Create a minimal metadata DataFrame."""
    return pd.DataFrame(
        {
            "rc_id": ["XC1", "XC2", "XC3"],
            "scientific_name": ["Species_A", "Species_B", "Species_A"],

class TestSpecAugmentation:
    """Test SpecAugment (frequency/time masking)."""

    @pytest.mark.parametrize(
        "shape",
        [
            (128, 300),       # 2D [F, T] (dataset item shape)
            (1, 128, 300),    # 3D single [C, F, T]
            (3, 128, 300),    # 3D batch [B, F, T]
            (2, 1, 128, 300), # 4D [B, C, F, T]
        ],
    )
    def test_shape_preservation(self, shape):
        """Masking should preserve 2D, 3D, and 4D tensor shapes."""
        aug = SpecAugmentation(
            freq_mask_param=10,
            time_mask_param=20,
            prob=1.0,
        )
        x = torch.rand(*shape)
        x_aug = aug(x)
        assert x_aug.shape == x.shape

    def test_frequency_masking(self):
        """Should zero out frequency bands on 2D and 3D inputs."""
        aug = SpecAugmentation(
            num_freq_masks=1,
            freq_mask_param=50,
            num_time_masks=0,
            time_mask_param=0,
            prob=1.0,
        )
        x_3d = torch.ones(1, 128, 256)
        x_aug_3d = aug(x_3d)
        freq_means = x_aug_3d[0].mean(dim=1)
        assert (freq_means < 1.0).any(), "No frequency masking applied"
        assert (freq_means == 0.0).any(), "No frequencies fully zeroed"

        x_2d = torch.ones(128, 256)
        x_aug_2d = aug(x_2d)
        assert (x_aug
            ]
        )
        pipeline(torch.rand(1, 128, 256))
        assert calls == ["first", "second"]

    def test_combined_pipeline(self):
        """Acoustic + SpecAugment should work together."""
        pipeline = AugmentationPipeline(
            [
                AcousticAugmentation(noise_level=0.01, noise_prob=1.0),
                SpecAugmentation(prob=1.0, freq_mask_param=10),
            ]
        )
        x = torch.rand(2, 128, 256)
        x_aug = pipeline(x)
        assert x_aug.shape == x.shape
        assert not torch.equal(x, x_aug), "Combined pipeline had no effect"

    def test_pipeline_disable(self):
        """Disabled pipeline should pass through."""
        pipeline = AugmentationPipeline(
            [AcousticAugmentation(noise_level=1.0)],
            enabled=False,
        )
        x = torch.ones(1, 128, 256)
        assert torch.equal(pipeline(x), x)

    def test_pipeline_repr(self):
        """String representation should list augmentations."""
        pipeline = AugmentationPipeline(
            [
                AcousticAugmentation(),
                SpecAugmentation(),
            ]
        )
        repr_str = repr(pipeline)
        assert "AcousticAugmentation" in repr_str
        assert "SpecAugmentation" in repr_str

    def test_pipeline_params(self):
        """get_params should include all sub-params."
        assert q.n_per_epoch == 4
        assert q.stride == 128

    def test_build_window_strategy_validation_errors(self):
        with pytest.raises(ValueError, match="window config is required"):
            build_window_strategy(None)
        with pytest.raises(TypeError, match="must be a dict"):
            build_window_strategy("sliding")
        with pytest.raises(ValueError, match="window.strategy must be a string"):
            build_window_strategy({})
        with pytest.raises(ValueError, match="Unknown windowing strategy"):
            build_window_strategy({"strategy": "unknown"})
        with pytest.raises(ValueError, match="window.stride is required"):
            build_window_strategy({"strategy": "sliding"})
        with pytest.raises(ValueError, match="window.n_per_epoch is required"):
            build_window_strategy({"strategy": "queue", "stride": 256})
        with pytest.raises(ValueError, match="window.stride is required"):
            build_window_strategy({"strategy": "queue", "n_per_epoch": 4})

    def test_sliding_window_train_vs_eval(self):
        df = pd.DataFrame({"total_frames": [500]})
        strategy = SlidingWindowStrategy(stride=256)
        get_frames = lambda row, idx: int(row["total_frames"])

        # Starts for 500 frames, seg=256, stride=256 -> [0, 244]
        w_e0 = strategy.build_window_index(df, 256, get_frames, epoch=0, is_train=True)
        w_e1 = strategy.build_window_index(df, 256, get_frames, epoch=1, is_train=True)
        w_e2 = strategy.build_window_index(df, 256, get_frames, epoch=2, is_train=True)
        assert w_e0 == [WindowIndex(0, 0, 256)]
        assert w_e1 == [WindowIndex(0, 244, 500)]
        assert w_e2 == w_e0  # wraps around

        w_eval = strategy.build_window_index(df, 256, get_frames, epoch=0, is_train=False)
        assert w_eval == [WindowIndex(0, 0, 256), WindowIndex(0, 244, 500)]

    def test_sliding_window_invalid_stride(self):
        with pytest.raises(ValueError, match="Stride must be positive"):
            SlidingWindowStrategy(stride=0)

    def test_center_window_ignores_epoch_and_train(self):
        df = pd.Data
        for epoch in range(4):
            wins = strategy.build_window_index(df, 256, get_frames, epoch=epoch, is_train=True)
            assert len(wins) == 3
            all_starts.extend(w.start_frame for w in wins)

        assert Counter(all_starts) == {0: 3, 256: 3, 512: 3, 744: 3}
        # First 4 windows form cycle 0 with no repeats
        assert sorted(all_starts[:4]) == [0, 256, 512, 744]

    def test_queue_window_caps_at_available_windows(self):
        # W=2 ([0, 244]), n_per_epoch=5 -> capped at 2 per epoch
        df = pd.DataFrame({"total_frames": [500]})
        strategy = QueueWindowStrategy(n_per_epoch=5, stride=256)
        get_frames = lambda row, idx: int(row["total_frames"])

        wins = strategy.build_window_index(df, 256, get_frames, epoch=0, is_train=True)
        assert len(wins) == 2
        assert sorted(w.start_frame for w in wins) == [0, 244]

    def test_queue_window_deterministic_resume(self):
        df = pd.DataFrame({"total_frames": [1000, 600]})
        strategy = QueueWindowStrategy(n_per_epoch=2, stride=256)
        get_frames = lambda row, idx: int(row["total_frames"])

        w_e2_first = strategy.build_window_index(df, 256, get_frames, epoch=2, is_train=True)
        w_e2_second = strategy.build_window_index(df, 256, get_frames, epoch=2, is_train=True)
        assert w_e2_first == w_e2_second


# ============================================================================
# SSL Dataset Tests
# ============================================================================


class TestSSLBirdSongDataset:
    """Test SSL dataset for dual-view generation."""

    @patch("src.data.datasets.base.load_local_spectrogram")
    def test_dual_views_are_different_when_augmented(
        self,
        mock_lo
        )
        x, _ = dataset[0]
        assert torch.allclose(x[:, :50], torch.zeros(128, 50))
        assert torch.allclose(x[:, 50:100], torch.ones(128, 50))
        assert torch.allclose(x[:, 100:], torch.full((128, 156), 0.5))

    def test_epoch_changes_windows(self, mock_metadata_df, base_ssl_config):
        """Window indices should change with epoch for sliding strategy."""
        dataset = SSLBirdSongDataset(
            df=mock_metadata_df,
            **base_ssl_config,
        )

        windows_epoch0 = list(dataset.windows)
        dataset.set_epoch(1)
        windows_epoch1 = list(dataset.windows)

        assert windows_epoch0 != windows_epoch1

    def test_window_strategies(self, mock_metadata_df, base_ssl_config):
        """All configured window strategies produce valid indices."""
        segment_size = base_ssl_config["segment_size"]
        base_kwargs = {k: v for k, v in base_ssl_config.items() if k != "window_config"}

        for config, expected_len in [
            ({"strategy": "random"}, len(mock_metadata_df)),
            ({"strategy": "center"}, len(mock_metadata_df)),
            ({"strategy": "sliding", "stride": 256}, len(mock_metadata_df)),
            ({"strategy": "queue", "n_per_epoch": 2, "stride": 256}, 6),
        ]:
            dataset = SSLBirdSongDataset(
                df=mock_metadata_df,
                window_config=config,
                **base_kwargs,
            )
            assert len(dataset) == expected_len

            for window in dataset.windows:
                rec_frames = mock_metadata_df.iloc[window.recording_idx]["total_frames"]
                assert window.end_frame <= rec_frames
                ass
    def eval_df(self):
        return pd.DataFrame(
            {
                "rc_id": ["XC1", "XC2", "XC3"],
                "canonical_species": ["Species_A", "Species_B", "Species_A"],
                "local_spectrogram_path": [
                    "/fake/spec1.npy",
                    "/fake/spec2.npy",
                    "/fake/spec3.npy",
                ],
                "total_frames": [128, 640, 1280],
            }
        )

    def test_validation_errors(self, eval_df):
        common = dict(
            df=eval_df,
            label_column="canonical_species",
            recording_id_column="rc_id",
            segment_size=64,
            min_db=-80.0,
            max_db=0.0,
        )
        with pytest.raises(ValueError, match="window_strategy"):
            SimCLREvalDataset(window_strategy="random", **common)
        with pytest.raises(ValueError, match="windows_per_recording"):
            SimCLREvalDataset(window_strategy="uniform", windows_per_recording=0, **common)
        with pytest.raises(ValueError, match="adaptive=True requires window_strategy='uniform'"):
            SimCLREvalDataset(window_strategy="center", adaptive=True, frames_per_second=64.0, **common)
        with pytest.raises(ValueError, match="adaptive budget invalid"):
            SimCLREvalDataset(
                window_strategy="uniform",
                adaptive=True,
                adaptive_min_windows=5,
                adaptive_max_windows=3,
                frames_per_second=64.0,
                **common,
            )
        with pytest.raises(ValueError, match="adaptive_max_spacing_seconds"):
            SimCLREvalDataset(
                window_strategy=
        counts = Counter(w.recording_idx for w in ds.windows)
        assert counts == {0: 2, 1: 5, 2: 5}

        # Fallback path when total_frames has NaN: uses n_sliding_windows * segment_size
        df_nan = eval_df.copy()
        df_nan["total_frames"] = [np.nan, 640, 1280]
        with patch(
            "src.data.datasets.base.load_local_spectrogram",
            return_value=np.zeros((128, 128), dtype=np.float32),
        ):
            ds_nan = SimCLREvalDataset(
                df=df_nan,
                label_column="canonical_species",
                recording_id_column="rc_id",
                window_strategy="uniform",
                adaptive=True,
                adaptive_min_windows=2,
                adaptive_max_windows=5,
                adaptive_max_spacing_seconds=2.0,
                frames_per_second=64.0,
                segment_size=64,
                min_db=-80.0,
                max_db=0.0,
                train=False,
            )
        assert Counter(w.recording_idx for w in ds_nan.windows) == {0: 2, 1: 5, 2: 5}

    @patch("src.data.datasets.base.load_local_spectrogram")
    def test_getitem_returns_unaugmented_tuple(self, mock_load, eval_df):
        mock_load.return_value = np.full((128, 128), -40.0, dtype=np.float32)
        ds = SimCLREvalDataset(
            df=eval_df,
            label_column="canonical_species",
            recording_id_column="rc_id",
            window_strategy="center",
            segment_size=64,
            min_db=-80.0,
            max_db=0.0,
            train=False,
        )
        x, y,
        assert x2.shape == (2, 128, 256)

    @patch("src.data.datasets.base.load_local_spectrogram")
    def test_eval_dataloader_shapes(self, mock_load, mock_metadata_df):
        """DataLoader with SimCLREvalDataset and simclr_eval_collate_fn works."""
        mock_load.return_value = np.random.uniform(-80, 0, (128, 500)).astype(np.float32)

        dataset = SimCLREvalDataset(
            df=mock_metadata_df,
            label_column="scientific_name",
            recording_id_column="rc_id",
            window_strategy="center",
            segment_size=256,
            min_db=-80.0,
            max_db=0.0,
            train=False,
        )
        loader = DataLoader(
            dataset,
            batch_size=2,
            shuffle=False,
            collate_fn=simclr_eval_collate_fn,
        )

        x, ys, rc_ids = next(iter(loader))
        assert x.shape == (2, 128, 256)
        assert ys == ["Species_A", "Species_B"]
        assert rc_ids == ["XC1", "XC2"]

    def test_epoch_synchronization(self, mock_metadata_df, base_ssl_config):
        """set_epoch should update epoch without changing train dataset length."""
        dataset = SSLBirdSongDataset(df=mock_metadata_df, **base_ssl_config)
        initial_len = len(dataset)

        dataset.set_epoch(5)
        assert len(dataset) == initial_len
        assert dataset.epoch == 5


# ============================================================================
# Supervised Dataset Tests

        _, y0 = dataset[0]  # Species_A
        _, y1 = dataset[1]  # Species_B
        assert y0.item() == 5
        assert y1.item() == 3
        assert dataset.num_classes == 2

    def test_get_label_distribution(self, mock_metadata_df, base_ssl_config):
        """get_label_distribution should count windows per class index."""
        dataset = SupervisedBirdSongDataset(
            df=mock_metadata_df,
            label_column="scientific_name",
            **base_ssl_config,
        )
        assert dataset.get_label_distribution() == {0: 2, 1: 1}

    @patch("src.data.datasets.base.load_local_spectrogram")
    def test_spec_augment_on_supervised(
        self,
        mock_load,
        mock_metadata_df,
        base_ssl_config,
    ):
        """SpecAugment should apply in train=True and be skipped in train=False."""
        mock_load.return_value = np.zeros((128, 500), dtype=np.float32)  # normalizes to 1.0

        train_dataset = SupervisedBirdSongDataset(
            df=mock_metadata_df,
            label_column="scientific_name",
            train=True,
            spec_aug_config={"enabled": True, "prob": 1.0, "time_mask_param": 50},
            **base_ssl_config,
        )

        test_dataset = SupervisedBirdSongDataset(
            df=mock_metadata_df,
            label_column="scientific_name",
            train=False,
            spec_aug_config={"enabled": True, "prob": 1.0, "time_mask_param": 50},
            **base_ssl_config,
        )
        """Should raise KeyError if label_column is absent from DataFrame."""
        with pytest.raises(KeyError, match="Label column 'nonexistent'"):
            SupervisedBirdSongDataset(
                df=mock_metadata_df,
                label_column="nonexistent",
                **base_ssl_config,
            )


# ============================================================================
# Edge Cases
# ============================================================================


class TestEdgeCases:
    """Edge cases for path resolution and RNG determinism."""

    def test_missing_path_columns_raises_key_error(self, base_ssl_config):
        """Missing spectrogram_filename raises KeyError (no legacy path fallback)."""
        df_bad = pd.DataFrame({"scientific_name": ["Species_A"], "total_frames": [500]})
        dataset = SSLBirdSongDataset(df=df_bad, **base_ssl_config)
        with pytest.raises(KeyError, match="Cannot locate spectrogram file"):
            _ = dataset[0]

    def test_random_window_strategy_deterministic_with_epoch(
        self,
        mock_metadata_df,
        base_ssl_config,
    ):
        """Random strategy should produce identical windows for the same epoch."""
        cfg = {**base_ssl_config, "window_config": {"strategy": "random"}}
        dataset = SSLBirdSongDataset(df=mock_metadata_df, **cfg)
        windows_epoch0 = list(dataset.windows)

        dataset.set_epoch(1)
        windows_epoch1 = list(dataset.windows)
        assert windows_epoch0 != windows_epoch1

        dataset.set_epoch(0)
        assert list(dataset.windows) == windows_epoch0
