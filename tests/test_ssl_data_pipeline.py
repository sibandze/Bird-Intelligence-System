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
            "scientific_name_id": [0, 1, 0],
            "local_spectrogram_path": [
                "/fake/path/spec1.npy",
                "/fake/path/spec2.npy",
                "/fake/path/spec3.npy",
            ],
            "total_frames": [500, 300, 450],
        }
    )


@pytest.fixture
def base_ssl_config():
    """Base configuration for spectrogram datasets."""
    return {
        "segment_size": 256,
        "min_db": -80.0,
        "max_db": 0.0,
        "window_config": {"strategy": "sliding", "stride": 256},
    }


# ============================================================================
# Augmentation Pipeline Tests
# ============================================================================


class TestBaseAugmentation:
    """Test augmentation base class."""

    def test_base_augmentation_interface(self):
        """Verify BaseAugmentation requires __call__ and get_params."""
        with pytest.raises(TypeError):
            BaseAugmentation()

        class ConcreteAug(BaseAugmentation):
            def __call__(self, x):
                return x

            def get_params(self):
                return {}

        aug = ConcreteAug()
        assert aug(torch.ones(1, 128, 256)).shape == (1, 128, 256)


class TestAcousticAugmentation:
    """Test acoustic augmentation (noise injection)."""

    def test_noise_injection_shape(self):
        """Noise should preserve tensor shape."""
        aug = AcousticAugmentation(noise_level=0.05)
        x = torch.rand(1, 128, 256)
        x_aug = aug(x)
        assert x_aug.shape == x.shape

    def test_noise_changes_values(self):
        """Noise should modify values."""
        aug = AcousticAugmentation(noise_level=0.5, noise_prob=1.0)
        x = torch.ones(1, 128, 256)
        x_aug = aug(x)
        assert not torch.allclose(x, x_aug)

    def test_disabled_noise(self):
        """Disabled augmentation should return input unchanged."""
        aug = AcousticAugmentation(enabled=False)
        x = torch.rand(1, 128, 256)
        assert torch.equal(aug(x), x)

    def test_noise_probability(self):
        """noise_prob=0 should never apply noise."""
        aug = AcousticAugmentation(noise_level=0.5, noise_prob=0.0)
        x = torch.ones(1, 128, 256)
        for _ in range(100):
            assert torch.equal(aug(x), x)

    def test_clamp_to_range(self):
        """Noise injection should clamp values to [0, 1]."""
        aug = AcousticAugmentation(noise_level=1.0, noise_prob=1.0)
        x = torch.zeros(1, 128, 256)
        x_aug = aug(x)
        assert x_aug.min() >= 0.0
        assert x_aug.max() <= 1.0

    def test_get_params(self):
        """get_params should return full configuration."""
        aug = AcousticAugmentation(noise_level=0.05, noise_prob=0.7, enabled=True)
        params = aug.get_params()
        assert params["enabled"] is True
        assert params["noise_level"] == 0.05
        assert params["noise_prob"] == 0.7
        assert "acoustic" in params["type"].lower()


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
        assert (x_aug_2d.mean(dim=1) == 0.0).any()

    def test_time_masking(self):
        """Should zero out time steps."""
        aug = SpecAugmentation(
            num_freq_masks=0,
            freq_mask_param=0,
            num_time_masks=1,
            time_mask_param=50,
            prob=1.0,
        )
        x = torch.ones(1, 128, 256)
        x_aug = aug(x)
        time_means = x_aug[0].mean(dim=0)
        assert (time_means < 1.0).any(), "No time masking applied"
        assert (time_means == 0.0).any(), "No time steps fully zeroed"

    def test_disabled_augmentation(self):
        """Disabled SpecAugment should be identity."""
        aug = SpecAugmentation(enabled=False, prob=1.0)
        x = torch.rand(1, 128, 256)
        assert torch.equal(aug(x), x)

    def test_probability_zero(self):
        """prob=0 should never apply masking."""
        aug = SpecAugmentation(prob=0.0, freq_mask_param=50)
        x = torch.ones(1, 128, 256)
        for _ in range(50):
            assert torch.equal(aug(x), x)

    def test_batch_independence(self):
        """Each sample in batch should get different masks."""
        aug = SpecAugmentation(prob=1.0, freq_mask_param=20)
        x = torch.ones(4, 128, 256)
        x_aug = aug(x)
        for i in range(4):
            for j in range(i + 1, 4):
                if not torch.equal(x_aug[i], x_aug[j]):
                    return
        pytest.fail("All samples received identical masks")

    def test_get_params(self):
        """get_params should return full configuration."""
        aug = SpecAugmentation(
            num_freq_masks=3,
            freq_mask_param=8,
            num_time_masks=2,
            time_mask_param=12,
            prob=0.75,
        )
        params = aug.get_params()
        assert params["type"] == "specaugment"
        assert params["enabled"] is True
        assert params["prob"] == 0.75
        assert params["num_freq_masks"] == 3
        assert params["freq_mask_param"] == 8

    def test_does_not_mutate_input(self):
        """SpecAugmentation must not modify the caller's tensor in-place."""
        aug = SpecAugmentation(prob=1.0, freq_mask_param=50)
        x = torch.ones(1, 128, 256)
        x_orig = x.clone()
        _ = aug(x)
        assert torch.equal(x, x_orig), "Input tensor was mutated in-place"


class TestAugmentationPipeline:
    """Test augmentation pipeline composition."""

    def test_pipeline_order(self):
        """Pipeline should apply augmentations in order."""
        calls = []

        class TrackedAug(BaseAugmentation):
            def __init__(self, name):
                self.name = name

            def __call__(self, x):
                calls.append(self.name)
                return x

            def get_params(self):
                return {"name": self.name}

        pipeline = AugmentationPipeline(
            [
                TrackedAug("first"),
                TrackedAug("second"),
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

    def test_empty_pipeline(self):
        """Empty pipeline should be a no-op."""
        pipeline = AugmentationPipeline([])
        x = torch.rand(1, 128, 256)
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
        """get_params should include all sub-params."""
        pipeline = AugmentationPipeline(
            [
                AcousticAugmentation(noise_level=0.03),
                SpecAugmentation(num_freq_masks=2),
            ]
        )
        params = pipeline.get_params()
        assert params["num_augmentations"] == 2
        assert len(params["augmentations"]) == 2


# ============================================================================
# Windowing Tests
# ============================================================================


class TestWindowing:
    """Test temporal windowing strategies and factory."""

    def test_window_index_duration_frames(self):
        w = WindowIndex(recording_idx=0, start_frame=10, end_frame=266)
        assert w.duration_frames == 256

    def test_build_valid_starts_short_and_exact(self):
        assert build_valid_starts(100, segment_size=256, stride=128) == [0]
        assert build_valid_starts(256, segment_size=256, stride=128) == [0]
        assert build_valid_starts(512, segment_size=256, stride=256) == [0, 256]

    def test_build_valid_starts_includes_tail_window(self):
        # 500 - 256 = 244 is not divisible by 128, so tail 244 must be appended
        assert build_valid_starts(500, segment_size=256, stride=128) == [0, 128, 244]

    def test_build_window_strategy_all_types(self):
        assert isinstance(
            build_window_strategy({"strategy": "sliding", "stride": 128}),
            SlidingWindowStrategy,
        )
        assert isinstance(
            build_window_strategy({"strategy": "RANDOM"}),
            RandomWindowStrategy,
        )
        assert isinstance(
            build_window_strategy({"strategy": "center"}),
            CenterWindowStrategy,
        )
        q = build_window_strategy({"strategy": "queue", "n_per_epoch": 4, "stride": 128})
        assert isinstance(q, QueueWindowStrategy)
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
        df = pd.DataFrame({"total_frames": [500, 100]})
        strategy = CenterWindowStrategy()
        get_frames = lambda row, idx: int(row["total_frames"])

        w0 = strategy.build_window_index(df, 256, get_frames, epoch=0, is_train=True)
        w5 = strategy.build_window_index(df, 256, get_frames, epoch=5, is_train=False)
        assert w0 == w5
        assert w0 == [
            WindowIndex(0, (500 - 256) // 2, (500 - 256) // 2 + 256),
            WindowIndex(1, 0, 100),
        ]

    def test_random_window_eval_uses_center(self):
        df = pd.DataFrame({"total_frames": [500]})
        strategy = RandomWindowStrategy()
        get_frames = lambda row, idx: int(row["total_frames"])

        w_eval = strategy.build_window_index(df, 256, get_frames, epoch=3, is_train=False)
        assert w_eval == [WindowIndex(0, (500 - 256) // 2, (500 - 256) // 2 + 256)]

    def test_queue_window_validation_errors(self):
        with pytest.raises(ValueError, match="n_per_epoch"):
            QueueWindowStrategy(n_per_epoch=0, stride=256)
        with pytest.raises(ValueError, match="n_per_epoch"):
            QueueWindowStrategy(n_per_epoch=True, stride=256)
        with pytest.raises(ValueError, match="[Ss]tride"):
            QueueWindowStrategy(n_per_epoch=4, stride=-1)
        with pytest.raises(ValueError, match="[Ss]tride"):
            QueueWindowStrategy(n_per_epoch=4, stride=0)

    def test_queue_window_eval_returns_all(self):
        df = pd.DataFrame({"total_frames": [500]})
        strategy = QueueWindowStrategy(n_per_epoch=1, stride=256)
        get_frames = lambda row, idx: int(row["total_frames"])

        w_eval = strategy.build_window_index(df, 256, get_frames, epoch=0, is_train=False)
        assert w_eval == [WindowIndex(0, 0, 256), WindowIndex(0, 244, 500)]

    def test_queue_window_full_coverage_and_cycle_straddle(self):
        # 1000 frames, seg=256, stride=256 -> valid starts [0, 256, 512, 744] (W=4)
        df = pd.DataFrame({"total_frames": [1000]})
        strategy = QueueWindowStrategy(n_per_epoch=3, stride=256)
        get_frames = lambda row, idx: int(row["total_frames"])

        # Over 4 epochs (4 * 3 = 12 windows = 3 full cycles), every start appears 3 times
        all_starts = []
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
        mock_load,
        mock_metadata_df,
        base_ssl_config,
    ):
        """Two views of same window should differ due to augmentation."""
        mock_load.return_value = np.random.uniform(-80, 0, (128, 500)).astype(np.float32)

        dataset = SSLBirdSongDataset(
            df=mock_metadata_df,
            acoustic_aug_config={"enabled": True, "noise_level": 0.1},
            spec_aug_config={"enabled": True, "prob": 1.0},
            apply_augmentation=True,
            **base_ssl_config,
        )

        x1, x2 = dataset[0]
        assert not torch.equal(x1, x2), "Dual views should differ"
        assert x1.shape == x2.shape

    @patch("src.data.datasets.base.load_local_spectrogram")
    def test_dual_views_identical_when_not_augmented(
        self,
        mock_load,
        mock_metadata_df,
        base_ssl_config,
    ):
        """Without apply_augmentation, two views of the same window are identical."""
        mock_load.return_value = np.random.uniform(-80, 0, (128, 500)).astype(np.float32)

        dataset = SSLBirdSongDataset(
            df=mock_metadata_df,
            apply_augmentation=False,
            **base_ssl_config,
        )

        x1, x2 = dataset[0]
        assert torch.equal(x1, x2)

    @patch("src.data.datasets.base.load_local_spectrogram")
    def test_view_shapes(self, mock_load, mock_metadata_df, base_ssl_config):
        """Both views should have shape (128, segment_size)."""
        mock_load.return_value = np.random.uniform(-80, 0, (128, 500)).astype(np.float32)

        dataset = SSLBirdSongDataset(df=mock_metadata_df, **base_ssl_config)
        x1, x2 = dataset[0]
        assert x1.shape == (128, 256)
        assert x2.shape == (128, 256)

    @patch("src.data.datasets.base.load_local_spectrogram")
    def test_normalization_clips_and_scales(
        self,
        mock_load,
        mock_metadata_df,
        base_ssl_config,
    ):
        """Values below min_db clip to 0, above max_db clip to 1, midpoint to 0.5."""
        mel = np.full((128, 500), -40.0, dtype=np.float32)
        mel[:, :50] = -120.0
        mel[:, 50:100] = 10.0
        mock_load.return_value = mel

        dataset = SSLBirdSongDataset(
            df=mock_metadata_df,
            apply_augmentation=False,
            **base_ssl_config,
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
                assert window.end_frame - window.start_frame == min(segment_size, rec_frames)

    def test_eval_mode_exposes_all_windows(self, mock_metadata_df, base_ssl_config):
        """In train=False mode, sliding/queue expose all valid windows per recording."""
        dataset = SSLBirdSongDataset(
            df=mock_metadata_df,
            train=False,
            **base_ssl_config,
        )
        # total_frames=[500, 300, 450], seg=256, stride=256 -> 2 windows per recording
        assert len(dataset) == 6

    @patch("src.data.datasets.base.load_local_spectrogram")
    def test_short_spectrogram_padding(self, mock_load, base_ssl_config):
        """Spectrograms shorter than segment_size should be zero-padded on the right."""
        short_df = pd.DataFrame(
            {
                "rc_id": ["XC_SHORT"],
                "scientific_name": ["Species_A"],
                "local_spectrogram_path": ["/fake/path/short.npy"],
                "total_frames": [100],
            }
        )
        short_mel = np.full((128, 100), 0.0, dtype=np.float32)  # normalizes to 1.0
        mock_load.return_value = short_mel

        dataset = SSLBirdSongDataset(
            df=short_df,
            apply_augmentation=False,
            **base_ssl_config,
        )
        x1, x2 = dataset[0]
        assert x1.shape == (128, 256)
        assert torch.allclose(x1[:, :100], torch.ones(128, 100))
        assert torch.allclose(x1[:, 100:], torch.zeros(128, 156))

    @patch("src.data.datasets.base.load_local_spectrogram")
    def test_nonzero_start_frame_slicing(
        self,
        mock_load,
        mock_metadata_df,
        base_ssl_config,
    ):
        """Non-zero start_frame must slice mel[:, start:end], not from column 0."""
        # Graded spectrogram: column t has value -80 + t*(80/(T-1)), so values
        # unambiguously identify their source column after normalization.
        T = 500
        graded = np.linspace(-80.0, 0.0, T, dtype=np.float32)
        mel = np.broadcast_to(graded[None, :], (128, T)).copy()
        mock_load.return_value = mel

        dataset = SSLBirdSongDataset(
            df=mock_metadata_df,
            train=True,
            window_config={"strategy": "sliding", "stride": 256},
            segment_size=256,
            min_db=-80.0,
            max_db=0.0,
        )
        dataset.set_epoch(1)
        # Rec 0 (500 frames): epoch=1 window starts at 244 (per sliding test)
        rec0_win = [w for w in dataset.windows if w.recording_idx == 0][0]
        assert rec0_win.start_frame == 244

        idx = next(i for i, w in enumerate(dataset.windows) if w.recording_idx == 0)
        x1, x2 = dataset[idx]
        assert x1.shape == (128, 256)

        expected = np.clip((graded[244:500] + 80.0) / 80.0, 0.0, 1.0)
        expected_t = torch.from_numpy(expected).unsqueeze(0).repeat(128, 1)
        assert torch.allclose(x1, expected_t, atol=1e-5), (
            "Window did not slice from start_frame=244"
        )


class TestSSLFrameworkAdapters:
    """Test framework-specific dataset adapters."""

    @pytest.mark.parametrize("dataset_cls", [SimCLRDataset, BYOLDataset, MoCoDataset])
    @patch("src.data.datasets.base.load_local_spectrogram")
    def test_adapter_datasets(
        self,
        mock_load,
        dataset_cls,
        mock_metadata_df,
        base_ssl_config,
    ):
        """Adapter datasets should produce dual views of expected shape."""
        mock_load.return_value = np.random.uniform(-80, 0, (128, 500)).astype(np.float32)

        dataset = dataset_cls(df=mock_metadata_df, **base_ssl_config)
        x1, x2 = dataset[0]
        assert x1.shape == (128, 256)
        assert x2.shape == (128, 256)


class TestSimCLREvalDataset:
    """Test single-view, unaugmented k-NN evaluation dataset."""

    @pytest.fixture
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
                window_strategy="uniform",
                adaptive=True,
                adaptive_max_spacing_seconds=0,
                frames_per_second=64.0,
                **common,
            )
        with pytest.raises(ValueError, match="frames_per_second"):
            SimCLREvalDataset(window_strategy="uniform", adaptive=True, **common)
        with pytest.raises(ValueError, match="requires segment_size"):
            SimCLREvalDataset(
                df=eval_df,
                label_column="canonical_species",
                recording_id_column="rc_id",
                min_db=-80.0,
                max_db=0.0,
            )

    def test_center_strategy(self, eval_df):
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
        assert len(ds) == 3
        # Recording 1 has 10 sliding windows (starts 0..576 step 64); index 10//2 = 5 -> start 320
        assert ds.windows[1].start_frame == 320

    def test_sliding_strategy(self, eval_df):
        """window_strategy='sliding' exposes all valid windows per recording."""
        ds = SimCLREvalDataset(
            df=eval_df,
            label_column="canonical_species",
            recording_id_column="rc_id",
            window_strategy="sliding",
            segment_size=64,
            min_db=-80.0,
            max_db=0.0,
            train=False,
        )
        # Rec 0: 128 frames -> [0, 64] = 2; Rec 1: 640 -> 10; Rec 2: 1280 -> 20
        counts = Counter(w.recording_idx for w in ds.windows)
        assert counts == {0: 2, 1: 10, 2: 20}

    def test_uniform_strategy_fixed_budget(self, eval_df):
        ds = SimCLREvalDataset(
            df=eval_df,
            label_column="canonical_species",
            recording_id_column="rc_id",
            window_strategy="uniform",
            windows_per_recording=4,
            segment_size=64,
            min_db=-80.0,
            max_db=0.0,
            train=False,
        )
        # Rec 0 has 2 (<4) -> 2; Rec 1 has 10 -> 4; Rec 2 has 20 -> 4
        counts = Counter(w.recording_idx for w in ds.windows)
        assert counts == {0: 2, 1: 4, 2: 4}

    def test_uniform_strategy_positions_evenly_spaced(self, eval_df):
        """Uniform strategy picks evenly-spaced window starts spanning the recording."""
        ds = SimCLREvalDataset(
            df=eval_df,
            label_column="canonical_species",
            recording_id_column="rc_id",
            window_strategy="uniform",
            windows_per_recording=4,
            segment_size=64,
            min_db=-80.0,
            max_db=0.0,
            train=False,
        )
        # Rec 1 has 10 valid window starts (indices 0..9, frames 0..576 step 64).
        # Budget=4 -> np.linspace(0, 9, 4).round().astype(int) = [0, 3, 6, 9]
        # -> start_frames [0, 192, 384, 576].
        starts = sorted(w.start_frame for w in ds.windows if w.recording_idx == 1)
        assert starts == [0, 192, 384, 576]

    def test_uniform_strategy_adaptive_budget_and_fallback(self, eval_df):
        # frames_per_second=64 -> durations are 2s, 10s, 20s
        # spacing=2.0 -> ceil(duration/2.0) = [1, 5, 10] clipped to [2, 5] -> [2, 5, 5]
        ds = SimCLREvalDataset(
            df=eval_df,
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
        x, y, rc_id = ds[0]
        assert x.shape == (128, 64)
        assert torch.allclose(x, torch.full((128, 64), 0.5))
        assert y == "Species_A"
        assert rc_id == "XC1"


class TestCollateFunctions:
    """Test collate functions for SSL frameworks."""

    def test_simclr_collate(self):
        """simclr_collate_fn should stack dual views."""
        batch = [(torch.randn(128, 256), torch.randn(128, 256)) for _ in range(4)]
        x1, x2 = simclr_collate_fn(batch)
        assert x1.shape == (4, 128, 256)
        assert x2.shape == (4, 128, 256)

    def test_byol_collate(self):
        """byol_collate_fn should return x1, x2 as separate tensors."""
        batch = [(torch.randn(128, 256), torch.randn(128, 256)) for _ in range(4)]
        x1, x2 = byol_collate_fn(batch)
        assert x1.shape == (4, 128, 256)
        assert x2.shape == (4, 128, 256)

    def test_moco_collate(self):
        """moco_collate_fn should return query and key tensors."""
        batch = [(torch.randn(128, 256), torch.randn(128, 256)) for _ in range(4)]
        im_q, im_k = moco_collate_fn(batch)
        assert im_q.shape == (4, 128, 256)
        assert im_k.shape == (4, 128, 256)

    def test_simclr_eval_collate(self):
        """simclr_eval_collate_fn should stack spectrograms and keep label/id lists."""
        batch = [
            (torch.randn(128, 256), "Species_A", "XC1"),
            (torch.randn(128, 256), "Species_B", "XC2"),
        ]
        x, ys, rc_ids = simclr_eval_collate_fn(batch)
        assert x.shape == (2, 128, 256)
        assert ys == ["Species_A", "Species_B"]
        assert rc_ids == ["XC1", "XC2"]


# ============================================================================
# DataLoader Integration Tests
# ============================================================================


class TestDataLoaderIntegration:
    """Test dataset integration with DataLoader."""

    @patch("src.data.datasets.base.load_local_spectrogram")
    def test_dataloader_shapes(self, mock_load, mock_metadata_df, base_ssl_config):
        """DataLoader should produce correct batch shapes."""
        mock_load.return_value = np.random.uniform(-80, 0, (128, 500)).astype(np.float32)

        dataset = SimCLRDataset(df=mock_metadata_df, **base_ssl_config)
        loader = DataLoader(
            dataset,
            batch_size=2,
            shuffle=False,
            collate_fn=simclr_collate_fn,
        )

        x1, x2 = next(iter(loader))
        assert x1.shape == (2, 128, 256)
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
# ============================================================================


class TestSupervisedDataset:
    """Test supervised dataset behavior."""

    @patch("src.data.datasets.base.load_local_spectrogram")
    def test_single_sample_shapes(self, mock_load, mock_metadata_df, base_ssl_config):
        """Single supervised sample should be (x, y) with scalar y."""
        mock_load.return_value = np.random.uniform(-80, 0, (128, 500)).astype(np.float32)

        dataset = SupervisedBirdSongDataset(
            df=mock_metadata_df,
            label_column="scientific_name",
            **base_ssl_config,
        )
        x, y = dataset[0]
        assert x.shape == (128, 256)
        assert y.dtype == torch.long
        assert y.dim() == 0

    @patch("src.data.datasets.base.load_local_spectrogram")
    def test_return_recording_id(self, mock_load, mock_metadata_df, base_ssl_config):
        """return_recording_id=True should return (x, y, rc_id)."""
        mock_load.return_value = np.random.uniform(-80, 0, (128, 500)).astype(np.float32)

        dataset = SupervisedBirdSongDataset(
            df=mock_metadata_df,
            label_column="scientific_name",
            return_recording_id=True,
            **base_ssl_config,
        )

        x, y, rc_id = dataset[0]
        assert x.shape == (128, 256)
        assert y.item() == 0
        assert rc_id == "XC1"

    def test_label_contiguous_mapping(self, mock_metadata_df, base_ssl_config):
        """label_to_idx should map species names to contiguous 0..N-1 indices."""
        dataset = SupervisedBirdSongDataset(
            df=mock_metadata_df,
            label_column="scientific_name",
            **base_ssl_config,
        )

        assert dataset.num_classes == 2
        assert dataset.label_to_idx == {"Species_A": 0, "Species_B": 1}
        assert dataset.idx_to_label == {0: "Species_A", 1: "Species_B"}

    @patch("src.data.datasets.base.load_local_spectrogram")
    def test_external_label_mapping(
        self,
        mock_load,
        mock_metadata_df,
        base_ssl_config,
    ):
        """Should accept external label_to_idx."""
        mock_load.return_value = np.random.uniform(-80, 0, (128, 500)).astype(np.float32)

        external_mapping = {"Species_A": 5, "Species_B": 3}
        dataset = SupervisedBirdSongDataset(
            df=mock_metadata_df,
            label_column="scientific_name",
            label_to_idx=external_mapping,
            **base_ssl_config,
        )

        _, y0 = dataset[0]  # Species_A
        _, y1 = dataset[1]  # Species_B
        assert y0.item() == 5
        assert y1.item() == 3
        assert dataset.num_classes == 2

    def test_unmapped_label_raises_value_error(
        self,
        mock_metadata_df,
        base_ssl_config,
    ):
        """Supplied label_to_idx omitting a label present in df raises ValueError."""
        incomplete = {"Species_A": 0}  # Species_B is present in df but unmapped
        with pytest.raises(ValueError, match="Species_B"):
            SupervisedBirdSongDataset(
                df=mock_metadata_df,
                label_column="scientific_name",
                label_to_idx=incomplete,
                **base_ssl_config,
            )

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

        x_train, _ = train_dataset[0]
        x_test, _ = test_dataset[0]

        assert torch.equal(x_test, torch.ones(128, 256))
        assert not torch.equal(x_train, torch.ones(128, 256))

    def test_missing_label_column_error(self, mock_metadata_df, base_ssl_config):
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

    @patch("src.data.datasets.base.load_local_spectrogram")
    def test_precomputed_total_frames_fast_path(
        self,
        mock_load,
        mock_metadata_df,
        base_ssl_config,
    ):
        """When total_frames is present, spectrogram is NOT loaded to compute it."""
        dataset = SSLBirdSongDataset(df=mock_metadata_df, **base_ssl_config)
        mock_load.assert_not_called()

        frames = dataset._get_total_frames(mock_metadata_df.iloc[0], 0)
        assert frames == 500
        mock_load.assert_not_called()

    @patch("src.data.datasets.base.load_local_spectrogram")
    def test_noncontiguous_index_alignment(
        self,
        mock_load,
        mock_metadata_df,
        base_ssl_config,
    ):
        """Non-contiguous DataFrame index must not break WindowIndex.recording_idx."""
        mock_load.return_value = np.random.uniform(
            -80, 0, (128, 500)
        ).astype(np.float32)

        df = mock_metadata_df.copy()
        df.index = [100, 200, 300]  # explicitly non-contiguous

        dataset = SSLBirdSongDataset(df=df, **base_ssl_config)
        rec_indices = sorted(set(w.recording_idx for w in dataset.windows))
        assert rec_indices == [0, 1, 2], (
            f"Expected recording_idx 0..2 after reset_index, got {rec_indices}"
        )
        # Verify fetching still works with reset indices
        x1, x2 = dataset[0]
        assert x1.shape == (128, 256)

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
