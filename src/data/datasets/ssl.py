# src/data/datasets/ssl.py

import numpy as np
import pandas as pd
import torch
from .base import BaseSpectrogramDataset
from ..augmentations import AcousticAugmentation, SpecAugmentation, AugmentationPipeline


class SSLBirdSongDataset(BaseSpectrogramDataset):
    """
    Base SSL dataset producing dual augmented views (x1, x2)
    from the SAME WindowIndex entry.

    Additional parameters (beyond those of BaseSpectrogramDataset):
        acoustic_aug_config: dict or None – configuration for acoustic augmentation.
        spec_aug_config: dict or None – configuration for spectrogram augmentation
        apply_augmentation: bool – whether to apply the augmentation pipeline.
    All other arguments are passed directly to BaseSpectrogramDataset via **kwargs.
    """

    def __init__(
        self,
        acoustic_aug_config: dict = None,
        spec_aug_config: dict = None,
        apply_augmentation: bool = False,
        **kwargs,
    ):
        super().__init__(**kwargs)

        self.apply_augmentation = apply_augmentation

        acoustic_cfg = acoustic_aug_config or {"enabled": True, "noise_level": 0.05}
        self.aug_pipeline.add(
            AcousticAugmentation(
                enabled=acoustic_cfg.get("enabled", True),
                noise_level=acoustic_cfg.get("noise_level", 0.05),
                noise_prob=acoustic_cfg.get("noise_prob", 1.0),
            )
        )

        spec_cfg = spec_aug_config or {"enabled": True}
        self.aug_pipeline.add(
            SpecAugmentation(
                enabled=spec_cfg.get("enabled", False),
                prob=spec_cfg.get("prob", 0.5),
                num_freq_masks=spec_cfg.get("num_freq_masks", 2),
                freq_mask_param=spec_cfg.get("freq_mask_param", 6),
                num_time_masks=spec_cfg.get("num_time_masks", 2),
                time_mask_param=spec_cfg.get("time_mask_param", 10),
            )
        )

    def _generate_view(self, window, mel: np.ndarray = None) -> torch.Tensor:
        view = self._extract_window_tensor(window, mel=mel)
        if self.apply_augmentation:
            view = self.aug_pipeline(view)
        return view

    def __getitem__(self, idx: int):
        window = self.windows[idx]
        row = self.df.iloc[window.recording_idx]
        mel = self._load_spectrogram(row)
        x1 = self._generate_view(window, mel=mel)
        x2 = self._generate_view(window, mel=mel)
        return x1, x2


# ---------------------------------------------------------------------
# Framework Adapters & Collate Functions
# ---------------------------------------------------------------------


class SimCLRDataset(SSLBirdSongDataset):
    """SimCLR Specific Dataset Adapter."""

    pass


class BYOLDataset(SSLBirdSongDataset):
    """BYOL Specific Dataset Adapter."""

    pass


class MoCoDataset(SSLBirdSongDataset):
    """MoCo Specific Dataset Adapter."""

    pass


def _ssl_dual_view_collate(batch):
    """
    Base collate for all dual-view SSL methods.

    Input:  batch = [(x1, x2), (x1, x2), ...] where x is [1, F, T]
    Output: (x1_batch, x2_batch) where each is [B, 1, F, T]
    """
    view1_list, view2_list = zip(*batch)
    x1 = torch.stack(view1_list, dim=0)  # [B, 1, F, T]
    x2 = torch.stack(view2_list, dim=0)
    return x1, x2


simclr_collate_fn = _ssl_dual_view_collate
byol_collate_fn = _ssl_dual_view_collate
moco_collate_fn = _ssl_dual_view_collate


# ---------------------------------------------------------------------
# k-NN Evaluation Dataset (single-view, unaugmented, labeled)
# ---------------------------------------------------------------------

_VALID_WINDOW_STRATEGIES = frozenset({"sliding", "uniform", "center"})


class SimCLREvalDataset(BaseSpectrogramDataset):
    """Single-view, unaugmented dataset for recording-level k-NN eval.

    Yields ``(x, y, rc_id)`` per window. The caller passes a ``df``
    already filtered to rows with non-null labels (and, for the val
    split, to species present in the reference split).

    Window selection
    ----------------
    The underlying base dataset always builds sliding windows; this class
    then subsamples them according to ``window_strategy``:

      * ``"sliding"`` — keep every sliding window (full coverage, slow).
      * ``"uniform"`` — per recording, keep ``windows_per_recording``
        windows evenly spaced across the recording's temporal extent.
      * ``"center"``  — per recording, keep the single middle window.

    With ``adaptive=True`` and ``window_strategy="uniform"``, the budget
    per recording is
        clip(ceil(duration_seconds / adaptive_max_spacing_seconds),
             adaptive_min_windows, adaptive_max_windows)
    so longer recordings get more windows, capped.

    ``frames_per_second`` (sr / hop_length) is required only for adaptive
    mode; the base df's ``total_frames`` column is preferred when present,
    otherwise the budget is approximated from sliding-window count.

    Metadata extraction
    -------------------
    ``WindowIndex`` exposes ``recording_idx`` — a positional index into
    ``self.df`` (see ``src/data/datasets/base.py::_extract_window_tensor``).
    That is the fast path here.
    """

    def __init__(
        self,
        label_column: str,
        recording_id_column: str,
        window_strategy: str = "uniform",
        windows_per_recording: int = 5,
        adaptive: bool = False,
        adaptive_min_windows: int = 3,
        adaptive_max_windows: int = 20,
        adaptive_max_spacing_seconds: float = 10.0,
        frames_per_second: float = None,
        **kwargs,
    ):
        # ── Validate before touching super().__init__() ────────────────
        if window_strategy not in _VALID_WINDOW_STRATEGIES:
            raise ValueError(
                f"window_strategy must be one of {sorted(_VALID_WINDOW_STRATEGIES)}, "
                f"got {window_strategy!r}"
            )
        if window_strategy == "uniform" and windows_per_recording < 1:
            raise ValueError(
                f"windows_per_recording must be >= 1, " f"got {windows_per_recording}"
            )
        if adaptive:
            if window_strategy != "uniform":
                raise ValueError("adaptive=True requires window_strategy='uniform'")
            if adaptive_min_windows < 1 or adaptive_max_windows < adaptive_min_windows:
                raise ValueError(
                    f"adaptive budget invalid: min={adaptive_min_windows}, "
                    f"max={adaptive_max_windows}"
                )
            if adaptive_max_spacing_seconds <= 0:
                raise ValueError(
                    f"adaptive_max_spacing_seconds must be > 0, "
                    f"got {adaptive_max_spacing_seconds}"
                )
            if frames_per_second is None or frames_per_second <= 0:
                raise ValueError(
                    "adaptive=True requires frames_per_second > 0 " "(sr / hop_length)"
                )

        # ── Store attributes BEFORE super().__init__(), because the base
        # __init__ calls self._rebuild_window_index() which reads them. ─
        self.label_column = label_column
        self.recording_id_column = recording_id_column
        self.window_strategy_name = window_strategy
        self.windows_per_recording = int(windows_per_recording)
        self.adaptive = bool(adaptive)
        self.adaptive_min_windows = int(adaptive_min_windows)
        self.adaptive_max_windows = int(adaptive_max_windows)
        self.adaptive_max_spacing_seconds = float(adaptive_max_spacing_seconds)
        self.frames_per_second = frames_per_second

        # Force the base to build sliding windows for us to subsample.
        if "segment_size" not in kwargs:
            raise ValueError("SimCLREvalDataset requires segment_size kwarg")
        seg = kwargs["segment_size"]
        kwargs["window_config"] = {"strategy": "sliding", "stride": seg}

        super().__init__(**kwargs)

    # ------------------------------------------------------------------ #
    # Window subsampling
    # ------------------------------------------------------------------ #
    def _rebuild_window_index(self):
        super()._rebuild_window_index()  # sliding windows for all recs

        if self.window_strategy_name == "sliding":
            return

        # Group sliding windows per recording
        by_rec: dict = {}
        for w in self.windows:
            by_rec.setdefault(w.recording_idx, []).append(w)

        new_windows = []
        for rec_idx, rec_windows in by_rec.items():
            n = len(rec_windows)
            if self.window_strategy_name == "center":
                new_windows.append(rec_windows[n // 2])
            elif self.window_strategy_name == "uniform":
                budget = self._uniform_budget(rec_idx, n)
                if n <= budget:
                    new_windows.extend(rec_windows)
                else:
                    idxs = np.linspace(0, n - 1, budget).round().astype(int)
                    for i in idxs:
                        new_windows.append(rec_windows[i])

        self.windows = new_windows

    def _uniform_budget(self, rec_idx: int, n_sliding_windows: int) -> int:
        """Windows per recording under window_strategy='uniform'."""
        if not self.adaptive:
            return self.windows_per_recording

        # Prefer exact total_frames from metadata if present
        duration_seconds = None
        if "total_frames" in self.df.columns:
            val = self.df.iloc[rec_idx]["total_frames"]
            if not pd.isna(val):
                duration_seconds = int(val) / self.frames_per_second

        if duration_seconds is None:
            # Approximate: n_windows * segment_size ≈ total_frames.
            approx_total = n_sliding_windows * self.segment_size
            duration_seconds = approx_total / self.frames_per_second

        n = int(np.ceil(duration_seconds / self.adaptive_max_spacing_seconds))
        return int(np.clip(n, self.adaptive_min_windows, self.adaptive_max_windows))

    # ------------------------------------------------------------------ #
    # Field extraction
    # ------------------------------------------------------------------ #
    def __getitem__(self, idx: int):
        window = self.windows[idx]
        x = self._extract_window_tensor(window)
        row = self.df.iloc[int(window.recording_idx)]
        y = row[self.label_column]
        rc_id = row[self.recording_id_column]
        return x, y, rc_id


def simclr_eval_collate_fn(batch):
    """Collate for ``SimCLREvalDataset``.

    Input:  [(x, y, rc_id), ...]
    Output: (x_batch [B, 1, F, T], y_list, rc_id_list)
    """
    xs, ys, rids = zip(*batch)
    x = torch.stack(xs, dim=0)
    return x, list(ys), list(rids)
