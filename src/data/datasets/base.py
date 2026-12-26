# src/data/datasets/base.py

from pathlib import Path
from typing import Optional, Union

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from ..process_audio import load_local_spectrogram
from ..windowing import (
    build_window_strategy,
    BaseWindowStrategy,
    WindowIndex,
)
from ..augmentations import AugmentationPipeline


def resolve_spectrogram_paths(
    df: pd.DataFrame,
    processed_npy_dir: Union[str, Path],
) -> pd.DataFrame:
    """Populate ``local_spectrogram_path`` from ``processed_npy_dir`` and ``spectrogram_filename``.

    Recomputes ``local_spectrogram_path`` whenever ``spectrogram_filename`` is
    present so metadata CSVs remain portable across environments (and any stale
    absolute paths from another machine are replaced). Returns ``df`` unchanged
    when ``spectrogram_filename`` is absent and ``local_spectrogram_path`` is
    already present (e.g. legacy or mock DataFrames).
    """
    if "spectrogram_filename" not in df.columns:
        if "local_spectrogram_path" in df.columns:
            return df
        raise KeyError(
            "Metadata DataFrame must contain 'spectrogram_filename' "
            "(or legacy 'local_spectrogram_path')."
        )
    base_dir = Path(processed_npy_dir)
    out = df.copy()
    out["local_spectrogram_path"] = out["spectrogram_filename"].map(
        lambda name: (
            str(base_dir / str(name)) if pd.notna(name) and str(name).strip() else name
        )
    )
    return out


class BaseSpectrogramDataset(Dataset):
    """
    Base dataset for spectrogram-based learning.

    The dataset exposes one temporal window per recording per epoch.
    The selected windows are controlled by the configured
    BaseWindowStrategy.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        segment_size: int,
        min_db: float,
        max_db: float,
        window_config: dict,  # ← required now
        train: bool = True,
        spectrogram_dir: Optional[Union[str, Path]] = None,
        mmap_spectrograms: bool = True,
    ):
        self.df = df.reset_index(drop=True)
        self.segment_size = segment_size
        self.min_db = min_db
        self.max_db = max_db
        self.train = train
        self.mmap_spectrograms = bool(mmap_spectrograms)
        self.spectrogram_dir = (
            Path(spectrogram_dir) if spectrogram_dir is not None else None
        )
        self.epoch = 0

        # Initialize augmentation pipeline
        self.aug_pipeline = AugmentationPipeline()

        self.window_strategy: BaseWindowStrategy = build_window_strategy(window_config)

        self._rebuild_window_index()

    def _resolve_spectrogram_path(self, row: pd.Series) -> Path:
        """Resolve the local ``.npy`` spectrogram path for a metadata row."""
        filename = row.get("spectrogram_filename")
        if (
            self.spectrogram_dir is not None
            and pd.notna(filename)
            and str(filename).strip()
        ):
            return self.spectrogram_dir / str(filename)
        legacy_path = row.get("local_spectrogram_path")
        if pd.notna(legacy_path) and str(legacy_path).strip():
            return Path(legacy_path)
        raise KeyError(
            "Cannot locate spectrogram file: provide 'spectrogram_dir' with "
            "'spectrogram_filename' in the DataFrame, or a 'local_spectrogram_path' column."
        )

    def _load_spectrogram(self, row: pd.Series) -> np.ndarray:
        mmap_mode = "r" if self.mmap_spectrograms else None
        return load_local_spectrogram(
            self._resolve_spectrogram_path(row),
            mmap_mode=mmap_mode,
        )

    def _get_total_frames(
        self,
        row: pd.Series,
        idx: int,
    ) -> int:
        """
        Get total spectrogram frames for a recording.

        Uses pre-computed 'total_frames' column from metadata when available.
        Falls back to loading spectrogram header for legacy data.
        """
        # Fast path: use pre-computed frame count from metadata
        if "total_frames" in row and not pd.isna(row["total_frames"]):
            return int(row["total_frames"])

        # Legacy fallback: load spectrogram header/array to get shape
        # This should rarely happen if pipeline properly computes total_frames
        mel = self._load_spectrogram(row)
        return mel.shape[1]

    def _rebuild_window_index(self):
        """
        Rebuild the temporal sample index for the current epoch.
        """

        self.windows: list[WindowIndex] = self.window_strategy.build_window_index(
            df=self.df,
            segment_size=self.segment_size,
            get_frames_fn=self._get_total_frames,
            epoch=self.epoch,
            is_train=self.train,
        )

    def set_epoch(self, epoch: int):
        """
        Update the epoch and rebuild temporal sampling.

        Training loops should call this once before each epoch.

        Note for DDP: Call dataset.set_epoch(epoch) alongside
        sampler.set_epoch(epoch) to keep window indices synchronized
        across distributed processes.
        """

        self.epoch = epoch
        self._rebuild_window_index()

    def __len__(self) -> int:
        return len(self.windows)

    def _extract_window_tensor(
        self,
        window: WindowIndex,
        mel: Optional[np.ndarray] = None,
    ) -> torch.Tensor:
        if mel is None:
            row = self.df.iloc[window.recording_idx]
            mel = self._load_spectrogram(row)

        T = mel.shape[1]
        if T <= self.segment_size:
            pad = self.segment_size - T
            mel_norm = self._normalize(mel)
            mel_crop = np.pad(
                mel_norm, ((0, 0), (0, pad)), mode="constant", constant_values=0.0
            ).astype(mel_norm.dtype, copy=False)
        else:
            # Slice before normalizing so mmap-backed recordings only read the window.
            mel_crop = self._normalize(mel[:, window.start_frame : window.end_frame])

        tensor = torch.from_numpy(np.ascontiguousarray(mel_crop)).float()
        return tensor

    def _normalize(
        self,
        mel: np.ndarray,
    ) -> np.ndarray:
        """
        Normalize log-Mel spectrogram values.

        Mel spectrograms are clipped to a fixed dB range before scaling
        to [0, 1]. Using a global range preserves relative loudness
        between recordings and avoids the distortions introduced by
        per-sample min-max normalization.
        """
        mel = np.clip(
            mel,
            self.min_db,
            self.max_db,
        )

        return (mel - self.min_db) / (self.max_db - self.min_db)
