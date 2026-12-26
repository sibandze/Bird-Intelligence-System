# src/data/datasets/supervised.py

from collections import Counter

import pandas as pd
import torch

from .base import BaseSpectrogramDataset
from ..augmentations import SpecAugmentation


class SupervisedBirdSongDataset(BaseSpectrogramDataset):
    """Supervised learning dataset returning ``(x, y)`` per WindowIndex.

    Labels are looked up from ``df[label_column]``, where ``label_column``
    is a required argument — typically ``config["data"]["label_column"]``.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        label_column: str,
        label_to_idx: dict = None,
        return_recording_id: bool = False,
        spec_aug_config: dict = None,
        recording_id_column: str = "rc_id",
        recording_id_fallback_column: str = "spectrogram_filename",
        **kwargs,
    ):
        super().__init__(df=df, **kwargs)

        if label_column not in df.columns:
            raise KeyError(
                f"Label column {label_column!r} not found in DataFrame. "
                f"Available columns: {sorted(df.columns)}. "
                f"Re-run the pipeline if the CSV predates canonicalization."
            )
        self.label_column = label_column

        spec_cfg = spec_aug_config or {"enabled": False}
        self.aug_pipeline.add(
            SpecAugmentation(
                enabled=spec_cfg.get("enabled", False),
                prob=spec_cfg.get("prob", 0.5),
                num_freq_masks=spec_cfg.get("num_freq_masks", 1),
                freq_mask_param=spec_cfg.get("freq_mask_param", 0),
                num_time_masks=spec_cfg.get("num_time_masks", 1),
                time_mask_param=spec_cfg.get("time_mask_param", 0),
            )
        )

        if label_to_idx is None:
            unique_labels = sorted(df[label_column].unique())
            self.label_to_idx = {name: idx for idx, name in enumerate(unique_labels)}
        else:
            self.label_to_idx = label_to_idx

        self.idx_to_label = {v: k for k, v in self.label_to_idx.items()}
        self.num_classes = len(self.label_to_idx)

        missing_labels = set(df[label_column].unique()) - set(self.label_to_idx.keys())
        if missing_labels:
            raise ValueError(
                f"DataFrame contains labels not in label_to_idx mapping: "
                f"{sorted(missing_labels)}. Pass None to rebuild."
            )

        self.return_recording_id = return_recording_id
        self.recording_id_column = recording_id_column
        self.recording_id_fallback_column = recording_id_fallback_column

    def _get_recording_id(self, row: pd.Series, fallback_idx: int):
        if self.recording_id_column in row.index and pd.notna(
            row[self.recording_id_column]
        ):
            return row[self.recording_id_column]
        if (
            self.recording_id_fallback_column
            and self.recording_id_fallback_column in row.index
            and pd.notna(row[self.recording_id_fallback_column])
        ):
            return row[self.recording_id_fallback_column]
        raise KeyError(
            f"Neither {self.recording_id_column!r} nor "
            f"{self.recording_id_fallback_column!r} found with non-null value "
            f"for recording row {fallback_idx}."
        )

    def __getitem__(self, idx: int):
        window = self.windows[idx]
        x = self._apply_augmentations(self._extract_window_tensor(window))
        row = self.df.iloc[window.recording_idx]
        y = torch.tensor(self.label_to_idx[row[self.label_column]], dtype=torch.long)
        if self.return_recording_id:
            return x, y, self._get_recording_id(row, window.recording_idx)
        return x, y

    def get_label_distribution(self) -> dict:
        label_counts = Counter()
        for window in self.windows:
            row = self.df.iloc[window.recording_idx]
            label_counts[self.label_to_idx[row[self.label_column]]] += 1
        return dict(label_counts)

    def _apply_augmentations(self, mel_tensor: torch.Tensor) -> torch.Tensor:
        if self.train:
            return self.aug_pipeline(mel_tensor)
        return mel_tensor
