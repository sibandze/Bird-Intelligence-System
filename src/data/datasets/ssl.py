# src/data/datasets/ssl.py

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

        # Add acoustic augmentations
        acoustic_cfg = acoustic_aug_config or {"enabled": True, "noise_level": 0.05}
        self.aug_pipeline.add(
            AcousticAugmentation(
                enabled=acoustic_cfg.get("enabled", True),
                noise_level=acoustic_cfg.get("noise_level", 0.05),
                noise_prob=acoustic_cfg.get("noise_prob", 1.0),
            )
        )

        # Add spectrogram augmentations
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

    def _generate_view(self, window) -> torch.Tensor:
        """Generate a single augmented view from a window."""
        view = self._extract_window_tensor(window)
        if self.apply_augmentation:
            view = self.aug_pipeline(view)
        return view

    def __getitem__(self, idx: int):
        window = self.windows[idx]
        x1 = self._generate_view(window)
        x2 = self._generate_view(window)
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


# Framework-specific aliases
# Keep separate names so we can extend them later without breaking API
simclr_collate_fn = _ssl_dual_view_collate
byol_collate_fn = _ssl_dual_view_collate
moco_collate_fn = _ssl_dual_view_collate


# ---------------------------------------------------------------------
# k-NN Evaluation Dataset (single-view, unaugmented, labeled)
# ---------------------------------------------------------------------


class SimCLREvalDataset(BaseSpectrogramDataset):
    """Single-view, unaugmented dataset for recording-level k-NN eval.

    Yields ``(x, y, rc_id)`` per window. The caller is expected to pass a
    ``df`` already filtered to rows with non-null labels (and — for the
    val split — to species present in the reference/train split).

    Label and recording-id extraction
    ---------------------------------
    By default we try, in order, per window:

      1. ``getattr(window, field_name)`` — if ``WindowIndex`` carries
         the source df row's fields as attributes (e.g. ``window.species``,
         ``window.rc_id``).
      2. ``window[field_name]`` — if the window is a dict-like.
      3. ``self.df.iloc[window.row_idx][field_name]`` — if the window
         exposes a positional ``row_idx`` into ``df``.

    If your ``WindowIndex`` layout does not match any of the above, pass
    ``label_getter`` / ``recording_id_getter`` (each a callable that
    takes the window and returns the field value).
    """

    def __init__(
        self,
        label_column: str = "species",
        recording_id_column: str = "rc_id",
        label_getter=None,
        recording_id_getter=None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.label_column = label_column
        self.recording_id_column = recording_id_column
        # `self.df` is set by BaseSpectrogramDataset.__init__ from `df` kwarg.
        self._label_getter = label_getter or (
            lambda w: self._extract_field(w, label_column)
        )
        self._rid_getter = recording_id_getter or (
            lambda w: self._extract_field(w, recording_id_column)
        )

    def _extract_field(self, window, field_name: str):
        # 1. attribute access (most common for namedtuple/dataclass windows)
        if hasattr(window, field_name):
            return getattr(window, field_name)
        # 2. dict-style
        try:
            if field_name in window:  # type: ignore[operator]
                return window[field_name]  # type: ignore[index]
        except (TypeError, KeyError):
            pass
        # 3. positional row_idx fallback into the (pre-filtered) df
        row_idx = getattr(window, "row_idx", None)
        if row_idx is None:
            row_idx = getattr(window, "idx", None)
        if row_idx is not None and hasattr(self, "df"):
            return self.df.iloc[int(row_idx)][field_name]
        raise KeyError(
            f"SimCLREvalDataset: cannot extract {field_name!r} from window "
            f"{type(window).__name__}. Provide label_getter/recording_id_getter "
            f"matching your WindowIndex schema."
        )

    def __getitem__(self, idx: int):
        window = self.windows[idx]
        x = self._extract_window_tensor(window)
        y = self._label_getter(window)
        rc_id = self._rid_getter(window)
        return x, y, rc_id


def simclr_eval_collate_fn(batch):
    """Collate for ``SimCLREvalDataset``.

    Input:  [(x, y, rc_id), ...]
    Output: (x_batch [B, 1, F, T], y_batch list, rc_id_batch list)

    Labels and recording ids stay as Python lists rather than tensors so
    they can carry arbitrary hashables (strings, numpy scalars, …). The
    k-NN evaluation converts them to arrays with ``np.asarray``.
    """
    xs, ys, rids = zip(*batch)
    x = torch.stack(xs, dim=0)
    return x, list(ys), list(rids)
