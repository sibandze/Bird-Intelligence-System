# src/data/windowing/strategies.py

import random

import pandas as pd

from .base import BaseWindowStrategy
from .index import WindowIndex


def build_valid_starts(
    total_frames: int,
    segment_size: int,
    stride: int,
) -> list[int]:
    """All valid temporal window start positions for one recording.

    The final tail window is included even if it doesn't land on a
    stride boundary, so the end of the recording is always covered.

    Args:
        total_frames: Total spectrogram frames in the recording.
        segment_size: Frames per training window.
        stride: Step between consecutive start positions (frames).

    Returns:
        Sorted list of valid start frame indices. Always non-empty;
        returns ``[0]`` for recordings shorter than ``segment_size``.
    """
    if total_frames <= segment_size:
        return [0]
    max_start = total_frames - segment_size
    starts = list(range(0, max_start + 1, stride))
    if starts[-1] != max_start:
        starts.append(max_start)
    return starts


class SlidingWindowStrategy(BaseWindowStrategy):
    """Exposes one temporal window per recording per epoch.

    The selected window advances by ``stride`` frames each epoch, then
    cycles. Produces deterministic, cyclic window selection: every
    recording contributes its ``epoch % W``-th window on a given epoch,
    so batch composition is correlated with temporal position within
    recordings.

    Prefer :class:`QueueWindowStrategy` for training — it draws from a
    per-recording shuffled cycle and produces i.i.d.-ish batch
    composition with full coverage per cycle.
    """

    def __init__(self, stride: int = 256):
        if stride <= 0:
            raise ValueError(f"Stride must be positive, got {stride}")
        self.stride = stride

    def build_window_index(
        self,
        df: pd.DataFrame,
        segment_size: int,
        get_frames_fn: callable,
        epoch: int = 0,
        is_train: bool = True,
    ) -> list[WindowIndex]:
        windows = []

        for idx, row in df.iterrows():
            total_frames = get_frames_fn(row, idx)
            starts = build_valid_starts(total_frames, segment_size, self.stride)

            if not is_train:
                # Eval: return every deterministic window per recording.
                for start in starts:
                    end = min(start + segment_size, total_frames)
                    windows.append(WindowIndex(idx, start, end))
                continue

            # Train: one window per recording, advanced by epoch.
            window_idx = epoch % len(starts)
            start = starts[window_idx]
            end = min(start + segment_size, total_frames)
            windows.append(WindowIndex(idx, start, end))

        return windows


class RandomWindowStrategy(BaseWindowStrategy):
    """Selects one random temporal window per recording per epoch.

    Offset is drawn uniformly from ``[0, max_start]`` — continuous, not
    restricted to the stride grid. Seeded by ``epoch + idx`` so results
    are reproducible given the same epoch. Windows may repeat across
    epochs, and rare windows may be missed for many consecutive epochs.
    """

    def build_window_index(
        self,
        df: pd.DataFrame,
        segment_size: int,
        get_frames_fn: callable,
        epoch: int = 0,
        is_train: bool = True,
    ) -> list[WindowIndex]:
        windows = []

        for idx, row in df.iterrows():
            total_frames = get_frames_fn(row, idx)
            max_start = max(0, total_frames - segment_size)

            if is_train and max_start > 0:
                rng = random.Random(epoch + idx)
                start = rng.randint(0, max_start)
            else:
                start = max_start // 2

            end = min(start + segment_size, total_frames)
            windows.append(WindowIndex(idx, start, end))

        return windows


class CenterWindowStrategy(BaseWindowStrategy):
    """One deterministic center window per recording.

    Intended for inference / diagnostics. Ignores ``epoch`` — every
    call returns the same windows for the same input.
    """

    def build_window_index(
        self,
        df: pd.DataFrame,
        segment_size: int,
        get_frames_fn: callable,
        epoch: int = 0,
        is_train: bool = False,
    ) -> list[WindowIndex]:
        windows = []

        for idx, row in df.iterrows():
            total_frames = get_frames_fn(row, idx)
            max_start = max(0, total_frames - segment_size)
            start = max_start // 2
            end = min(start + segment_size, total_frames)
            windows.append(WindowIndex(idx, start, end))

        return windows


class QueueWindowStrategy(BaseWindowStrategy):
    """Per-recording shuffled-cycle sampling with full coverage guarantee.

    For each recording, windows are drawn from a *virtual stream* formed
    by concatenating shuffled cycles. Cycle ``c`` for recording ``r`` is
    a fresh shuffle of the recording's windows, seeded by ``f"{r}:{c}"``.
    Each epoch consumes ``n_draw = min(n_per_epoch, W)`` positions from
    that stream, starting at position ``epoch * n_draw``.

    Properties:

    * **Full coverage per cycle.** Every window of every recording is
      seen exactly once per cycle. No window can be unlucky for hundreds
      of epochs.
    * **No repeats within a cycle.** Stronger than i.i.d. random, which
      wastes slots on duplicate windows.
    * **N > W caps at W.** If ``n_per_epoch`` exceeds the recording's
      window count, the whole recording is yielded each epoch
      (freshly shuffled). Matches the intuitive "N longer than the
      recording" semantics.
    * **Stateless and deterministic.** No per-dataset queue state.
      Offsets depend only on ``(idx, epoch, n_per_epoch, W)``. DDP-safe:
      no cross-rank drift. Resume-safe: re-running from a checkpoint
      yields the same windows for the same epoch.
    * **Bounded, uniform compute per epoch.** ``sum_r min(n_per_epoch, W_r)``
      windows total. Predictable wall-clock.

    Args:
        n_per_epoch: Windows to draw per recording per epoch. Must be
            positive. With ``n_per_epoch=4`` and ~500 training
            recordings, one epoch yields ~2000 gradient updates —
            roughly 4x the throughput of ``SlidingWindowStrategy`` at
            the same wall-clock budget per update.
        stride: Step between start positions when enumerating a
            recording's valid windows (same semantics as
            ``SlidingWindowStrategy``). Determines the size of ``W``.
    """

    def __init__(self, n_per_epoch: int = 4, stride: int = 256):
        if isinstance(n_per_epoch, bool) or not isinstance(n_per_epoch, int):
            raise ValueError(
                f"n_per_epoch must be a positive integer, " f"got {n_per_epoch!r}"
            )
        if n_per_epoch <= 0:
            raise ValueError(f"n_per_epoch must be positive, got {n_per_epoch}")
        if isinstance(stride, bool) or not isinstance(stride, int):
            raise ValueError(f"stride must be a positive integer, got {stride!r}")
        if stride <= 0:
            raise ValueError(f"Stride must be positive, got {stride}")
        self.n_per_epoch = n_per_epoch
        self.stride = stride

    @staticmethod
    def _shuffled_starts(
        starts: list[int],
        recording_idx: int,
        cycle: int,
    ) -> list[int]:
        """Return a fresh shuffle of ``starts`` for one (recording, cycle).

        Deterministic: same ``(starts, recording_idx, cycle)`` always
        produces the same order. No state is stored.
        """
        rng = random.Random(f"{recording_idx}:{cycle}")
        out = list(starts)
        rng.shuffle(out)
        return out

    def build_window_index(
        self,
        df: pd.DataFrame,
        segment_size: int,
        get_frames_fn: callable,
        epoch: int = 0,
        is_train: bool = True,
    ) -> list[WindowIndex]:
        windows: list[WindowIndex] = []

        for idx, row in df.iterrows():
            total_frames = get_frames_fn(row, idx)
            starts = build_valid_starts(total_frames, segment_size, self.stride)
            W = len(starts)

            if not is_train:
                # Eval: return every window, same shape as SlidingWindow.
                # Recording-level val aggregation depends on this.
                for start in starts:
                    end = min(start + segment_size, total_frames)
                    windows.append(WindowIndex(idx, start, end))
                continue

            # Train: draw n_draw from the virtual stream.
            # - n_draw = min(N, W): cap at whole recording if N > W.
            # - cycle / offset decompose epoch * n_draw into
            #   (which cycle, position within that cycle).
            # - The while loop handles the case where n_draw doesn't
            #   divide W: an epoch can straddle two cycles.
            n_draw = min(self.n_per_epoch, W)
            total_pos = epoch * n_draw
            cycle = total_pos // W
            offset = total_pos % W

            drawn = 0
            while drawn < n_draw:
                shuffled = self._shuffled_starts(starts, idx, cycle)
                take = min(n_draw - drawn, W - offset)
                for j in range(offset, offset + take):
                    start = shuffled[j]
                    end = min(start + segment_size, total_frames)
                    windows.append(WindowIndex(idx, start, end))
                drawn += take
                offset += take
                if offset >= W:
                    cycle += 1
                    offset = 0

        return windows
