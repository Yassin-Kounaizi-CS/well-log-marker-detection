"""
PyTorch datasets and window generators for stratigraphic marker detection.

Provides two data formulations:
1. Sliding-window classification (`make_sliding_windows`) for local models
   (1D-CNN, CNN-LSTM, LSTM-FCN).
2. Full-well sequence-to-sequence dataset (`WellSeqDataset` + `collate_wells`)
   with geology-constrained cut-and-paste augmentation for `LithoFormer`.
"""

from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src.preprocessing import STEP, WINDOW, HALF


def extract_window(x: np.ndarray, center: int, half_window: int = HALF) -> Optional[np.ndarray]:
    """Extract a fixed-length window centered at `center`, or return None if out of bounds."""
    if half_window <= center <= len(x) - half_window:
        return x[center - half_window : center + half_window]
    return None


def make_sliding_windows(
    well_ids: Sequence[int],
    signals: Dict[int, Tuple[np.ndarray, np.ndarray]],
    tops: pd.Series,
    n_pos: int = 16,
    jitter: int = 4,
    n_neg: int = 200,
    exclusion_buffer: int = 40,
    step: float = STEP,
    window: int = WINDOW,
    seed: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate labeled sliding windows for binary horizon classification.

    Args:
        well_ids: Sequence of integer well IDs to sample from.
        signals: Dict `{well_id: (grid, normalized_gr)}` from `prepare_dataset_signals`.
        tops: Series mapping well IDs to true marker depth (ft).
        n_pos: Number of jittered positive windows sampled per well (default: 16).
        jitter: Uniform random positional jitter in samples (default: ±4 samples = ±2 ft).
        n_neg: Number of candidate random negative windows sampled per well (default: 200).
        exclusion_buffer: Minimum distance in samples from the true top for negatives (default: 40 = 20 ft).
        step: Depth grid spacing in feet (default: 0.5 ft).
        window: Window length in samples (default: 256 = 128 ft).
        seed: Random seed for reproducible sampling.

    Returns:
        X: Float32 array of shape `(N, 1, window)`.
        y: Float32 binary label array of shape `(N,)`.
    """
    rng = np.random.default_rng(seed)
    half = window // 2
    X_list: List[np.ndarray] = []
    y_list: List[int] = []

    for w in well_ids:
        grid, x = signals[int(w)]
        top_idx = int(round((tops[w] - grid[0]) / step))

        centers = [(top_idx + int(rng.integers(-jitter, jitter + 1)), 1) for _ in range(n_pos)]
        neg_candidates = rng.integers(half, len(x) - half, size=n_neg)
        centers += [(int(c), 0) for c in neg_candidates if abs(int(c) - top_idx) > exclusion_buffer]

        for c, label in centers:
            win = extract_window(x, c, half_window=half)
            if win is not None:
                X_list.append(win)
                y_list.append(label)

    X = np.stack(X_list)[:, None, :].astype(np.float32)
    y = np.array(y_list, dtype=np.float32)
    return X, y


class WellSeqDataset(Dataset):
    """
    Full-well Seq2Seq dataset for `LithoFormer`.

    Each item returns:
        - `x_seq`: `(L, 1)` normalized Gamma-Ray sequence over the entire well.
        - `y_zone`: `(L,)` stratigraphic zonation target (0 above marker, 1 at/below marker).
        - `y_edge`: `(L, 1)` Gaussian boundary target centered at the true marker depth.
    """

    def __init__(
        self,
        well_ids: Sequence[int],
        signals: Dict[int, Tuple[np.ndarray, np.ndarray]],
        tops: pd.Series,
        augment: bool = False,
        aug_prob: float = 0.5,
        w_ft: float = 100.0,
        e_ft: float = 200.0,
        edge_sigma_pts: float = 6.0,
        step: float = STEP,
        seed: int = 0,
    ):
        self.well_ids = [int(w) for w in well_ids]
        self.signals = signals
        self.tops = tops
        self.augment = augment
        self.aug_prob = aug_prob
        self.step = step
        self.W = int(round(w_ft / step))
        self.E = int(round(e_ft / step))
        self.edge_sigma_pts = edge_sigma_pts
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.well_ids)

    def _constrained_augment(self, x: np.ndarray, top_idx: int) -> np.ndarray:
        """
        Cut-and-paste augmentation: copies the `2W` signature around the true marker
        and pastes it outside `[top_idx - E, top_idx + E]` without altering ground-truth labels,
        teaching the Transformer to reject out-of-context local false positives.
        """
        L = len(x)
        W = min(self.W, top_idx, L - top_idx)
        if W < 10:
            return x

        left_end = top_idx - self.E
        right_start = top_idx + self.E
        valid_ranges = []
        if left_end > W:
            valid_ranges.append(np.arange(W, left_end))
        if L - W > right_start:
            valid_ranges.append(np.arange(right_start, L - W))

        if not valid_ranges:
            return x

        candidates = np.concatenate(valid_ranges)
        d_new = int(self.rng.choice(candidates))
        x_aug = x.copy()
        x_aug[d_new - W : d_new + W] = x[top_idx - W : top_idx + W]
        return x_aug

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        w = self.well_ids[idx]
        grid, x = self.signals[w]
        L = len(x)
        top_idx = int(np.clip(round((self.tops[w] - grid[0]) / self.step), 0, L - 1))

        if self.augment and self.rng.random() < self.aug_prob:
            x_seq = self._constrained_augment(x, top_idx)
        else:
            x_seq = x

        # Zonation target: 0 above marker, 1 from marker downward (Law of Superposition)
        y_zone = np.zeros(L, dtype=np.int64)
        y_zone[top_idx:] = 1

        # Boundary target: Gaussian peak centered on top_idx (sigma = 6 pts = 3 ft)
        pos = np.arange(L, dtype=np.float32)
        y_edge = np.exp(-0.5 * ((pos - top_idx) / self.edge_sigma_pts) ** 2)[:, None]

        return (
            torch.from_numpy(x_seq[:, None].copy()),
            torch.from_numpy(y_zone),
            torch.from_numpy(y_edge),
        )


def collate_wells(
    batch: Sequence[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Dynamic batch padding preserving each well's exact 0.5 ft depth resolution.

    Returns:
        x_pad: `(B, max_len, C)` padded GR sequences.
        y_zone_pad: `(B, max_len)` padded zonation labels.
        y_edge_pad: `(B, max_len, K)` padded boundary targets.
        valid_mask: `(B, max_len)` boolean mask indicating valid (non-padded) depth steps.
    """
    B = len(batch)
    max_len = max(item[0].shape[0] for item in batch)
    C = batch[0][0].shape[1]
    K = batch[0][2].shape[1]

    x_pad = torch.zeros(B, max_len, C, dtype=torch.float32)
    y_zone_pad = torch.zeros(B, max_len, dtype=torch.long)
    y_edge_pad = torch.zeros(B, max_len, K, dtype=torch.float32)
    valid_mask = torch.zeros(B, max_len, dtype=torch.bool)

    for i, (x, yz, ye) in enumerate(batch):
        L = x.shape[0]
        x_pad[i, :L] = x
        y_zone_pad[i, :L] = yz
        y_edge_pad[i, :L] = ye
        valid_mask[i, :L] = True

    return x_pad, y_zone_pad, y_edge_pad, valid_mask