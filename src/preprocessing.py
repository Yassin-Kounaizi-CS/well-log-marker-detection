"""
Unified preprocessing pipeline for Colorado GeoX well-log data.

Handles:
- Loading training and test marker tops and Gamma-Ray (GR) well logs.
- Cleaning invalid sentinel values and capping spikes outside [0, 400] API.
- Linear interpolation onto a uniform 0.5 ft depth grid.
- Per-well robust scaling (Median / IQR) clipped to [-5, 5].
- Filtering wells with insufficient samples or out-of-bounds markers.
"""

from pathlib import Path
from typing import Dict, Optional, Tuple
import numpy as np
import pandas as pd

STEP: float = 0.5
WINDOW: int = 256
HALF: int = WINDOW // 2
VALID_TARGETS = ("CODELL", "NIOBRARA", "NIOBARA", "FORT_HAYS")


def load_tops_and_logs(
    data_dir: str | Path,
    target: str = "CODELL",
) -> Tuple[pd.Series, pd.Series, Dict[int, pd.DataFrame]]:
    """
    Load stratigraphic marker depths and raw well logs for the Colorado GeoX split.

    Args:
        data_dir: Root path to the Colorado dataset containing `Training/` and `testdata/`.
        target: Stratigraphic marker column name (e.g., "CODELL", "FORT_HAYS", "NIOBARA").

    Returns:
        tops_train: Series mapping training well IDs to true marker depth (ft).
        tops_test: Series mapping test well IDs to true marker depth (ft).
        logs_by_well: Dictionary mapping each integer well ID to its raw log DataFrame.
    """
    root = Path(data_dir)
    train_tops_df = pd.read_parquet(root / "Training" / "tops.parquet").set_index("well_name")
    test_tops_df = pd.read_csv(root / "testdata" / "tops_100.csv").set_index("wellName")

    # Handle minor naming variants (NIOBARA vs NIOBRARA) gracefully
    if target not in train_tops_df.columns:
        alt = "NIOBARA" if target == "NIOBRARA" else "NIOBRARA"
        if alt in train_tops_df.columns:
            target = alt
        else:
            raise ValueError(f"Target '{target}' not found. Available columns: {list(train_tops_df.columns)}")

    tops_train = train_tops_df[target].dropna()
    tops_test = test_tops_df[target].dropna()
    tops_train.index = tops_train.index.astype(int)
    tops_test.index = tops_test.index.astype(int)

    logs = pd.concat(
        [
            pd.read_parquet(root / "Training" / "logs.parquet"),
            pd.read_parquet(root / "testdata" / "logs_100.parquet"),
        ],
        ignore_index=True,
    )
    logs["wellName"] = logs["wellName"].astype(int)
    logs_by_well = dict(tuple(logs.groupby("wellName")))

    return tops_train, tops_test, logs_by_well


def process_single_well_gr(
    df: Optional[pd.DataFrame],
    step: float = STEP,
    min_samples: int = 2 * WINDOW,
    clip_val: float = 5.0,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """
    Clean, resample, and robustly normalize the Gamma-Ray (GR) curve of a single well.

    Args:
        df: Raw log DataFrame for one well containing `DEPTH` and `GR` columns.
        step: Uniform vertical resampling interval in feet (default: 0.5 ft).
        min_samples: Minimum number of valid GR entries required to retain the well.
        clip_val: Symmetric clipping threshold after Median/IQR scaling.

    Returns:
        Tuple `(grid, x)` where `grid` is the uniform depth array (ft) and `x` is the
        normalized float32 GR signal, or `None` if the well fails quality checks.
    """
    if df is None or "GR" not in df.columns or "DEPTH" not in df.columns:
        return None

    df_clean = df.sort_values("DEPTH")
    df_clean = df_clean[(df_clean["GR"] >= 0.0) & (df_clean["GR"] <= 400.0)]

    if len(df_clean) < min_samples:
        return None

    z = df_clean["DEPTH"].to_numpy()
    gr = df_clean["GR"].to_numpy()

    grid = np.arange(z.min(), z.max() + step / 2.0, step)
    x = np.interp(grid, z, gr)

    q1, med, q3 = np.percentile(x, [25, 50, 75])
    x = np.clip((x - med) / (q3 - q1 + 1e-6), -clip_val, clip_val)

    return grid, x.astype(np.float32)


def prepare_dataset_signals(
    data_dir: str | Path,
    target: str = "CODELL",
    step: float = STEP,
    window: int = WINDOW,
    verbose: bool = True,
) -> Tuple[
    Dict[int, Tuple[np.ndarray, np.ndarray]],
    pd.Series,
    np.ndarray,
    np.ndarray,
]:
    """
    Run the full preprocessing pipeline and return leakage-safe train/test well splits.

    Args:
        data_dir: Root path to the Colorado GeoX dataset.
        target: Target stratigraphic horizon ("CODELL", "FORT_HAYS", or "NIOBARA").
        step: Vertical grid resolution in feet.
        window: Reference window size in samples (used for boundary margin checks).
        verbose: Whether to log summary statistics and skipped wells.

    Returns:
        signals: Dict `{well_id: (grid, normalized_gr)}` for all valid wells.
        tops: Combined Series of true marker depths (ft) indexed by well ID.
        train_wells: 1D numpy array of valid training well IDs.
        test_wells: 1D numpy array of valid test well IDs.
    """
    half = window // 2
    tops_train, tops_test, logs_by_well = load_tops_and_logs(data_dir, target=target)
    tops = pd.concat([tops_train, tops_test])

    if verbose:
        print(f"[{target}] Loaded {len(tops_train)} training wells, {len(tops_test)} test wells.")

    signals: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    skipped_no_gr = 0
    skipped_oob = 0

    for well_id in tops.index:
        processed = process_single_well_gr(
            logs_by_well.get(well_id),
            step=step,
            min_samples=2 * window,
        )
        if processed is None:
            skipped_no_gr += 1
            continue

        grid, _ = processed
        marker_depth = tops[well_id]
        if not (grid[0] + half * step <= marker_depth <= grid[-1] - half * step):
            skipped_oob += 1
            continue

        signals[int(well_id)] = processed

    train_wells = np.array([w for w in tops_train.index if w in signals], dtype=int)
    test_wells = np.array([w for w in tops_test.index if w in signals], dtype=int)

    if verbose:
        print(
            f"[{target}] Retained {len(train_wells)} train wells and {len(test_wells)} test wells "
            f"(skipped {skipped_no_gr} low-GR, {skipped_oob} out-of-bounds)."
        )

    return signals, tops, train_wells, test_wells


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Test Colorado GeoX preprocessing pipeline.")
    parser.add_argument("--data_dir", type=str, default="data/Colorado_data", help="Path to Colorado_data")
    parser.add_argument("--target", type=str, default="CODELL", help="Target marker name")
    args = parser.parse_args()

    signals, tops, train_wells, test_wells = prepare_dataset_signals(
        data_dir=args.data_dir,
        target=args.target,
        verbose=True,
    )