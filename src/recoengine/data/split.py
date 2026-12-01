from typing import Tuple, Dict
import pandas as pd


def chronological_split(
    interactions: pd.DataFrame,
    train_ratio: float = 0.80,
    val_ratio: float = 0.10,
    test_ratio: float = 0.10
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, int]]:
    """Splits interactions chronologically to avoid future temporal leakage."""
    if not round(train_ratio + val_ratio + test_ratio, 5) == 1.0:
        raise ValueError("Split ratios must sum to 1.0")

    # Sort strictly by timestamp
    sorted_df = interactions.sort_values(by="timestamp", ascending=True).reset_index(drop=True)
    n = len(sorted_df)

    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))

    train_df = sorted_df.iloc[:train_end].copy()
    val_df = sorted_df.iloc[train_end:val_end].copy()
    test_df = sorted_df.iloc[val_end:].copy()

    metadata = {
        "total_interactions": n,
        "train_interactions": len(train_df),
        "val_interactions": len(val_df),
        "test_interactions": len(test_df),
        "train_min_ts": int(train_df["timestamp"].min()),
        "train_max_ts": int(train_df["timestamp"].max()),
        "val_min_ts": int(val_df["timestamp"].min()),
        "val_max_ts": int(val_df["timestamp"].max()),
        "test_min_ts": int(test_df["timestamp"].min()),
        "test_max_ts": int(test_df["timestamp"].max()),
    }

    return train_df, val_df, test_df, metadata