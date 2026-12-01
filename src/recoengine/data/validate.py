from typing import Tuple
import pandas as pd
import pandera.pandas as pa
from pandera.pandas import Column, Check, DataFrameSchema

InteractionSchema = DataFrameSchema(
    {
        "user_id": Column(int, Check.greater_than(0), nullable=False),
        "item_id": Column(int, Check.greater_than(0), nullable=False),
        "rating": Column(float, Check.in_range(1.0, 5.0), nullable=False),
        "timestamp": Column(int, Check.greater_than(0), nullable=False),
    },
    coerce=True,
    strict=True
)

ItemSchema = DataFrameSchema(
    {
        "item_id": Column(int, Check.greater_than(0), nullable=False),
        "title": Column(str, nullable=False),
        "release_date": Column(str, nullable=True),
    },
    coerce=True,
    strict=True
)


def validate_dataframes(interactions: pd.DataFrame, items: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Validates schemas, duplicate rows, and catalog referential integrity."""
    interactions_clean = InteractionSchema.validate(interactions)
    items_clean = ItemSchema.validate(items)

    duplicates = interactions_clean.duplicated(subset=["user_id", "item_id"], keep=False).sum()
    if duplicates > 0:
        print(f"Resolving {duplicates} duplicate interactions (keeping latest timestamp)...")
        interactions_clean = (
            interactions_clean.sort_values(by="timestamp", ascending=True)
            .drop_duplicates(subset=["user_id", "item_id"], keep="last")
            .reset_index(drop=True)
        )

    valid_items = set(items_clean["item_id"])
    orphans = ~interactions_clean["item_id"].isin(valid_items)
    orphan_count = orphans.sum()
    if orphan_count > 0:
        raise ValueError(f"Integrity check failed: {orphan_count} interactions reference missing items.")

    return interactions_clean, items_clean