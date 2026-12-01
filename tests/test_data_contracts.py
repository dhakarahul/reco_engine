import pandas as pd
import pytest
from pandera.errors import SchemaError

from recoengine.data.validate import InteractionSchema, ItemSchema, validate_dataframes


def test_interaction_schema_valid():
    df = pd.DataFrame({
        "user_id": [1, 2, 3],
        "item_id": [101, 102, 103],
        "rating": [1.0, 3.5, 5.0],
        "timestamp": [1600000000, 1600000001, 1600000002]
    })
    validated_df = InteractionSchema.validate(df)
    assert len(validated_df) == 3


def test_interaction_schema_invalid_rating():
    df = pd.DataFrame({
        "user_id": [1],
        "item_id": [101],
        "rating": [5.5],  # Out of [1.0, 5.0] bounds
        "timestamp": [1600000000]
    })
    with pytest.raises(SchemaError):
        InteractionSchema.validate(df)


def test_referential_integrity_catches_orphans():
    interactions = pd.DataFrame({
        "user_id": [1, 2],
        "item_id": [101, 999],  # 999 does not exist in items
        "rating": [4.0, 3.0],
        "timestamp": [1600000000, 1600000001]
    })
    items = pd.DataFrame({
        "item_id": [101],
        "title": ["Toy Story (1995)"],
        "release_date": ["01-Jan-1995"]
    })

    with pytest.raises(ValueError, match="Integrity check failed: 1 interactions reference missing items."):
        validate_dataframes(interactions, items)