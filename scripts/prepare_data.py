import os
import json
from recoengine.data.ingest import download_and_extract_movielens, load_raw_interactions, load_raw_items
from recoengine.data.validate import validate_dataframes
from recoengine.data.split import chronological_split


def main():
    raw_dir = "data/raw"
    processed_dir = "data/processed"
    os.makedirs(processed_dir, exist_ok=True)

    print("--- [1/4] Downloading / Loading Raw Data ---")
    ml_dir = download_and_extract_movielens(raw_dir=raw_dir)
    interactions = load_raw_interactions(ml_dir)
    items = load_raw_items(ml_dir)
    print(f"Loaded {len(interactions):,} interactions from {interactions['user_id'].nunique()} unique users.")
    print(f"Loaded {len(items):,} items from catalog.")

    print("\n--- [2/4] Validating Contracts & Integrity ---")
    interactions_clean, items_clean = validate_dataframes(interactions, items)
    print("Schema checks and referential integrity passed.")

    print("\n--- [3/4] Performing Chronological Split ---")
    train_df, val_df, test_df, meta = chronological_split(interactions_clean, 0.8, 0.1, 0.1)
    print(f"Train split: {len(train_df):,} rows")
    print(f"Validation split: {len(val_df):,} rows")
    print(f"Test split: {len(test_df):,} rows")

    print("\n--- [4/4] Writing Parquet Snapshots ---")
    train_df.to_parquet(os.path.join(processed_dir, "train.parquet"), index=False)
    val_df.to_parquet(os.path.join(processed_dir, "val.parquet"), index=False)
    test_df.to_parquet(os.path.join(processed_dir, "test.parquet"), index=False)
    items_clean.to_parquet(os.path.join(processed_dir, "items.parquet"), index=False)

    with open(os.path.join(processed_dir, "split_metadata.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print("Data preparation complete. All snapshots persisted to data/processed/.")


if __name__ == "__main__":
    main()