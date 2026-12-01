import os
import json
import pandas as pd
from recoengine.models.popularity import PopularityRecommender
from recoengine.evaluation.metrics import evaluate_recommendations


def main():
    processed_dir = "data/processed"
    print("--- [1/3] Loading Processed Parquet Data ---")
    train_df = pd.read_parquet(os.path.join(processed_dir, "train.parquet"))
    val_df = pd.read_parquet(os.path.join(processed_dir, "val.parquet"))
    items_df = pd.read_parquet(os.path.join(processed_dir, "items.parquet"))
    total_items = len(items_df)

    print(f"Train set: {len(train_df):,} rows | Validation set: {len(val_df):,} rows")
    print(f"Catalogue size: {total_items:,} items")

    print("\n--- [2/3] Fitting Popularity Baseline ---")
    model = PopularityRecommender(relevance_threshold=4.0)
    model.fit(train_df)
    print("Popularity model trained.")

    print("\n--- [3/3] Evaluating on Validation Set ---")
    # Ground truth: positive interactions in the validation split (rating >= 4.0)
    val_positives = val_df[val_df["rating"] >= 4.0]
    ground_truth = val_positives.groupby("user_id")["item_id"].apply(set).to_dict()

    print(f"Number of testable users in validation window: {len(ground_truth)}")

    # Generate predictions for all validation users (K=20)
    predictions = {}
    for user_id in ground_truth.keys():
        predictions[user_id] = model.recommend(user_id=user_id, k=20, exclude_seen=True)

    results = evaluate_recommendations(
        predictions=predictions,
        ground_truth=ground_truth,
        total_items_count=total_items,
        k_list=[5, 10, 20]
    )

    print("\n================ POPULARITY BASELINE RESULTS ================")
    for metric, value in results.items():
        print(f"  {metric:<15}: {value:.4f}")
    print("=============================================================")

    # Persist baseline results
    with open(os.path.join(processed_dir, "baseline_metrics.json"), "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()