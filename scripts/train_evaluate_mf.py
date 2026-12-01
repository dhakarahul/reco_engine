import os
import json
import pandas as pd
from recoengine.models.matrix_factorization import MatrixFactorizationRecommender
from recoengine.evaluation.metrics import evaluate_recommendations


def main():
    processed_dir = "data/processed"
    print("--- [1/3] Loading Processed Parquet Data ---")
    train_df = pd.read_parquet(os.path.join(processed_dir, "train.parquet"))
    val_df = pd.read_parquet(os.path.join(processed_dir, "val.parquet"))
    items_df = pd.read_parquet(os.path.join(processed_dir, "items.parquet"))
    total_items = len(items_df)

    # Load baseline metrics for comparison
    with open(os.path.join(processed_dir, "baseline_metrics.json"), "r") as f:
        baseline_metrics = json.load(f)

    print("\n--- [2/3] Fitting Matrix Factorization (SVD) ---")
    model = MatrixFactorizationRecommender(n_factors=32, random_state=42)
    model.fit(train_df)
    print("Matrix Factorization model trained.")

    print("\n--- [3/3] Evaluating Personalization on Validation Set ---")
    val_positives = val_df[val_df["rating"] >= 4.0]
    ground_truth = val_positives.groupby("user_id")["item_id"].apply(set).to_dict()

    predictions = {}
    for user_id in ground_truth.keys():
        predictions[user_id] = model.recommend(user_id=user_id, k=20, exclude_seen=True)

    mf_results = evaluate_recommendations(
        predictions=predictions,
        ground_truth=ground_truth,
        total_items_count=total_items,
        k_list=[5, 10, 20]
    )

    print("\n=================== MODEL COMPARISON ===================")
    print(f"{'Metric':<14} | {'Popularity':<12} | {'Matrix Fact (SVD)':<18} | {'Delta':<10}")
    print("-" * 62)
    for metric in ["ndcg@5", "ndcg@10", "recall@5", "recall@10", "coverage@10"]:
        base_val = baseline_metrics.get(metric, 0.0)
        mf_val = mf_results.get(metric, 0.0)
        delta = mf_val - base_val
        sign = "+" if delta >= 0 else ""
        print(f"{metric:<14} | {base_val:<12.4f} | {mf_val:<18.4f} | {sign}{delta:.4f}")
    print("========================================================")

    # Persist results
    with open(os.path.join(processed_dir, "mf_metrics.json"), "w") as f:
        json.dump(mf_results, f, indent=2)


if __name__ == "__main__":
    main()