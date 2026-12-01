import os
import json
import pickle
from pathlib import Path
from typing import Dict, Any

import mlflow
import pandas as pd

from recoengine.models.matrix_factorization import MatrixFactorizationRecommender
from recoengine.serving.engine import TwoStageRecommenderEngine
from recoengine.evaluation.metrics import evaluate_recommendations

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def train_and_evaluate_candidate(
    n_factors: int = 32,
    random_state: int = 42,
    processed_dir: Path = PROJECT_ROOT / "data" / "processed",
    artifacts_dir: Path = PROJECT_ROOT / "artifacts"
) -> Dict[str, Any]:
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    mlflow.set_experiment("RecoEngine-Evaluation")

    with mlflow.start_run(run_name=f"svd_factors_{n_factors}") as run:
        mlflow.log_params({
            "model_type": "TruncatedSVD",
            "n_factors": n_factors,
            "random_state": random_state,
            "relevance_threshold": 4.0
        })

        train_path = processed_dir / "train.parquet"
        val_path = processed_dir / "val.parquet"
        items_path = processed_dir / "items.parquet"
        baseline_path = processed_dir / "baseline_metrics.json"

        if not train_path.exists():
            raise FileNotFoundError(f"Missing training dataset at {train_path}. Run scripts/prepare_data.py first.")

        train_df = pd.read_parquet(train_path)
        val_df = pd.read_parquet(val_path)
        items_df = pd.read_parquet(items_path)
        total_items = len(items_df)

        mlflow.log_metrics({
            "train_row_count": float(len(train_df)),
            "val_row_count": float(len(val_df)),
            "catalog_size": float(total_items)
        })

        # Train Candidate
        model = MatrixFactorizationRecommender(n_factors=n_factors, random_state=random_state)
        model.fit(train_df)

        # Evaluate on validation split
        val_positives = val_df[val_df["rating"] >= 4.0]
        ground_truth = val_positives.groupby("user_id")["item_id"].apply(set).to_dict()

        predictions = {}
        for user_id in ground_truth.keys():
            predictions[user_id] = model.recommend(user_id=user_id, k=20, exclude_seen=True)

        candidate_metrics = evaluate_recommendations(
            predictions=predictions,
            ground_truth=ground_truth,
            total_items_count=total_items,
            k_list=[5, 10, 20]
        )

        # Log metrics to MLflow replacing '@' with '_at_'
        for metric_name, score in candidate_metrics.items():
            mlflow_key = metric_name.replace("@", "_at_")
            mlflow.log_metric(mlflow_key, score)

        # Baseline checks
        with open(baseline_path, "r") as f:
            baseline_metrics = json.load(f)

        coverage_boost = candidate_metrics["coverage@10"] > (baseline_metrics["coverage@10"] * 1.5)
        ndcg_acceptable = candidate_metrics["ndcg@10"] >= (baseline_metrics["ndcg@10"] * 0.90)
        passed_gates = bool(coverage_boost and ndcg_acceptable)

        mlflow.log_metric("gate_passed", int(passed_gates))
        print(f"\n--- Quality Gate Checks ---")
        print(f"Coverage@10 Boost: {candidate_metrics['coverage@10']:.4f} vs Baseline {baseline_metrics['coverage@10']:.4f} -> {coverage_boost}")
        print(f"NDCG@10 Retained : {candidate_metrics['ndcg@10']:.4f} vs Baseline {baseline_metrics['ndcg@10']:.4f} -> {ndcg_acceptable}")
        print(f"Promotion Status : {'PROMOTED' if passed_gates else 'REJECTED'}")

        if passed_gates:
            engine = TwoStageRecommenderEngine(
                candidate_model=model,
                items_df=items_df,
                model_version=f"svd-k{n_factors}-run-{run.info.run_id[:8]}"
            )
            target_path = artifacts_dir / "recommender_engine.pkl"
            with open(target_path, "wb") as f:
                pickle.dump(engine, f)
            print(f"Active model updated at {target_path}")

        return {
            "run_id": run.info.run_id,
            "passed_gates": passed_gates,
            "metrics": candidate_metrics
        }


if __name__ == "__main__":
    train_and_evaluate_candidate(n_factors=32)