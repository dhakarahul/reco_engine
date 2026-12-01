import os
import pickle
import pandas as pd
from recoengine.models.matrix_factorization import MatrixFactorizationRecommender
from recoengine.serving.engine import TwoStageRecommenderEngine


def main():
    processed_dir = "data/processed"
    artifacts_dir = "artifacts"
    os.makedirs(artifacts_dir, exist_ok=True)

    print("--- [1/3] Loading Processed Parquet Data ---")
    train_df = pd.read_parquet(os.path.join(processed_dir, "train.parquet"))
    items_df = pd.read_parquet(os.path.join(processed_dir, "items.parquet"))

    print(f"Training on {len(train_df):,} interactions...")
    print("\n--- [2/3] Training Candidate Generation Model ---")
    mf_model = MatrixFactorizationRecommender(n_factors=32, random_state=42)
    mf_model.fit(train_df)

    print("\n--- [3/3] Packaging Engine and Serializing Artifact ---")
    engine = TwoStageRecommenderEngine(
        candidate_model=mf_model,
        items_df=items_df,
        model_version="svd-v1.0.0"
    )

    artifact_path = os.path.join(artifacts_dir, "recommender_engine.pkl")
    with open(artifact_path, "wb") as f:
        pickle.dump(engine, f)

    file_size_mb = os.path.getsize(artifact_path) / (1024 * 1024)
    print(f"Artifact successfully saved to {artifact_path} ({file_size_mb:.2f} MB)")


if __name__ == "__main__":
    main()