import uuid
from typing import List, Dict, Any, Optional
import pandas as pd

from recoengine.models.matrix_factorization import MatrixFactorizationRecommender
from recoengine.models.popularity import PopularityRecommender


class TwoStageRecommenderEngine:
    """Production serving engine wrapping candidate retrieval, ranking, and cold-start fallback."""

    def __init__(
        self,
        candidate_model: MatrixFactorizationRecommender,
        items_df: pd.DataFrame,
        model_version: str = "svd-candidate-v1",
    ):
        self.candidate_model = candidate_model
        self.items_df = items_df.set_index("item_id")
        self.model_version = model_version
        self.item_titles: Dict[int, str] = items_df.set_index("item_id")["title"].to_dict()

    def recommend(
        self,
        user_id: int,
        k: int = 10,
        exclude_seen: bool = True
    ) -> Dict[str, Any]:
        """Runs candidate generation + ranking and formats the response."""
        request_id = str(uuid.uuid4())

        # Retrieve top candidates
        recommended_ids = self.candidate_model.recommend(
            user_id=user_id,
            k=k,
            exclude_seen=exclude_seen
        )

        # Get scores for the ranked candidates
        candidate_scores = self.candidate_model.get_candidate_scores(user_id, recommended_ids)

        items_payload = []
        for rank, item_id in enumerate(recommended_ids, start=1):
            items_payload.append({
                "item_id": int(item_id),
                "title": self.item_titles.get(item_id, "Unknown Title"),
                "score": round(float(candidate_scores.get(item_id, 0.0)), 4),
                "rank": rank,
            })

        is_fallback = user_id not in self.candidate_model.user_to_idx

        return {
            "user_id": user_id,
            "request_id": request_id,
            "model_version": self.model_version,
            "is_fallback": is_fallback,
            "recommendations": items_payload,
        }

    def get_item_details(self, item_id: int) -> Optional[Dict[str, Any]]:
        """Fetches catalog metadata for an individual item."""
        if item_id in self.items_df.index:
            row = self.items_df.loc[item_id]
            return {
                "item_id": item_id,
                "title": row["title"],
                "release_date": str(row["release_date"]) if pd.notna(row["release_date"]) else None,
            }
        return None