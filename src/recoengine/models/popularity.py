from typing import List, Set, Dict, Optional
import pandas as pd
import numpy as np


class PopularityRecommender:
    """Baseline recommender ranking items by historical interaction frequency."""

    def __init__(self, relevance_threshold: float = 4.0):
        self.relevance_threshold = relevance_threshold
        self.ranked_item_ids: List[int] = []
        self.item_scores: Dict[int, float] = {}
        self.user_history: Dict[int, Set[int]] = {}

    def fit(self, train_df: pd.DataFrame) -> "PopularityRecommender":
        # Group user history to avoid recommending already consumed items
        self.user_history = (
            train_df.groupby("user_id")["item_id"]
            .apply(set)
            .to_dict()
        )

        # Rank items by weighted rating count: ratings >= threshold count higher
        positive_df = train_df[train_df["rating"] >= self.relevance_threshold]
        item_counts = positive_df["item_id"].value_counts()

        # Fallback to total counts if not enough positive ratings
        if len(item_counts) == 0:
            item_counts = train_df["item_id"].value_counts()

        self.ranked_item_ids = item_counts.index.tolist()
        max_count = float(item_counts.max()) if len(item_counts) > 0 else 1.0
        self.item_scores = {item: float(count) / max_count for item, count in item_counts.items()}
        return self

    def recommend(
        self,
        user_id: int,
        k: int = 10,
        exclude_seen: bool = True
    ) -> List[int]:
        """Returns top-K item IDs for a user, handling unknown users and seen items."""
        seen = self.user_history.get(user_id, set()) if exclude_seen else set()
        recommendations = []
        for item_id in self.ranked_item_ids:
            if item_id not in seen:
                recommendations.append(item_id)
            if len(recommendations) == k:
                break
        return recommendations