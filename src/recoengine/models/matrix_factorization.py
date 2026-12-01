from typing import List, Dict, Set, Tuple
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD

from recoengine.models.popularity import PopularityRecommender


class MatrixFactorizationRecommender:
    """Collaborative filtering candidate generator using Truncated SVD on sparse interactions."""

    def __init__(self, n_factors: int = 32, random_state: int = 42):
        self.n_factors = n_factors
        self.random_state = random_state
        self.svd = TruncatedSVD(n_components=n_factors, random_state=random_state)
        
        self.user_to_idx: Dict[int, int] = {}
        self.idx_to_user: Dict[int, int] = {}
        self.item_to_idx: Dict[int, int] = {}
        self.idx_to_item: Dict[int, int] = {}

        self.user_factors: np.ndarray = np.array([])
        self.item_factors: np.ndarray = np.array([])
        
        self.user_history: Dict[int, Set[int]] = {}
        self.fallback_model = PopularityRecommender()

    def fit(self, train_df: pd.DataFrame) -> "MatrixFactorizationRecommender":
        # Fit popularity baseline as fallback for unknown users
        self.fallback_model.fit(train_df)

        self.user_history = (
            train_df.groupby("user_id")["item_id"]
            .apply(set)
            .to_dict()
        )

        unique_users = train_df["user_id"].unique()
        unique_items = train_df["item_id"].unique()

        self.user_to_idx = {uid: idx for idx, uid in enumerate(unique_users)}
        self.idx_to_user = {idx: uid for uid, idx in self.user_to_idx.items()}
        self.item_to_idx = {iid: idx for idx, iid in enumerate(unique_items)}
        self.idx_to_item = {idx: iid for iid, idx in self.item_to_idx.items()}

        rows = train_df["user_id"].map(self.user_to_idx).values
        cols = train_df["item_id"].map(self.item_to_idx).values
        data = train_df["rating"].values

        n_users = len(unique_users)
        n_items = len(unique_items)

        # Build sparse matrix: shape (n_users, n_items)
        interaction_matrix = csr_matrix((data, (rows, cols)), shape=(n_users, n_items))

        # SVD decomposes R ~ U * Sigma * V^T
        self.user_factors = self.svd.fit_transform(interaction_matrix)  # (n_users, n_factors)
        self.item_factors = self.svd.components_.T                     # (n_items, n_factors)

        return self

    def recommend(
        self,
        user_id: int,
        k: int = 10,
        exclude_seen: bool = True
    ) -> List[int]:
        """Generates top-K recommendations for a user. Uses popularity fallback if user is unknown."""
        if user_id not in self.user_to_idx:
            return self.fallback_model.recommend(user_id=user_id, k=k, exclude_seen=exclude_seen)

        u_idx = self.user_to_idx[user_id]
        u_vector = self.user_factors[u_idx]

        # Dot product against all item latent vectors
        scores = np.dot(self.item_factors, u_vector)

        seen_items = self.user_history.get(user_id, set()) if exclude_seen else set()

        # Sort item indices descending by score
        top_indices = np.argsort(-scores)

        recommendations = []
        for idx in top_indices:
            item_id = self.idx_to_item[idx]
            if item_id not in seen_items:
                recommendations.append(item_id)
            if len(recommendations) == k:
                break

        return recommendations

    def get_candidate_scores(self, user_id: int, item_ids: List[int]) -> Dict[int, float]:
        """Returns personalized model scores for a list of candidate items."""
        if user_id not in self.user_to_idx:
            return {iid: self.fallback_model.item_scores.get(iid, 0.0) for iid in item_ids}

        u_idx = self.user_to_idx[user_id]
        u_vector = self.user_factors[u_idx]

        scores = {}
        for item_id in item_ids:
            if item_id in self.item_to_idx:
                i_idx = self.item_to_idx[item_id]
                score = float(np.dot(self.item_factors[i_idx], u_vector))
            else:
                score = 0.0
            scores[item_id] = score
        return scores