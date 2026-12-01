import numpy as np
from typing import List, Set, Dict


def recall_at_k(recommended: List[int], actual: Set[int], k: int) -> float:
    """Computes the proportion of held-out relevant items retrieved in top-K."""
    if not actual:
        return 0.0
    rec_k = recommended[:k]
    hits = len(set(rec_k) & actual)
    return hits / len(actual)


def precision_at_k(recommended: List[int], actual: Set[int], k: int) -> float:
    """Computes the fraction of top-K recommendations that are relevant."""
    if k == 0:
        return 0.0
    rec_k = recommended[:k]
    hits = len(set(rec_k) & actual)
    return hits / float(k)


def ndcg_at_k(recommended: List[int], actual: Set[int], k: int) -> float:
    """Computes Normalized Discounted Cumulative Gain at rank K."""
    if not actual:
        return 0.0
    rec_k = recommended[:k]
    dcg = 0.0
    for idx, item in enumerate(rec_k):
        if item in actual:
            dcg += 1.0 / np.log2(idx + 2)  # idx 0 -> log2(2) = 1.0

    # Ideal DCG: best possible score where all top items are relevant
    ideal_hits = min(len(actual), k)
    idcg = sum(1.0 / np.log2(idx + 2) for idx in range(ideal_hits))
    return dcg / idcg if idcg > 0 else 0.0


def catalog_coverage(all_recommendations: List[List[int]], total_items_count: int) -> float:
    """Computes the fraction of unique items in the catalog recommended across all users."""
    if total_items_count == 0:
        return 0.0
    unique_recommended = set(item for sublist in all_recommendations for item in sublist)
    return len(unique_recommended) / float(total_items_count)


def evaluate_recommendations(
    predictions: Dict[int, List[int]],
    ground_truth: Dict[int, Set[int]],
    total_items_count: int,
    k_list: List[int] = [5, 10, 20]
) -> Dict[str, float]:
    """Computes aggregated evaluation metrics over all test/val users."""
    metrics = {}
    users = list(ground_truth.keys())
    if not users:
        return metrics

    for k in k_list:
        recalls, precisions, ndcgs = [], [], []
        rec_lists = []
        for u in users:
            rec_items = predictions.get(u, [])
            actual_items = ground_truth[u]
            recalls.append(recall_at_k(rec_items, actual_items, k))
            precisions.append(precision_at_k(rec_items, actual_items, k))
            ndcgs.append(ndcg_at_k(rec_items, actual_items, k))
            rec_lists.append(rec_items[:k])

        metrics[f"recall@{k}"] = float(np.mean(recalls))
        metrics[f"precision@{k}"] = float(np.mean(precisions))
        metrics[f"ndcg@{k}"] = float(np.mean(ndcgs))
        metrics[f"coverage@{k}"] = catalog_coverage(rec_lists, total_items_count)

    return metrics