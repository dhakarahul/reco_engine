import pytest
from recoengine.evaluation.metrics import (
    recall_at_k,
    precision_at_k,
    ndcg_at_k,
    catalog_coverage,
)


def test_recall_at_k():
    actual = {10, 20, 30}
    recommended = [10, 99, 20, 88, 77]

    # Hits in top 3: {10, 20} -> 2 / 3
    assert pytest.approx(recall_at_k(recommended, actual, k=3), 0.001) == 2.0 / 3.0
    # Hits in top 1: {10} -> 1 / 3
    assert pytest.approx(recall_at_k(recommended, actual, k=1), 0.001) == 1.0 / 3.0
    # Empty actual set edge case
    assert recall_at_k(recommended, set(), k=5) == 0.0


def test_precision_at_k():
    actual = {10, 20}
    recommended = [10, 99, 20, 88, 77]

    # Hits in top 2: {10} -> 1 / 2
    assert pytest.approx(precision_at_k(recommended, actual, k=2), 0.001) == 0.5
    # Hits in top 5: {10, 20} -> 2 / 5
    assert pytest.approx(precision_at_k(recommended, actual, k=5), 0.001) == 0.4
    # Zero k edge case
    assert precision_at_k(recommended, actual, k=0) == 0.0


def test_ndcg_at_k_perfect_ranking():
    actual = {1, 2, 3}
    recommended = [1, 2, 3, 4, 5]
    # Perfect ranking at k=3 must yield NDCG = 1.0
    assert pytest.approx(ndcg_at_k(recommended, actual, k=3), 0.0001) == 1.0


def test_ndcg_at_k_discounting():
    actual = {1}
    rec_rank1 = [1, 2, 3]
    rec_rank2 = [2, 1, 3]

    score_rank1 = ndcg_at_k(rec_rank1, actual, k=3)
    score_rank2 = ndcg_at_k(rec_rank2, actual, k=3)

    assert score_rank1 > score_rank2
    assert pytest.approx(score_rank1, 0.0001) == 1.0

    
def test_catalog_coverage():
    recommendations = [[1, 2], [2, 3], [1, 4]]
    total_catalog_size = 10
    # Unique recommended: {1, 2, 3, 4} -> 4 / 10 = 0.4
    assert pytest.approx(catalog_coverage(recommendations, total_catalog_size), 0.001) == 0.4
    assert catalog_coverage([], total_catalog_size) == 0.0