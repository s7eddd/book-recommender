import numpy as np
import pandas as pd
from scipy import sparse

from src.recsys.data import split_per_user, to_matrix
from src.recsys.metrics import evaluate
from src.recsys.models import EASE, ItemKNN, Popularity, top_k

# 4 users, 4 books. Books 0 and 1 are always read together, as are 2 and 3.
X = sparse.csr_matrix(np.array([
    [1, 1, 0, 0],
    [1, 1, 0, 0],
    [0, 0, 1, 1],
    [1, 0, 0, 0],
], dtype=np.float32))


def test_split_keeps_every_user_and_holds_out_20_percent():
    r = pd.DataFrame({"user_id": np.repeat([1, 2], 10), "book_id": np.tile(np.arange(1, 11), 2),
                      "rating": 4})
    train, test = split_per_user(r, 0.2)
    assert test.groupby("user_id").size().tolist() == [2, 2]
    assert len(pd.merge(train, test, on=["user_id", "book_id"])) == 0


def test_to_matrix_shifts_ids_to_zero_based():
    df = pd.DataFrame({"user_id": [1, 2], "book_id": [3, 1]})
    m = to_matrix(df, 2, 3).toarray()
    assert m[0, 2] == 1 and m[1, 0] == 1 and m.sum() == 2


def test_top_k_never_recommends_seen_items():
    scores = np.array([[9.0, 8.0, 1.0, 0.5]])
    recs = top_k(scores, sparse.csr_matrix([[1, 0, 0, 0]]), k=2)
    assert recs.tolist() == [[1, 2]]


def test_item_models_learn_co_reading():
    # user 3 has only read book 0, so book 1 should come first
    for model in [ItemKNN(neighbours=2), EASE(lam=0.5)]:
        model.fit(X)
        recs = top_k(model.score(X[[3]]), X[[3]], k=1)
        assert recs[0, 0] == 1, model.name


def test_popularity_ranks_by_count():
    p = Popularity().fit(X)
    assert p.pop.tolist() == [3, 2, 1, 1]


def test_metrics_on_a_perfect_and_an_empty_list():
    recs = np.array([[0, 1], [2, 3]])
    rel = [{0, 1}, {9}]
    m = evaluate(recs, rel, np.array([4, 3, 2, 1, 0, 0, 0, 0, 0, 0]), 10)
    assert m["precision@2"] == 0.5 and m["hit_rate@2"] == 0.5 and m["ndcg@2"] == 0.5
    assert m["catalog_coverage"] == 0.4
