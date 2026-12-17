"""Ranking metrics for top-k recommendation."""
import numpy as np


def evaluate(recs, relevant, item_pop, n_items):
    """recs: users x k item indices. relevant: list of sets of item indices."""
    k = recs.shape[1]
    disc = 1.0 / np.log2(np.arange(2, k + 2))
    prec, rec, ndcg, hit = [], [], [], []
    for r, rel in zip(recs, relevant):
        if not rel:
            continue
        hits = np.array([i in rel for i in r], dtype=float)
        prec.append(hits.sum() / k)
        rec.append(hits.sum() / min(len(rel), k))
        ideal = disc[: min(len(rel), k)].sum()
        ndcg.append((hits * disc).sum() / ideal)
        hit.append(float(hits.any()))
    pop_rank = item_pop.argsort()[::-1].argsort()  # 0 = most popular
    return {
        f"precision@{k}": float(np.mean(prec)),
        f"recall@{k}": float(np.mean(rec)),
        f"ndcg@{k}": float(np.mean(ndcg)),
        f"hit_rate@{k}": float(np.mean(hit)),
        "catalog_coverage": float(len(np.unique(recs)) / n_items),
        "median_popularity_rank": float(np.median(pop_rank[recs])),
        "users": len(prec),
    }
