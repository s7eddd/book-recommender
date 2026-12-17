"""Tune on a validation split, evaluate on held-out ratings and to-read lists."""
import json
import time

import numpy as np
import pandas as pd
import yaml

from src.recsys.data import load, split_per_user, to_matrix
from src.recsys.metrics import evaluate
from src.recsys.models import ALS, EASE, ItemKNN, Popularity, top_k


def relevant_sets(df, users, liked=None):
    if liked is not None:
        df = df[df["rating"] >= liked]
    g = df.groupby("user_id")["book_id"].apply(lambda s: set(s - 1))
    return [g.get(u + 1, set()) for u in users]


def recommend(model, X_train, users, k, batch=2000):
    out = []
    for i in range(0, len(users), batch):
        u = users[i:i + batch]
        Xu = X_train[u]
        s = model.score(Xu, u) if isinstance(model, ALS) else model.score(Xu)
        out.append(top_k(s, Xu, k))
    return np.vstack(out)


def run_models(models, X_train, users, relevant, item_pop, k):
    rows, recs_all = [], {}
    for m in models:
        t0 = time.time()
        m.fit(X_train)
        recs = recommend(m, X_train, users, k)
        rows.append({"model": m.label, **evaluate(recs, relevant, item_pop, X_train.shape[1]),
                     "seconds": round(time.time() - t0, 1)})
        recs_all[m.label] = (m, recs)
        print(rows[-1])
    return pd.DataFrame(rows), recs_all


def labelled(m, label):
    m.label = label
    return m


def main():
    cfg = yaml.safe_load(open("config.yaml"))
    d, mc, k = cfg["data"], cfg["models"], cfg["k"]
    ratings, books, to_read = load(d["dir"], d["base_url"])
    n_users, n_items = ratings.user_id.max(), ratings.book_id.max()
    rng = np.random.default_rng(d["random_state"])
    print(f"{len(ratings):,} ratings, {n_users:,} users, {n_items:,} books")

    train, test = split_per_user(ratings, d["test_share"], d["random_state"])

    # 1. Tuning: split the training part again, never touching the test ratings
    fit_part, val_part = split_per_user(train, d["test_share"], d["random_state"] + 1)
    X_fit = to_matrix(fit_part, n_users, n_items)
    val_users = np.sort(rng.choice(n_users, size=5000, replace=False))
    val_rel = relevant_sets(val_part, val_users, d["liked_threshold"])
    pop_fit = np.asarray(X_fit.sum(axis=0)).ravel()
    tune_models = [labelled(EASE(l), f"EASE lambda={l}") for l in mc["ease_lambdas"]] + \
                  [labelled(ALS(f, mc["als_iterations"], mc["als_regularization"], mc["als_alpha"]),
                            f"ALS factors={f}") for f in mc["als_factors"]]
    tuning, _ = run_models(tune_models, X_fit, val_users, val_rel, pop_fit, k)
    tuning.round(4).to_csv("reports/tuning.csv", index=False)
    best_lam = mc["ease_lambdas"][int(tuning[tuning.model.str.startswith("EASE")][f"ndcg@{k}"].values.argmax())]
    best_f = mc["als_factors"][int(tuning[tuning.model.str.startswith("ALS")][f"ndcg@{k}"].values.argmax())]
    print("chosen:", best_lam, best_f)

    # 2. Final evaluation on the held-out test ratings
    X_train = to_matrix(train, n_users, n_items)
    item_pop = np.asarray(X_train.sum(axis=0)).ravel()
    users = np.sort(rng.choice(n_users, size=d["eval_users"], replace=False))
    test_rel = relevant_sets(test, users, d["liked_threshold"])
    models = [
        labelled(Popularity(), "Most popular"),
        labelled(ItemKNN(mc["item_knn_neighbours"]), "Item-kNN (cosine)"),
        labelled(ALS(best_f, mc["als_iterations"], mc["als_regularization"], mc["als_alpha"]),
                 "ALS matrix factorisation"),
        labelled(EASE(best_lam), "EASE"),
    ]
    results, fitted = run_models(models, X_train, users, test_rel, item_pop, k)
    results.round(4).to_csv("reports/model_comparison.csv", index=False)

    # 3. Second check: books users had on their to-read shelf (never used in training)
    rated = ratings.groupby("user_id")["book_id"].apply(set)
    tr = to_read.groupby("user_id")["book_id"].apply(set)
    tr_rel = [set(b - 1 for b in tr.get(u + 1, set()) - rated.get(u + 1, set())) for u in users]
    tr_rows = []
    for label, (m, recs) in fitted.items():
        ev = evaluate(recs, tr_rel, item_pop, n_items)
        tr_rows.append({"model": label, f"hit_rate@{k}": ev[f"hit_rate@{k}"],
                        f"precision@{k}": ev[f"precision@{k}"], "users": ev["users"]})
    to_read_res = pd.DataFrame(tr_rows).round(4)
    to_read_res.to_csv("reports/to_read_check.csv", index=False)
    print(to_read_res.to_string(index=False))

    # 4. Cold start: a brand new user who has rated only n books
    cold_rows = []
    cold_users = users[:3000]
    cold_rel = test_rel[:3000]
    for n in [1, 3, 5, 10]:
        rows_u, cols_u = [], []
        for i, u in enumerate(cold_users):
            items = X_train[u].indices
            pick = rng.choice(items, size=min(n, len(items)), replace=False)
            rows_u += [i] * len(pick)
            cols_u += list(pick)
        from scipy import sparse
        Xc = sparse.csr_matrix((np.ones(len(rows_u), dtype=np.float32), (rows_u, cols_u)),
                               shape=(len(cold_users), n_items))
        seen = X_train[cold_users]  # still never recommend books they rated
        for label in ["Most popular", "Item-kNN (cosine)", "EASE"]:
            m = fitted[label][0]
            recs = top_k(m.score(Xc), seen, k)
            ev = evaluate(recs, cold_rel, item_pop, n_items)
            cold_rows.append({"books_rated": n, "model": label, f"ndcg@{k}": ev[f"ndcg@{k}"],
                              f"hit_rate@{k}": ev[f"hit_rate@{k}"]})
    cold = pd.DataFrame(cold_rows).round(4)
    cold.to_csv("reports/cold_start.csv", index=False)
    print(cold.to_string(index=False))

    # 5. Example: what EASE recommends for one reader
    titles = books.set_index("book_id")["title"]
    ease = fitted["EASE"][0]
    u = int(users[7])
    liked = train[(train.user_id == u + 1) & (train.rating == 5)].book_id.head(6)
    recs = top_k(ease.score(X_train[[u]]), X_train[[u]], k)[0]
    example = {"user_id": u + 1, "loved": [titles[b] for b in liked],
               "recommended": [titles[i + 1] for i in recs]}
    json.dump(example, open("reports/example_user.json", "w"), indent=2, ensure_ascii=False)

    best = results.set_index("model")
    summary = {
        "ratings": int(len(ratings)), "users": int(n_users), "books": int(n_items),
        "eval_users": int(d["eval_users"]),
        "ease_lambda": best_lam, "als_factors": best_f,
        "test": results.set_index("model").drop(columns="seconds").round(4).to_dict(orient="index"),
        "ease_vs_popular_ndcg_lift": round(best.loc["EASE", f"ndcg@{k}"] / best.loc["Most popular", f"ndcg@{k}"], 2),
        "to_read_hit_rate": to_read_res.set_index("model")[f"hit_rate@{k}"].to_dict(),
    }
    json.dump(summary, open("reports/metrics.json", "w"), indent=2, default=float)
    print(json.dumps(summary, indent=2, default=float))


if __name__ == "__main__":
    main()
