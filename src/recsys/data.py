"""Load goodbooks-10k and build train / test interaction matrices."""
import os
import urllib.request

import numpy as np
import pandas as pd
from scipy import sparse


def load(data_dir, base_url):
    os.makedirs(data_dir, exist_ok=True)
    out = {}
    for name in ["ratings", "books", "to_read"]:
        path = os.path.join(data_dir, f"{name}.csv")
        if not os.path.exists(path):
            urllib.request.urlretrieve(base_url + f"{name}.csv", path)
        out[name] = pd.read_csv(path)
    return out["ratings"], out["books"], out["to_read"]


def split_per_user(ratings, test_share=0.2, random_state=42):
    """Hold out a random share of every user's ratings (no timestamps exist)."""
    rng = np.random.default_rng(random_state)
    r = ratings.sample(frac=1.0, random_state=random_state).reset_index(drop=True)
    r["rank"] = r.groupby("user_id").cumcount()
    r["n"] = r.groupby("user_id")["book_id"].transform("size")
    is_test = r["rank"] < np.floor(r["n"] * test_share)
    cols = ["user_id", "book_id", "rating"]
    return r.loc[~is_test, cols].reset_index(drop=True), r.loc[is_test, cols].reset_index(drop=True)


def to_matrix(df, n_users, n_items):
    """Users x items binary matrix. Ids in goodbooks start at 1."""
    return sparse.csr_matrix(
        (np.ones(len(df), dtype=np.float32), (df["user_id"] - 1, df["book_id"] - 1)),
        shape=(n_users, n_items))
