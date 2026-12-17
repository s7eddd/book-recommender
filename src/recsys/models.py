"""Recommenders. All take a users x items csr matrix and score items."""
import numpy as np
from scipy import sparse


class Popularity:
    name = "Most popular"

    def fit(self, X):
        self.pop = np.asarray(X.sum(axis=0)).ravel().astype(np.float32)
        return self

    def score(self, X_users):
        return np.tile(self.pop, (X_users.shape[0], 1))


class ItemKNN:
    """Cosine similarity between books, keeping the top neighbours of each."""
    name = "Item-kNN"

    def __init__(self, neighbours=100):
        self.k = neighbours

    def fit(self, X):
        G = (X.T @ X).toarray().astype(np.float32)
        norms = np.sqrt(np.diag(G)) + 1e-6
        S = G / norms[:, None] / norms[None, :]
        np.fill_diagonal(S, 0.0)
        drop = np.argpartition(-S, self.k, axis=0)[self.k:, :]
        np.put_along_axis(S, drop, 0.0, axis=0)
        self.S = S
        return self

    def score(self, X_users):
        return np.asarray(X_users @ self.S)


class EASE:
    """Embarrassingly Shallow Autoencoder (Steck, 2019): a closed-form
    item-item model, B = I - P / diag(P) with P = (X'X + lambda I)^-1."""
    name = "EASE"

    def __init__(self, lam=500.0):
        self.lam = lam

    def fit(self, X):
        G = (X.T @ X).toarray().astype(np.float64)
        G[np.diag_indices_from(G)] += self.lam
        P = np.linalg.inv(G)
        B = P / (-np.diag(P))
        np.fill_diagonal(B, 0.0)
        self.B = B.astype(np.float32)
        return self

    def score(self, X_users):
        return np.asarray(X_users @ self.B)


class ALS:
    """Implicit-feedback matrix factorisation (Hu, Koren & Volinsky)."""
    name = "ALS matrix factorisation"

    def __init__(self, factors=128, iterations=15, regularization=0.05, alpha=10, seed=42):
        self.kw = dict(factors=factors, iterations=iterations, regularization=regularization,
                       alpha=alpha, random_state=seed)

    def fit(self, X):
        from implicit.cpu.als import AlternatingLeastSquares
        self.model = AlternatingLeastSquares(**self.kw)
        self.model.fit(sparse.csr_matrix(X), show_progress=False)
        return self

    def score(self, X_users, user_rows):
        U = self.model.user_factors[user_rows]
        return np.asarray(U @ self.model.item_factors.T)


def top_k(scores, X_seen, k=10):
    """Best k items per user, never recommending something already rated."""
    s = scores.copy()
    seen = X_seen.tocoo()
    s[seen.row, seen.col] = -np.inf
    idx = np.argpartition(-s, k, axis=1)[:, :k]
    order = np.take_along_axis(s, idx, axis=1).argsort(axis=1)[:, ::-1]
    return np.take_along_axis(idx, order, axis=1)
