"""Item-based k-nearest-neighbour recommender.

Training (fit, runs once at image build time):
    ratings -> user x movie matrix -> subtract each user's mean rating
    -> cosine similarity between movies ("adjusted cosine")
    -> keep each movie's top-K neighbours -> save to model.npz

Serving (recommend, runs on every request):
    score(movie) = sum over the user's rated movies j of
                   similarity(movie, j) * (rating_j - user's mean rating)
    drop movies the user has already rated, return the top N.
    Unknown users get the most popular movies (cold start).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

# Weighted-rating prior used for the popularity list (IMDb top-250 style):
# a movie needs about this many ratings before its own average dominates.
POPULARITY_PRIOR_COUNT = 20


@dataclass
class ItemKNNModel:
    item_ids: np.ndarray       # [I]   MovieLens movieId for each column
    titles: np.ndarray         # [I]   movie titles
    genres: np.ndarray         # [I]   "Adventure|Comedy|..."
    sim: np.ndarray            # [I,I] float32, top-K neighbour similarities, 0 elsewhere
    user_ids: np.ndarray       # [U]   MovieLens userId for each user row
    user_indptr: np.ndarray    # [U+1] CSR pointers into user_items / user_ratings
    user_items: np.ndarray     # [nnz] item index of each rating
    user_ratings: np.ndarray   # [nnz] rating value
    popular: np.ndarray        # [I]   item indices, most popular first

    def __post_init__(self) -> None:
        self._user_row = {int(u): i for i, u in enumerate(self.user_ids)}

    # ------------------------------------------------------------------ training
    @classmethod
    def fit(
        cls,
        ratings: Iterable[tuple[int, int, float]],
        movies: dict[int, tuple[str, str]],
        min_ratings: int = 10,
        k: int = 50,
    ) -> "ItemKNNModel":
        """Build the model from (user_id, movie_id, rating) triples.

        movies maps movie_id -> (title, genres).
        """
        rows = np.array(list(ratings), dtype=np.float64)
        if rows.size == 0:
            raise ValueError("no ratings given")
        users, items, values = rows[:, 0].astype(np.int64), rows[:, 1].astype(np.int64), rows[:, 2]

        # 1. keep movies with enough ratings (and that we have titles for)
        movie_ids, counts = np.unique(items, return_counts=True)
        keep = movie_ids[(counts >= min_ratings) & np.isin(movie_ids, list(movies))]
        if keep.size == 0:
            raise ValueError("no movie has enough ratings; lower min_ratings")
        mask = np.isin(items, keep)
        users, items, values = users[mask], items[mask], values[mask]

        item_ids = np.sort(keep)
        user_ids = np.unique(users)
        item_col = np.searchsorted(item_ids, items)
        user_row = np.searchsorted(user_ids, users)
        n_users, n_items = user_ids.size, item_ids.size

        # 2. dense user x item matrix, mean-centred per user (0 = not rated)
        rated = np.zeros((n_users, n_items), dtype=bool)
        rated[user_row, item_col] = True
        matrix = np.zeros((n_users, n_items), dtype=np.float64)
        matrix[user_row, item_col] = values
        user_mean = matrix.sum(axis=1) / np.maximum(rated.sum(axis=1), 1)
        centred = np.where(rated, matrix - user_mean[:, None], 0.0)

        # 3. adjusted-cosine similarity between movies
        norms = np.linalg.norm(centred, axis=0)
        norms[norms == 0] = 1.0
        sim = (centred.T @ centred) / np.outer(norms, norms)
        np.fill_diagonal(sim, 0.0)
        sim = np.clip(sim, 0.0, None)  # keep only positive "audience overlap"

        # 4. keep each movie's top-K neighbours
        if k < n_items - 1:
            cutoff = np.argpartition(sim, -k, axis=1)[:, :-k]
            np.put_along_axis(sim, cutoff, 0.0, axis=1)

        # 5. popularity ranking for cold-start users (weighted rating)
        item_count = rated.sum(axis=0)
        item_mean = matrix.sum(axis=0) / np.maximum(item_count, 1)
        global_mean = values.mean()
        c = POPULARITY_PRIOR_COUNT
        weighted = (item_count * item_mean + c * global_mean) / (item_count + c)
        popular = np.lexsort((-item_count, -weighted)).astype(np.int32)

        # 6. user histories in compressed (CSR) form
        order = np.lexsort((item_col, user_row))
        user_items = item_col[order].astype(np.int32)
        user_ratings = values[order].astype(np.float32)
        user_indptr = np.concatenate(([0], np.cumsum(np.bincount(user_row, minlength=n_users)))).astype(np.int64)

        return cls(
            item_ids=item_ids.astype(np.int32),
            titles=np.array([movies[int(m)][0] for m in item_ids]),
            genres=np.array([movies[int(m)][1] for m in item_ids]),
            sim=sim.astype(np.float32),
            user_ids=user_ids.astype(np.int32),
            user_indptr=user_indptr,
            user_items=user_items,
            user_ratings=user_ratings,
            popular=popular,
        )

    # ------------------------------------------------------------- persistence
    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            item_ids=self.item_ids, titles=self.titles, genres=self.genres, sim=self.sim,
            user_ids=self.user_ids, user_indptr=self.user_indptr, user_items=self.user_items,
            user_ratings=self.user_ratings, popular=self.popular,
        )

    @classmethod
    def load(cls, path: Path) -> "ItemKNNModel":
        with np.load(path, allow_pickle=False) as f:  # no pickle: loading cannot run code
            return cls(**{name: f[name] for name in f.files})

    # ----------------------------------------------------------------- serving
    @property
    def n_items(self) -> int:
        return int(self.item_ids.size)

    @property
    def n_users(self) -> int:
        return int(self.user_ids.size)

    def has_user(self, user_id: int) -> bool:
        return int(user_id) in self._user_row

    def _history(self, user_id: int) -> tuple[np.ndarray, np.ndarray]:
        row = self._user_row[int(user_id)]
        lo, hi = self.user_indptr[row], self.user_indptr[row + 1]
        return self.user_items[lo:hi], self.user_ratings[lo:hi]

    def _movie(self, idx: int, score: float | None = None) -> dict:
        out = {
            "movie_id": int(self.item_ids[idx]),
            "title": str(self.titles[idx]),
            "genres": str(self.genres[idx]).split("|"),
        }
        if score is not None:
            out["score"] = round(float(score), 4)
        return out

    def popular_movies(self, n: int, exclude: np.ndarray | None = None) -> list[dict]:
        order = self.popular
        if exclude is not None and exclude.size:
            order = order[~np.isin(order, exclude)]
        return [self._movie(int(i)) for i in order[:n]]

    def recommend(self, user_id: int, n: int = 10) -> tuple[list[dict], bool]:
        """Return (movies, cold_start). cold_start=True means popularity fallback."""
        if not self.has_user(user_id):
            return self.popular_movies(n), True

        items, ratings = self._history(user_id)
        weights = np.zeros(self.n_items, dtype=np.float32)
        weights[items] = ratings - ratings.mean()   # liked > 0, disliked < 0

        scores = self.sim @ weights                 # one full matrix-vector product (CPU work)
        scores[items] = -np.inf                     # never recommend what they've seen

        top = np.argpartition(-scores, min(n, self.n_items - 1))[:n]
        top = top[np.argsort(-scores[top])]
        top = top[scores[top] > 0]
        if top.size == 0:                           # nothing similar enough: fall back
            return self.popular_movies(n, exclude=items), True
        return [self._movie(int(i), scores[i]) for i in top], False

    def liked_by(self, user_id: int, n: int = 5) -> list[dict]:
        """The user's highest-rated movies (shown on the page as 'because you liked')."""
        if not self.has_user(user_id):
            return []
        items, ratings = self._history(user_id)
        order = np.argsort(-ratings, kind="stable")[:n]
        return [{**self._movie(int(items[i])), "rating": float(ratings[i])} for i in order]

    def sample_users(self, n: int = 30) -> list[dict]:
        """Users with the most ratings, for the page's dropdown."""
        counts = np.diff(self.user_indptr)
        order = np.argsort(-counts, kind="stable")[:n]
        return [{"user_id": int(self.user_ids[i]), "ratings": int(counts[i])} for i in sorted(order, key=lambda i: self.user_ids[i])]
