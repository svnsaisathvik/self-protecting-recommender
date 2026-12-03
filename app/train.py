"""Train the item-kNN model from MovieLens CSVs and save it.

Run once at Docker build time (see Dockerfile), or locally:
    python train.py
"""
import csv
import time
from pathlib import Path

import config
from model import ItemKNNModel


def read_movies(path: Path) -> dict[int, tuple[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return {int(r["movieId"]): (r["title"], r["genres"]) for r in csv.DictReader(f)}


def read_ratings(path: Path):
    with path.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            yield int(r["userId"]), int(r["movieId"]), float(r["rating"])


def main() -> None:
    start = time.perf_counter()
    movies = read_movies(config.DATA_DIR / "movies.csv")
    model = ItemKNNModel.fit(
        read_ratings(config.DATA_DIR / "ratings.csv"),
        movies,
        min_ratings=config.MIN_RATINGS_PER_MOVIE,
        k=config.NEIGHBOURS_K,
    )
    model.save(config.MODEL_PATH)
    size_mb = config.MODEL_PATH.stat().st_size / 1e6
    print(
        f"trained item-kNN: {model.n_users} users, {model.n_items} movies "
        f"(min {config.MIN_RATINGS_PER_MOVIE} ratings, k={config.NEIGHBOURS_K}) "
        f"-> {config.MODEL_PATH} ({size_mb:.1f} MB) in {time.perf_counter() - start:.1f}s"
    )


if __name__ == "__main__":
    main()
