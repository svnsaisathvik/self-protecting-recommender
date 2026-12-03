"""Unit tests for the item-kNN model, on a tiny dataset with known answers.

Taste groups:  movies 10 & 20 are loved by the same users,
               movies 30 & 40 are loved by a different group.
"""
import numpy as np
import pytest

from model import ItemKNNModel

MOVIES = {m: (f"Movie {m}", "Drama|Comedy") for m in (10, 20, 30, 40, 50)}
RATINGS = [
    (1, 10, 5), (1, 20, 5), (1, 30, 1),
    (2, 10, 5), (2, 20, 4), (2, 30, 2),
    (3, 10, 4), (3, 20, 5), (3, 40, 1),
    (4, 30, 5), (4, 40, 5), (4, 10, 1),
    (5, 30, 4), (5, 40, 5), (5, 20, 2),
    (6, 10, 5), (6, 30, 1),             # loves 10, dislikes 30 -> should get 20
    (7, 50, 3), (7, 40, 4),
]


@pytest.fixture(scope="module")
def tiny():
    return ItemKNNModel.fit(RATINGS, MOVIES, min_ratings=1, k=3)


def test_similar_movie_is_recommended_first(tiny):
    recs, cold = tiny.recommend(6, n=3)
    assert cold is False
    assert recs[0]["movie_id"] == 20


def test_never_recommends_already_rated_movies(tiny):
    for user in range(1, 8):
        recs, _ = tiny.recommend(user, n=5)
        rated = {m for u, m, _ in RATINGS if u == user}
        assert rated.isdisjoint(r["movie_id"] for r in recs)


def test_unknown_user_gets_popular_movies(tiny):
    recs, cold = tiny.recommend(999, n=3)
    assert cold is True
    assert len(recs) == 3
    assert all("score" not in r for r in recs)


def test_respects_n(tiny):
    assert len(tiny.popular_movies(2)) == 2


def test_movies_below_min_ratings_are_dropped():
    model = ItemKNNModel.fit(RATINGS, MOVIES, min_ratings=3)
    assert 50 not in model.item_ids.tolist()   # movie 50 has only 1 rating


def test_keeps_only_top_k_neighbours():
    model = ItemKNNModel.fit(RATINGS, MOVIES, min_ratings=1, k=1)
    assert ((model.sim > 0).sum(axis=1) <= 1).all()


def test_similarity_has_no_self_links(tiny):
    assert np.all(np.diag(tiny.sim) == 0)


def test_save_and_load_roundtrip(tiny, tmp_path):
    path = tmp_path / "model.npz"
    tiny.save(path)
    loaded = ItemKNNModel.load(path)
    assert loaded.recommend(6, 3) == tiny.recommend(6, 3)
    assert loaded.liked_by(1) == tiny.liked_by(1)


def test_liked_by_is_sorted_by_rating(tiny):
    ratings = [m["rating"] for m in tiny.liked_by(1, n=3)]
    assert ratings == sorted(ratings, reverse=True)


def test_empty_ratings_rejected():
    with pytest.raises(ValueError):
        ItemKNNModel.fit([], MOVIES)
