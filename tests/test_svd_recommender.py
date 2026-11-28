"""Unit tests for SVDRecommender in 01-linear-algebra/examples/svd_recommender.py.

Run from the repo root with:  pytest tests/ -v
"""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location(
    "svd_recommender", ROOT / "01-linear-algebra" / "examples" / "svd_recommender.py"
)
svd = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(svd)


@pytest.fixture
def data():
    return svd.create_demo_data()


def test_demo_data_shape(data):
    ratings, users, movies = data
    assert ratings.shape == (len(users), len(movies))
    assert ratings.min() >= 0 and ratings.max() <= 5


def test_fit_returns_self_and_truncates_factors(data):
    ratings, _, _ = data
    model = svd.SVDRecommender(n_factors=3)
    assert model.fit(ratings) is model
    assert model.U.shape == (5, 3)
    assert model.s.shape == (3,)
    assert model.Vt.shape == (3, 10)


def test_singular_values_sorted_descending(data):
    model = svd.SVDRecommender(n_factors=4).fit(data[0])
    assert np.all(np.diff(model.s) <= 0)


def test_user_mean_ignores_unrated_entries(data):
    ratings, _, _ = data
    model = svd.SVDRecommender(n_factors=3).fit(ratings)
    for i, row in enumerate(ratings):
        assert model.user_mean[i] == pytest.approx(row[row > 0].mean())


def test_all_unrated_user_has_zero_mean():
    ratings = np.array([[5.0, 3.0, 1.0], [0.0, 0.0, 0.0], [4.0, 4.0, 2.0]])
    model = svd.SVDRecommender(n_factors=2).fit(ratings)
    assert model.user_mean[1] == 0.0


def test_predictions_clipped_to_valid_range(data):
    ratings, _, _ = data
    model = svd.SVDRecommender(n_factors=3).fit(ratings)
    preds = [model.predict(u, i) for u in range(5) for i in range(10)]
    assert min(preds) >= 1 and max(preds) <= 5


def test_full_rank_reconstructs_observed_ratings(data):
    ratings, _, _ = data
    model = svd.SVDRecommender(n_factors=5).fit(ratings)  # full rank (5 users)
    # Bob's rated entries are reproduced when no factors are dropped.
    for item in np.flatnonzero(ratings[1] > 0):
        assert model.predict(1, item) == pytest.approx(ratings[1, item], abs=1e-6)


def test_recommend_excludes_rated_and_respects_n(data):
    ratings, _, _ = data
    model = svd.SVDRecommender(n_factors=3).fit(ratings)
    rated = ratings[1] > 0
    unrated = np.flatnonzero(~rated)
    recs = model.recommend(1, n=len(unrated), exclude_rated=rated)
    assert len(recs) == len(unrated)
    assert set(recs) == set(unrated)


def test_recommend_ranks_excluded_items_last(data):
    ratings, _, _ = data
    model = svd.SVDRecommender(n_factors=3).fit(ratings)
    rated = ratings[2] > 0  # Charlie has exactly one unrated item
    recs = model.recommend(2, n=3, exclude_rated=rated)
    assert len(recs) == 3
    assert not rated[recs[0]]  # the single unrated item comes first


def test_recommend_sorted_best_first(data):
    ratings, _, _ = data
    model = svd.SVDRecommender(n_factors=3).fit(ratings)
    recs = model.recommend(0, n=10)
    scores = [model.user_mean[0] + model.U[0] @ np.diag(model.s) @ model.Vt[:, i]
              for i in recs]
    assert scores == sorted(scores, reverse=True)
