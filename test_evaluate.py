"""
Tests for evaluate.py
"""
import pandas as pd
import pytest

from build_fighter_db import SRC
from evaluate import difference_interval, fight_scores, predict_fights, select_test_fights
from predictor import UfcPredictor


@pytest.fixture(scope="module")
def fights():
    df = pd.read_csv(SRC, parse_dates=["date"], low_memory=False)
    return select_test_fights(df)


def test_split_is_the_one_from_the_notebook(fights):
    assert len(fights) == 1434
    assert fights["Winner"].isin(["Red", "Blue"]).all()
    # the first rows of X_test in modelFinal.ipynb
    assert list(fights.index[:5]) == [3392, 341, 2746, 6127, 5564]


def test_probabilities_follow_the_corners(fights):
    """Swapping the corners of every fight must mirror the probabilities."""
    sample = fights.head(5)
    swapped = sample.rename(columns=lambda c: {"R_": "B_", "B_": "R_"}.get(c[:2], c[:2]) + c[2:])
    predictor = UfcPredictor()
    p = predict_fights(predictor, sample)["p_blue"]
    p_swapped = predict_fights(predictor, swapped)["p_blue"]
    assert p.to_numpy() == pytest.approx(1 - p_swapped.to_numpy())


def test_scores_reward_the_actual_winner():
    predictions = pd.DataFrame({"blue_won": [1, 1, 0], "p_blue": [0.8, 0.4, 0.2]})
    scores = fight_scores(predictions)
    assert list(scores["accuracy"]) == [1, 0, 1]
    assert scores["log loss"][0] == pytest.approx(scores["log loss"][2])
    assert scores["log loss"][1] > scores["log loss"][0]


def test_difference_interval():
    before = pd.Series([0.0, 1.0] * 50)
    assert difference_interval(before, before) == (0, 0, 0)
    assert difference_interval(before, before + 0.5) == pytest.approx((0.5, 0.5, 0.5))
