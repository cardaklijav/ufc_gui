"""
Unit + integration tests for predictor.py

"""
import math
import pandas as pd
import pytest
from build_fighter_db import latest_records
from predictor import UfcPredictor, WEIGHT_CLASSES, STANCES, WEIGHT_ORDER


# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------

def make_fighter(**overrides):
    """A minimal, complete fighter dict with sane defaults, so each test
    only has to specify the fields it actually cares about."""
    base = {
        "name": "Test Fighter",
        "weight_class": "Lightweight",
        "gender": "MALE",
        "stance": "Orthodox",
        "height_cms": 180.0,
        "reach_cms": 183.0,
        "age": 30.0,
        "current_win_streak": 0.0,
        "current_lose_streak": 0.0,
        "longest_win_streak": 0.0,
        "losses": 0.0,
        "wins": 0.0,
        "draw": 0.0,
        "total_rounds_fought": 0.0,
        "total_title_bouts": 0.0,
        "win_by_ko_tko": 0.0,
        "win_by_submission": 0.0,
        "win_by_dec_majority": 0.0,
        "win_by_dec_split": 0.0,
        "win_by_dec_unanimous": 0.0,
        "win_by_tko_doctor": 0.0,
        "avg_sig_str_landed": 3.0,
        "avg_sig_str_pct": 0.45,
        "avg_sub_att": 0.5,
        "avg_td_landed": 1.0,
        "avg_td_pct": 0.35,
        "match_weightclass_rank": None,
        "p4p_rank": None,
    }
    base.update(overrides)
    return base


@pytest.fixture(scope="session")
def bare_predictor():
    """A UfcPredictor with only feature_cols/imputed_cols populated - no
    model/imputer/fighter DB loaded from disk. Enough to unit test
    build_feature_row in isolation."""
    p = UfcPredictor.__new__(UfcPredictor)  # skip __init__ (no file loading)
    p.feature_cols = [
        "title_bout", "gender", "no_of_rounds",
        "lose_streak_dif", "win_streak_dif", "longest_win_streak_dif",
        "loss_dif", "total_round_dif", "total_title_bout_dif",
        "ko_dif", "sub_dif", "height_dif", "reach_dif", "age_dif",
        "sig_str_dif", "avg_sub_att_dif", "avg_td_dif",
        *[f"weight_class_{wc}" for wc in WEIGHT_CLASSES if wc != "Bantamweight"],
        *[f"R_Stance_{s}" for s in STANCES if s != "Open Stance"],
        *[f"B_Stance_{s}" for s in STANCES if s != "Open Stance"],
        "draw_dif", "sig_str_pct_dif", "td_pct_dif",
        "dec_majority_dif", "dec_split_dif", "dec_unanimous_dif",
        "tko_doctor_dif", "rank_dif", "R_is_p4p_ranked", "B_is_p4p_ranked",
        "p4p_ranked_dif",
    ]
    return p


@pytest.fixture(scope="session")
def predictor():
    """The real thing - loads your actual model/data files. Skips with a
    clear message if they're not present (e.g. running tests before
    build_fighter_db.py)."""
    try:
        return UfcPredictor()
    except FileNotFoundError as e:
        pytest.skip(f"Model/data files not found, skipping integration tests: {e}")


# ---------------------------------------------------------------------------
# Unit tests: build_feature_row sign conventions
# (this is exactly the class of bug we hit earlier with reach/age/sig_str)
# ---------------------------------------------------------------------------

class TestDifSignConventions:
    """Each of these locks in the direction confirmed against
    datasetPrep.ipynb, so a future refactor can't silently flip a sign
    again without a test failing."""

    def test_win_streak_is_blue_minus_red(self, bare_predictor):
        f1 = make_fighter(current_win_streak=2)   # Red
        f2 = make_fighter(current_win_streak=5)   # Blue
        row = bare_predictor.build_feature_row(f1, f2, "Lightweight", False, 3)
        assert row["win_streak_dif"] == 3  # 5 - 2

    def test_lose_streak_is_blue_minus_red(self, bare_predictor):
        f1 = make_fighter(current_lose_streak=1)
        f2 = make_fighter(current_lose_streak=4)
        row = bare_predictor.build_feature_row(f1, f2, "Lightweight", False, 3)
        assert row["lose_streak_dif"] == 3

    def test_height_is_blue_minus_red(self, bare_predictor):
        f1 = make_fighter(height_cms=170)
        f2 = make_fighter(height_cms=190)
        row = bare_predictor.build_feature_row(f1, f2, "Lightweight", False, 3)
        assert row["height_dif"] == 20

    def test_loss_dif_is_red_minus_blue(self, bare_predictor):
        f1 = make_fighter(losses=5)
        f2 = make_fighter(losses=2)
        row = bare_predictor.build_feature_row(f1, f2, "Lightweight", False, 3)
        assert row["loss_dif"] == 3  # 5 - 2, NOT 2 - 5

    def test_reach_dif_is_red_minus_blue(self, bare_predictor):
        f1 = make_fighter(reach_cms=190)
        f2 = make_fighter(reach_cms=180)
        row = bare_predictor.build_feature_row(f1, f2, "Lightweight", False, 3)
        assert row["reach_dif"] == 10  # 190 - 180

    def test_age_dif_is_red_minus_blue(self, bare_predictor):
        f1 = make_fighter(age=35)
        f2 = make_fighter(age=28)
        row = bare_predictor.build_feature_row(f1, f2, "Lightweight", False, 3)
        assert row["age_dif"] == 7

    def test_sig_str_dif_is_red_minus_blue(self, bare_predictor):
        f1 = make_fighter(avg_sig_str_landed=5.0)
        f2 = make_fighter(avg_sig_str_landed=3.0)
        row = bare_predictor.build_feature_row(f1, f2, "Lightweight", False, 3)
        assert row["sig_str_dif"] == 2.0

    def test_avg_td_dif_is_red_minus_blue(self, bare_predictor):
        f1 = make_fighter(avg_td_landed=4.0)
        f2 = make_fighter(avg_td_landed=1.0)
        row = bare_predictor.build_feature_row(f1, f2, "Lightweight", False, 3)
        assert row["avg_td_dif"] == 3.0

    def test_avg_sub_att_dif_is_red_minus_blue(self, bare_predictor):
        f1 = make_fighter(avg_sub_att=2.0)
        f2 = make_fighter(avg_sub_att=0.5)
        row = bare_predictor.build_feature_row(f1, f2, "Lightweight", False, 3)
        assert row["avg_sub_att_dif"] == 1.5


# ---------------------------------------------------------------------------
# Unit tests: one-hot encoding
# ---------------------------------------------------------------------------

class TestOneHotEncoding:

    def test_weight_class_one_hot(self, bare_predictor):
        f1, f2 = make_fighter(), make_fighter()
        row = bare_predictor.build_feature_row(f1, f2, "Heavyweight", False, 3)
        assert row["weight_class_Heavyweight"] == 1
        assert row["weight_class_Lightweight"] == 0

    def test_bantamweight_has_no_column(self, bare_predictor):
        # Bantamweight is the dropped baseline category - must NOT appear
        # as a feature column.
        f1, f2 = make_fighter(), make_fighter()
        row = bare_predictor.build_feature_row(f1, f2, "Bantamweight", False, 3)
        assert "weight_class_Bantamweight" not in row
        # every other weight_class_* column should be 0
        assert all(v == 0 for k, v in row.items() if k.startswith("weight_class_"))

    def test_stance_one_hot_per_corner(self, bare_predictor):
        f1 = make_fighter(stance="Southpaw")
        f2 = make_fighter(stance="Switch")
        row = bare_predictor.build_feature_row(f1, f2, "Lightweight", False, 3)
        assert row["R_Stance_Southpaw"] == 1
        assert row["R_Stance_Switch"] == 0
        assert row["B_Stance_Switch"] == 1
        assert row["B_Stance_Southpaw"] == 0

    def test_open_stance_has_no_column(self, bare_predictor):
        # Open Stance is the dropped baseline - both fighters open stance
        # should leave all stance columns at 0.
        f1 = make_fighter(stance="Open Stance")
        f2 = make_fighter(stance="Open Stance")
        row = bare_predictor.build_feature_row(f1, f2, "Lightweight", False, 3)
        assert all(v == 0 for k, v in row.items() if "_Stance_" in k)


# ---------------------------------------------------------------------------
# Unit tests: rank / p4p handling
# ---------------------------------------------------------------------------

class TestRankAndP4P:

    def test_unranked_fighter_gets_sentinel(self, bare_predictor):
        f1 = make_fighter(match_weightclass_rank=1)   # ranked #1
        f2 = make_fighter(match_weightclass_rank=None)  # unranked
        row = bare_predictor.build_feature_row(f1, f2, "Lightweight", False, 3)
        # sentinel(16) - 1 = 15
        assert row["rank_dif"] == 15

    def test_both_unranked_gives_zero_gap(self, bare_predictor):
        f1 = make_fighter(match_weightclass_rank=None)
        f2 = make_fighter(match_weightclass_rank=None)
        row = bare_predictor.build_feature_row(f1, f2, "Lightweight", False, 3)
        assert row["rank_dif"] == 0

    def test_champion_rank_zero_is_not_unranked(self, bare_predictor):
        # The dataset stores champions as rank 0, and the model was trained
        # on that value.
        f1 = make_fighter(match_weightclass_rank=0.0)   # champion
        f2 = make_fighter(match_weightclass_rank=None)  # unranked
        row = bare_predictor.build_feature_row(f1, f2, "Lightweight", False, 3)
        assert row["rank_dif"] == 16

    def test_p4p_flags(self, bare_predictor):
        f1 = make_fighter(p4p_rank=3)
        f2 = make_fighter(p4p_rank=None)
        row = bare_predictor.build_feature_row(f1, f2, "Lightweight", False, 3)
        assert row["R_is_p4p_ranked"] == 1
        assert row["B_is_p4p_ranked"] == 0
        assert row["p4p_ranked_dif"] == -1  # B(0) - R(1)


# ---------------------------------------------------------------------------
# Unit tests: title bout / rounds passthrough
# ---------------------------------------------------------------------------

class TestBasicFields:

    def test_title_bout_flag(self, bare_predictor):
        f1, f2 = make_fighter(), make_fighter()
        row = bare_predictor.build_feature_row(f1, f2, "Lightweight", True, 5)
        assert row["title_bout"] == 1
        assert row["no_of_rounds"] == 5

    def test_gender_encoding(self, bare_predictor):
        f1 = make_fighter(gender="FEMALE")
        f2 = make_fighter(gender="FEMALE")
        row = bare_predictor.build_feature_row(f1, f2, "Women's Strawweight", False, 3)
        assert row["gender"] == 0


# ---------------------------------------------------------------------------
# Integration tests: the real model + real fighter DB
# ---------------------------------------------------------------------------

class TestPredictIntegration:

    def test_fighter_names_are_clean(self, predictor):
        names = predictor.fighter_names()
        assert len(names) > 0
        for n in names:
            assert n == n.strip(), f"Fighter name has stray whitespace: {n!r}"
        assert names == sorted(names)

    def test_probabilities_sum_to_one(self, predictor):
        names = predictor.fighter_names()
        result = predictor.predict(names[0], names[1])
        assert math.isclose(result["p1"] + result["p2"], 1.0, abs_tol=1e-6)
        assert 0.0 <= result["p1"] <= 1.0
        assert 0.0 <= result["p2"] <= 1.0

    def test_prediction_is_order_independent(self, predictor):
        """This is the bug we fixed: swapping input order must not change
        the outcome."""
        names = predictor.fighter_names()
        a, b = names[0], names[1]

        result_ab = predictor.predict(a, b)
        result_ba = predictor.predict(b, a)

        assert math.isclose(result_ab["p1"], result_ba["p2"], abs_tol=1e-6)
        assert math.isclose(result_ab["p2"], result_ba["p1"], abs_tol=1e-6)

    def test_cross_weight_class_favors_heavier_fighter(self, predictor):
        fighters = predictor.fighters
        heavy = next((n for n, f in fighters.items() if f.get("weight_class") == "Heavyweight"), None)
        light = next((n for n, f in fighters.items() if f.get("weight_class") == "Flyweight"), None)
        if not heavy or not light:
            pytest.skip("No Heavyweight/Flyweight fighter found in the data to test with")

        result = predictor.predict(light, heavy, weight_class="Heavyweight")
        assert result["cross_weight_class"] is True
        assert result["p2"] > result["p1"]  # heavier fighter (fighter2) favored

    def test_same_division_has_no_weight_adjustment(self, predictor):
        fighters = predictor.fighters
        same_class = [n for n, f in fighters.items() if f.get("weight_class") == "Lightweight"]
        if len(same_class) < 2:
            pytest.skip("Not enough Lightweight fighters in the data to test with")

        result = predictor.predict(same_class[0], same_class[1])
        assert result["cross_weight_class"] is False

    def test_unknown_fighter_raises(self, predictor):
        names = predictor.fighter_names()
        with pytest.raises(KeyError):
            predictor.predict("Definitely Not A Real Fighter Name", names[0])

    def test_unknown_weight_class_raises(self, predictor):
        names = predictor.fighter_names()
        with pytest.raises(ValueError):
            predictor.predict(names[0], names[1], weight_class="Lightwieght")

    def test_explanation_is_never_empty(self, predictor):
        names = predictor.fighter_names()
        result = predictor.predict(names[0], names[1])
        assert len(result["reasons"]) > 0


# ---------------------------------------------------------------------------
# Explanation texts
# ---------------------------------------------------------------------------

class TestExplanationTexts:

    def explain(self, predictor, favored, other):
        f1 = make_fighter(name="Favorite", **favored)
        f2 = make_fighter(name="Underdog", **other)
        return " ".join(predictor.explain({}, f1, f2, 0.6, 0.4))

    def test_champion_is_called_champion(self, predictor):
        text = self.explain(predictor, {"match_weightclass_rank": 0.0}, {"match_weightclass_rank": 3.0})
        assert "Favorite is the champion" in text

    def test_ranked_favorite_is_not_preferred_over_champion(self, predictor):
        text = self.explain(predictor, {"match_weightclass_rank": 3.0}, {"match_weightclass_rank": 0.0})
        assert "rank" not in text

    def test_rank_comparison_is_in_english(self, predictor):
        text = self.explain(predictor, {"match_weightclass_rank": 2.0}, {"match_weightclass_rank": 7.0})
        assert "(#2) than Underdog (#7)" in text

    def test_both_on_losing_streaks(self, predictor):
        text = self.explain(predictor, {"current_lose_streak": 1.0}, {"current_lose_streak": 3.0})
        assert "Underdog has lost the last 3" in text
        assert "Favorite has lost 1." in text


# ---------------------------------------------------------------------------
# Fighter database
# ---------------------------------------------------------------------------

class TestLatestRecords:

    def test_old_rank_is_dropped_but_old_stats_are_kept(self):
        fights = pd.DataFrame([  # newest first
            {"fighter_name": "B", "match_weightclass_rank": None, "p4p_rank": None, "Reach_cms": None},
            {"fighter_name": "A", "match_weightclass_rank": 2.0, "p4p_rank": None, "Reach_cms": 190.0},
            {"fighter_name": "B", "match_weightclass_rank": 5.0, "p4p_rank": 9.0, "Reach_cms": 180.0},
        ])
        latest = latest_records(fights).set_index("fighter_name")
        assert pd.isna(latest.loc["B", "match_weightclass_rank"])
        assert pd.isna(latest.loc["B", "p4p_rank"])
        assert latest.loc["B", "Reach_cms"] == 180.0
        assert latest.loc["A", "match_weightclass_rank"] == 2.0
