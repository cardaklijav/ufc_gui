import json
import pickle
import numpy as np
import pandas as pd
import sys
import os
import math


def resource_path(relative_path):
    base_path = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(base_path, relative_path)

MODEL_PATH = resource_path("models/final_rf_model.pkl")
IMPUTER_PATH = resource_path("models/imputer.pkl")
FEATURE_COLS_PATH = resource_path("models/feature_columns.json")
IMPUTED_COLS_PATH = resource_path("models/imputed_columns.json")
FIGHTERS_PATH = resource_path("data/fighters.json")

UNRANKED_SENTINEL = 16.0
CHAMPION_RANK = 0  # the dataset stores the reigning champion as rank 0

WEIGHT_ORDER = [
    "Women's Strawweight", "Women's Flyweight", "Women's Bantamweight", "Women's Featherweight",
    "Flyweight", "Bantamweight", "Featherweight", "Lightweight",
    "Welterweight", "Middleweight", "Light Heavyweight", "Heavyweight",
]
WEIGHT_ADV_PER_CLASS = 0.35

WEIGHT_CLASSES = [
    "Bantamweight",  # Bantamweight = baseline
    "Catch Weight", "Featherweight", "Flyweight", "Heavyweight",
    "Light Heavyweight", "Lightweight", "Middleweight", "Welterweight",
    "Women's Bantamweight", "Women's Featherweight", "Women's Flyweight",
    "Women's Strawweight",
]

STANCES = ["Open Stance", "Orthodox", "Southpaw", "Switch"]  # Open Stance = baseline


class UfcPredictor:
    def __init__(self):
        with open(MODEL_PATH, "rb") as f:
            self.model = pickle.load(f)
        with open(IMPUTER_PATH, "rb") as f:
            self.imputer = pickle.load(f)
        with open(FEATURE_COLS_PATH, "r") as f:
            self.feature_cols = json.load(f)
        with open(IMPUTED_COLS_PATH, "r") as f:
            self.imputed_cols = json.load(f)
        with open(FIGHTERS_PATH, "r", encoding="utf-8") as f:
            self.fighters = json.load(f)

    def fighter_names(self):
        return sorted(self.fighters.keys())

    def get_fighter(self, name):
        return self.fighters.get(name)

    def _g(self, fighter, key, default=0.0):
        v = fighter.get(key)
        return default if v is None else v

    def build_feature_row(self, f1, f2, weight_class, title_bout, no_of_rounds):
        row = {}
        row["title_bout"] = 1 if title_bout else 0
        gender = f1.get("gender") or f2.get("gender") or "MALE"
        row["gender"] = 1 if gender == "MALE" else 0
        row["no_of_rounds"] = no_of_rounds

        def dif_br(key, default=0.0):
            """B - R (Blue minus Red)"""
            return self._g(f2, key, default) - self._g(f1, key, default)

        def dif_rb(key, default=0.0):
            """R - B (Red minus Blue)"""
            return self._g(f1, key, default) - self._g(f2, key, default)

        """R - B (Red minus Blue)"""
        row["lose_streak_dif"] = dif_br("current_lose_streak")
        row["win_streak_dif"] = dif_br("current_win_streak")
        row["longest_win_streak_dif"] = dif_br("longest_win_streak")
        row["loss_dif"] = dif_rb("losses")
        row["total_round_dif"] = dif_br("total_rounds_fought")
        row["total_title_bout_dif"] = dif_br("total_title_bouts")
        row["ko_dif"] = dif_br("win_by_ko_tko")
        row["sub_dif"] = dif_br("win_by_submission")
        row["height_dif"] = dif_br("height_cms", np.nan)
        row["reach_dif"] = dif_rb("reach_cms", np.nan)
        row["age_dif"] = dif_rb("age", np.nan)
        row["sig_str_dif"] = dif_rb("avg_sig_str_landed", np.nan)
        row["avg_sub_att_dif"] = dif_rb("avg_sub_att", np.nan)
        row["avg_td_dif"] = dif_rb("avg_td_landed", np.nan)
        """B - R (Blue minus Red)"""
        row["draw_dif"] = dif_br("draw")
        row["sig_str_pct_dif"] = dif_br("avg_sig_str_pct", np.nan)
        row["td_pct_dif"] = dif_br("avg_td_pct", np.nan)
        row["dec_majority_dif"] = dif_br("win_by_dec_majority")
        row["dec_split_dif"] = dif_br("win_by_dec_split")
        row["dec_unanimous_dif"] = dif_br("win_by_dec_unanimous")
        row["tko_doctor_dif"] = dif_br("win_by_tko_doctor")

        r1_rank = self._g(f1, "match_weightclass_rank", None)
        r2_rank = self._g(f2, "match_weightclass_rank", None)
        r1_rank = UNRANKED_SENTINEL if r1_rank is None else r1_rank
        r2_rank = UNRANKED_SENTINEL if r2_rank is None else r2_rank
        row["rank_dif"] = r2_rank - r1_rank

        p4p1 = 1 if self._g(f1, "p4p_rank", None) else 0
        p4p2 = 1 if self._g(f2, "p4p_rank", None) else 0
        row["R_is_p4p_ranked"] = p4p1
        row["B_is_p4p_ranked"] = p4p2
        row["p4p_ranked_dif"] = p4p2 - p4p1

        for wc in WEIGHT_CLASSES:
            col = f"weight_class_{wc}"
            if col in self.feature_cols:
                row[col] = 1 if weight_class == wc else 0

        stance1 = f1.get("stance") or "Orthodox"
        stance2 = f2.get("stance") or "Orthodox"
        for st in STANCES:
            col_r = f"R_Stance_{st}"
            col_b = f"B_Stance_{st}"
            if col_r in self.feature_cols:
                row[col_r] = 1 if stance1 == st else 0
            if col_b in self.feature_cols:
                row[col_b] = 1 if stance2 == st else 0

        return row

    def _weight_class_gap(self, f1, f2):
        """Returns (gap, wc1, wc2). gap = how many divisions heavier f2's own
        (natural) weight class is than f1's. Returns gap=None if either
        fighter's natural class is unknown or not on the WEIGHT_ORDER scale
        (e.g. Catch Weight)."""
        wc1 = f1.get("weight_class")
        wc2 = f2.get("weight_class")
        if not wc1 or not wc2 or wc1 not in WEIGHT_ORDER or wc2 not in WEIGHT_ORDER:
            return None, wc1, wc2
        return WEIGHT_ORDER.index(wc2) - WEIGHT_ORDER.index(wc1), wc1, wc2

    def predict(self, name1, name2, weight_class=None, title_bout=False, no_of_rounds=3):
        f1 = self.fighters[name1]
        f2 = self.fighters[name2]
        if weight_class is None:
            wcs = sorted(w for w in (f1.get("weight_class"), f2.get("weight_class")) if w)
            weight_class = wcs[0] if wcs else None
        elif weight_class not in WEIGHT_CLASSES:
            # an unknown name would leave every weight_class_* column at 0,
            # which the model reads as Bantamweight
            raise ValueError(f"Unknown weight class: {weight_class!r}")

        row_a = self.build_feature_row(f1, f2, weight_class, title_bout, no_of_rounds)
        row_b = self.build_feature_row(f2, f1, weight_class, title_bout, no_of_rounds)

        X = pd.DataFrame([row_a, row_b])[self.feature_cols]
        X[self.imputed_cols] = self.imputer.transform(X[self.imputed_cols])
        X = X.fillna(0)

        proba = self.model.predict_proba(X)
        class1_idx = list(self.model.classes_).index(1)
        class0_idx = list(self.model.classes_).index(0)

        p_f1 = (proba[0, class0_idx] + proba[1, class1_idx]) / 2
        p_f2 = (proba[0, class1_idx] + proba[1, class0_idx]) / 2

        gap, wc1, wc2 = self._weight_class_gap(f1, f2)
        cross_weight_class = gap is not None and gap != 0
        if cross_weight_class:
            p_f1 = min(max(p_f1, 1e-6), 1 - 1e-6)  # avoid log(0)
            adj = gap * WEIGHT_ADV_PER_CLASS
            logit_f1 = math.log(p_f1 / (1 - p_f1)) - adj
            p_f1 = 1 / (1 + math.exp(-logit_f1))
            p_f2 = 1 - p_f1

        explanation = self.explain(row_a, f1, f2, p_f1, p_f2)
        if cross_weight_class:
            heavier, lighter = (name2, name1) if gap > 0 else (name1, name2)
            wc_heavy, wc_light = (wc2, wc1) if gap > 0 else (wc1, wc2)
            explanation.insert(0, f"{heavier} normally fights at {wc_heavy}, a heavier division "
                                  f"than {lighter}'s {wc_light} - factored in as a weight advantage.")

        return {
            "fighter1": name1, "fighter2": name2,
            "p1": float(p_f1), "p2": float(p_f2),
            "weight_class": weight_class,
            "cross_weight_class": cross_weight_class,
            "fighter1_natural_class": wc1,
            "fighter2_natural_class": wc2,
            "reasons": explanation,
        }

    def explain(self, row, f1, f2, p1, p2):
        importances = dict(zip(self.feature_cols, self.model.feature_importances_))
        winner_is_f1 = p1 >= p2
        favored, other = (f1, f2) if winner_is_f1 else (f2, f1)
        fav_name, other_name = favored["name"], other["name"]

        candidates = []

        def maybe_add(feat, fav_val, other_val, higher_is_better, min_gap, text_fn):
            if fav_val is None or other_val is None:
                return
            gap = fav_val - other_val if higher_is_better else other_val - fav_val
            if gap >= min_gap:
                candidates.append((importances.get(feat, 0) * (1 + gap), text_fn(gap)))

        maybe_add("win_streak_dif", favored.get("current_win_streak"), other.get("current_win_streak"),
                   True, 1,
                   lambda g: f"{fav_name} is currently on a streak of {int(favored.get('current_win_streak'))} "
                             f"wins in a row, while {other_name} has {int(other.get('current_win_streak'))}.")

        maybe_add("lose_streak_dif", other.get("current_lose_streak"), favored.get("current_lose_streak"),
                   True, 1,
                   lambda g: f"{other_name} has lost the last {int(other.get('current_lose_streak'))} "
                             f"matches in a row, while {fav_name} "
                             + (f"has lost {int(favored.get('current_lose_streak'))}."
                                if favored.get("current_lose_streak") else "is not on a losing streak."))

        maybe_add("reach_dif", favored.get("reach_cms"), other.get("reach_cms"),
                   True, 3,
                   lambda g: f"{fav_name} has an advantage of {g:.0f} cm in reach.")

        maybe_add("height_dif", favored.get("height_cms"), other.get("height_cms"),
                   True, 3,
                   lambda g: f"{fav_name} is taller by {g:.0f} cm.")

        maybe_add("age_dif", other.get("age"), favored.get("age"),
                   True, 2,
                   lambda g: f"{fav_name} is {g:.0f} years younger.")

        maybe_add("avg_td_dif", favored.get("avg_td_landed"), other.get("avg_td_landed"),
                   True, 0.3,
                   lambda g: f"{fav_name} has more average takedowns per match.")

        maybe_add("sig_str_dif", favored.get("avg_sig_str_landed"), other.get("avg_sig_str_landed"),
                   True, 0.5,
                   lambda g: f"{fav_name} hits more significant strikes on average per match.")

        maybe_add("loss_dif", other.get("losses"), favored.get("losses"),
                   True, 1,
                   lambda g: f"{fav_name} has less losses in his career ({int(favored.get('losses'))}) "
                             f"than {other_name} ({int(other.get('losses'))}).")

        maybe_add("sub_dif", favored.get("win_by_submission"), other.get("win_by_submission"),
                   True, 1,
                   lambda g: f"{fav_name} has more submission wins in his career.")

        maybe_add("ko_dif", favored.get("win_by_ko_tko"), other.get("win_by_ko_tko"),
                   True, 1,
                   lambda g: f"{fav_name} has more knockout wins (KO/TKO) in his career.")

        p4p_fav = favored.get("p4p_rank")
        p4p_other = other.get("p4p_rank")
        if p4p_fav and not p4p_other:
            candidates.append((importances.get("p4p_ranked_dif", 0) + 0.05,
                               f"{fav_name} is currently P4P (pound-for-pound) ranked, and {other_name} isn't."))

        rank_fav = favored.get("match_weightclass_rank")
        rank_other = other.get("match_weightclass_rank")
        if rank_fav == CHAMPION_RANK and rank_other != CHAMPION_RANK:
            candidates.append((importances.get("rank_dif", 0) + 0.05,
                               f"{fav_name} is the champion of his category, and {other_name} isn't."))
        elif rank_fav is not None and rank_other is not None and rank_fav < rank_other:
            candidates.append((importances.get("rank_dif", 0) + 0.05,
                               f"{fav_name} has a higher rank in his category (#{int(rank_fav)}) "
                               f"than {other_name} (#{int(rank_other)})."))
        elif rank_fav is not None and rank_other is None:
            candidates.append((importances.get("rank_dif", 0) + 0.05,
                               f"{fav_name} is ranked top 15 in his category, and {other_name} isn't."))

        candidates.sort(key=lambda x: -x[0])
        top = [text for _, text in candidates[:4]]
        if not top:
            top = ["The model hasn't found huge differences in key metrics. "
                   "The match is evaluated to be very even."]
        return top

if __name__ == "__main__":
    p = UfcPredictor()
    names = p.fighter_names()
    print(names[:10])