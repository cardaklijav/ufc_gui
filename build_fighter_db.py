"""
Creates a datatbase of fighters using the ufc-master.csv from Kaggle

Every match in master.csv has a Red (R_) and a Blue (B_) corner. The same fighter
can appear both as R_ and as B_ throughout his career. That's why we extend the data (every match
-> two rows, one per fighter), sorty by date and take the last known
row for every fighter as his "current state".
"""
import json
import pandas as pd
import numpy as np

SRC = "data/ufc-master.csv"
OUT = "data/fighters.json"

RAW_FIELDS = [
    "current_lose_streak", "current_win_streak", "draw",
    "avg_SIG_STR_landed", "avg_SIG_STR_pct", "avg_SUB_ATT",
    "avg_TD_landed", "avg_TD_pct", "longest_win_streak", "losses",
    "total_rounds_fought", "total_title_bouts",
    "win_by_Decision_Majority", "win_by_Decision_Split",
    "win_by_Decision_Unanimous", "win_by_KO/TKO", "win_by_Submission",
    "win_by_TKO_Doctor_Stoppage", "wins", "Stance", "Height_cms",
    "Reach_cms", "Weight_lbs", "age",
]

RANK_FIELDS = ["match_weightclass_rank", "p4p_rank"]


def melt_side(df, side):
    cols = {f"{side}_fighter": "fighter_name"}
    for f in RAW_FIELDS:
        cols[f"{side}_{f}"] = f
    cols["date"] = "date"
    cols["weight_class"] = "weight_class"
    cols["gender"] = "gender"
    cols[f"{side}_match_weightclass_rank"] = "match_weightclass_rank"
    cols[f"{side}_Pound-for-Pound_rank"] = "p4p_rank"

    sub = df[list(cols.keys())].rename(columns=cols)
    return sub


def latest_records(long_df):
    """One row per fighter from fights sorted newest first. A missing stat falls
    back to the last known value, but a missing rank means the fighter was
    unranked in that fight, so ranks come only from the most recent one."""
    by_fighter = long_df.groupby("fighter_name")
    latest = by_fighter.first()
    latest[RANK_FIELDS] = by_fighter[RANK_FIELDS].nth(0).set_axis(
        by_fighter["fighter_name"].nth(0).to_numpy())
    return latest.reset_index()


def fighter_record(row):
    """The fighter dict that predictor.py expects, from one row of melt_side."""
    return {
        "name": row["fighter_name"],
        "last_fight_date": row["date"].strftime("%Y-%m-%d") if pd.notna(row["date"]) else None,
        "weight_class": row["weight_class"] if pd.notna(row["weight_class"]) else None,
        "gender": row["gender"] if pd.notna(row["gender"]) else None,
        "stance": row["Stance"] if pd.notna(row["Stance"]) else "Orthodox",
        "height_cms": _num(row["Height_cms"]),
        "reach_cms": _num(row["Reach_cms"]),
        "age": _num(row["age"]),
        "current_win_streak": _num(row["current_win_streak"], 0),
        "current_lose_streak": _num(row["current_lose_streak"], 0),
        "longest_win_streak": _num(row["longest_win_streak"], 0),
        "losses": _num(row["losses"], 0),
        "wins": _num(row["wins"], 0),
        "draw": _num(row["draw"], 0),
        "total_rounds_fought": _num(row["total_rounds_fought"], 0),
        "total_title_bouts": _num(row["total_title_bouts"], 0),
        "win_by_ko_tko": _num(row["win_by_KO/TKO"], 0),
        "win_by_submission": _num(row["win_by_Submission"], 0),
        "win_by_dec_majority": _num(row["win_by_Decision_Majority"], 0),
        "win_by_dec_split": _num(row["win_by_Decision_Split"], 0),
        "win_by_dec_unanimous": _num(row["win_by_Decision_Unanimous"], 0),
        "win_by_tko_doctor": _num(row["win_by_TKO_Doctor_Stoppage"], 0),
        "avg_sig_str_landed": _num(row["avg_SIG_STR_landed"]),
        "avg_sig_str_pct": _num(row["avg_SIG_STR_pct"]),
        "avg_sub_att": _num(row["avg_SUB_ATT"]),
        "avg_td_landed": _num(row["avg_TD_landed"]),
        "avg_td_pct": _num(row["avg_TD_pct"]),
        "match_weightclass_rank": _num(row["match_weightclass_rank"]),
        "p4p_rank": _num(row["p4p_rank"]),
    }


def main():
    df = pd.read_csv(SRC)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    long_df = pd.concat([melt_side(df, "R"), melt_side(df, "B")], ignore_index=True)
    long_df = long_df.dropna(subset=["fighter_name", "date"])
    long_df["fighter_name"] = long_df["fighter_name"].str.strip()
    long_df = long_df.sort_values("date", ascending=False)

    latest = latest_records(long_df)

    fighters = {}
    for _, row in latest.iterrows():
        name = row["fighter_name"]
        fighters[name] = fighter_record(row)

    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(fighters, f, ensure_ascii=False, indent=2)

    print(f"Saved {len(fighters)} fighters in {OUT}")


def _num(v, default=None):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return default
    return float(v)


if __name__ == "__main__":
    main()