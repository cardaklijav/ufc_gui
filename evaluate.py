"""
Measures the accuracy and log loss of the application's predictions.

Uses the 1,434 test fights the model has not seen: the same 20% split as in
UFCmodel/model_training/modelFinal.ipynb. Every fight goes through
UfcPredictor.predict with the statistics the fighters had before that fight, so
a change in predictor.py or in models/ shows up in the result.

    python evaluate.py --save before.csv       # before a change
    python evaluate.py --compare before.csv    # after it, on the same fights
"""
import argparse

import numpy as np
import pandas as pd
from joblib import Parallel, cpu_count, delayed
from sklearn.metrics import accuracy_score, log_loss
from sklearn.model_selection import train_test_split

from build_fighter_db import SRC, fighter_record, melt_side
from predictor import UfcPredictor


def select_test_fights(df):
    """The fights of the notebook's test split. The notebook drops draws and no
    contests, and splits what is left without changing the order."""
    df = df[df["Winner"].isin(["Red", "Blue"])]
    _, test = train_test_split(df, test_size=0.2, random_state=42, stratify=df["Winner"] == "Blue")
    return test


def predict_fights(predictor, fights):
    """Probability that the blue corner wins, for every fight."""
    red = melt_side(fights, "R")
    blue = melt_side(fights, "B")
    probabilities = []
    for i, fight in fights.iterrows():
        predictor.fighters = {"R": fighter_record(red.loc[i]), "B": fighter_record(blue.loc[i])}
        result = predictor.predict("R", "B", weight_class=fight["weight_class"],
                                   title_bout=bool(fight["title_bout"]),
                                   no_of_rounds=int(fight["no_of_rounds"]))
        probabilities.append(result["p2"])
    return pd.DataFrame({"blue_won": (fights["Winner"] == "Blue").astype(int),
                         "p_blue": probabilities}, index=fights.index)


def predict_in_parallel(predictor, fights):
    """predict_fights, split over all processor cores. The model then uses one
    core per process, which is faster for its many one-fight predictions."""
    predictor.model.n_jobs = 1
    parts = np.array_split(np.arange(len(fights)), cpu_count())
    results = Parallel(n_jobs=-1)(delayed(predict_fights)(predictor, fights.iloc[part])
                                  for part in parts if len(part))
    return pd.concat(results)


def fight_scores(predictions):
    """Per fight: whether the favorite won, and the log loss."""
    p = predictions["p_blue"].clip(1e-15, 1 - 1e-15)
    won = predictions["blue_won"] == 1
    return pd.DataFrame({"accuracy": ((p > 0.5) == won).astype(float),
                         "log loss": -np.log(p.where(won, 1 - p))})


def difference_interval(before, after, n_samples=5000, seed=0):
    """Mean difference per fight and its 95% bootstrap interval."""
    diff = (after - before).to_numpy()
    rng = np.random.default_rng(seed)
    means = [rng.choice(diff, len(diff)).mean() for _ in range(n_samples)]
    low, high = np.percentile(means, [2.5, 97.5])
    return diff.mean(), low, high


def main():
    parser = argparse.ArgumentParser(description="Measures the accuracy of the predictions.")
    parser.add_argument("--save", metavar="CSV", help="save the predictions for a later --compare")
    parser.add_argument("--compare", metavar="CSV", help="compare with predictions saved earlier")
    args = parser.parse_args()
    if args.save and args.save == args.compare:
        parser.error("--save and --compare need different files")

    fights = select_test_fights(pd.read_csv(SRC, parse_dates=["date"], low_memory=False))
    predictions = predict_in_parallel(UfcPredictor(), fights)
    print(f"Test fights: {len(predictions)}")
    print(f"Accuracy:    {accuracy_score(predictions['blue_won'], predictions['p_blue'] > 0.5):.4f}")
    print(f"Log loss:    {log_loss(predictions['blue_won'], predictions['p_blue']):.4f}")

    if args.save:
        predictions.to_csv(args.save)

    if args.compare:
        before = pd.read_csv(args.compare, index_col=0)
        if not before["blue_won"].equals(predictions["blue_won"]):
            raise SystemExit(f"{args.compare} does not hold the same test fights.")
        scores_before, scores_after = fight_scores(before), fight_scores(predictions)
        if np.allclose(before["p_blue"], predictions["p_blue"], rtol=0, atol=1e-9):
            print(f"\nEvery prediction is the same as in {args.compare}.")
            return
        print(f"\nDifference from {args.compare} (95% interval):")
        for name in scores_after:
            mean, low, high = difference_interval(scores_before[name], scores_after[name])
            verdict = "within chance" if low <= 0 <= high else "larger than chance"
            print(f"{name:9s} {mean:+.4f} [{low:+.4f}, {high:+.4f}]  {verdict}")


if __name__ == "__main__":
    main()
