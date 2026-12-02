import sys

import numpy as np
import pandas as pd

from generator import generate_sessions
from models import predict_lightgbm, score_isolation_forest, train_isolation_forest, train_lightgbm


def metrics(scored: pd.DataFrame, lgbm=None) -> dict:
    """Measures alarm rates per ground-truth group; once LightGBM exists, only escalated alerts count as alarms."""
    alarm = scored["if_flag"].to_numpy().copy()
    if lgbm is not None:
        alarm[alarm] = predict_lightgbm(lgbm, scored[scored.if_flag]) >= 0.5
    truth = scored["ground_truth"].to_numpy()
    return {
        "alerts": int(alarm.sum()),
        "crypto_alarm_rate": alarm[truth == "new_normal"].mean() if (truth == "new_normal").any() else np.nan,
        "anomaly_recall": alarm[truth == "anomaly"].mean(),
        "precision": (truth[alarm] == "anomaly").mean(),
    }


def simulate_expert(alerts: pd.DataFrame) -> pd.DataFrame:
    """Mimics a security expert who labels the reviewed alerts truthfully."""
    return alerts.assign(label=alerts["ground_truth"] == "anomaly")


def pick_most_uncertain(pool: pd.DataFrame, lgbm, k: int) -> pd.DataFrame:
    """Active learning: returns the k unlabeled alerts whose LightGBM probability is closest to 0.5."""
    if lgbm is None:
        return pool.head(k)
    uncertainty = np.abs(predict_lightgbm(lgbm, pool) - 0.5)
    return pool.iloc[np.argsort(uncertainty)[:k]]


def run_scenario(seed: int = 0, rounds: int = 4, batch: int = 20) -> pd.DataFrame:
    """Runs the full HITL scenario and evaluates every stage on unseen post-shift traffic."""
    iforest = train_isolation_forest(generate_sessions(3000, "initial", seed=7))
    before = score_isolation_forest(iforest, generate_sessions(2000, "initial", seed=300 + seed))
    baseline_alerts = score_isolation_forest(iforest, generate_sessions(200, "initial", seed=50 + seed))
    shifted = score_isolation_forest(iforest, generate_sessions(1000, "shift", seed=100 + seed))
    test = score_isolation_forest(iforest, generate_sessions(2000, "shift", seed=200 + seed))

    stages = [
        {"stage": "Before shift - IF only", **metrics(before)},
        {"stage": "After shift - IF only", **metrics(test)},
    ]
    labeled = simulate_expert(baseline_alerts[baseline_alerts.if_flag])
    pool = shifted[shifted.if_flag].sample(frac=1, random_state=seed)
    lgbm = None
    for round_no in range(1, rounds + 1):
        picked = pick_most_uncertain(pool, lgbm, batch)
        labeled = pd.concat([labeled, simulate_expert(picked)])
        pool = pool.drop(picked.index)
        lgbm = train_lightgbm(labeled)
        stages.append({"stage": f"HITL round {round_no} ({len(labeled)} labels)", **metrics(test, lgbm)})
    return pd.DataFrame(stages)


def main(seeds: int) -> None:
    """Prints the stage-by-stage table, averaged over the given number of random seeds."""
    runs = pd.concat([run_scenario(seed) for seed in range(seeds)])
    table = runs.groupby("stage", sort=False).mean().round({"alerts": 0}).astype({"alerts": int})
    print(f"HITL scenario, evaluated on 2000 unseen sessions, mean of {seeds} seed(s)\n")
    print(table.to_string(formatters={c: "{:.1%}".format for c in table.columns if c != "alerts"}, na_rep="-"))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 1)
