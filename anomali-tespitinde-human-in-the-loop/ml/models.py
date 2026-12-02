import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import IsolationForest

from generator import FEATURES

STACKED_FEATURES = FEATURES + ["if_score"]


def train_isolation_forest(df: pd.DataFrame) -> IsolationForest:
    """Fits the unsupervised first-stage detector on unlabeled baseline traffic."""
    model = IsolationForest(n_estimators=200, contamination=0.05, random_state=42)
    return model.fit(df[FEATURES])


def score_isolation_forest(model: IsolationForest, df: pd.DataFrame) -> pd.DataFrame:
    """Adds an anomaly score (higher means more anomalous) and a boolean alert flag to each session."""
    return df.assign(
        if_score=-model.decision_function(df[FEATURES]),
        if_flag=model.predict(df[FEATURES]) == -1,
    )


def train_lightgbm(df: pd.DataFrame) -> LGBMClassifier:
    """Trains the second-stage classifier on expert labels using raw features plus the Isolation Forest score.
    Labels are heavily imbalanced (most post-shift alerts are false positives), so classes are re-weighted."""
    model = LGBMClassifier(
        n_estimators=100, learning_rate=0.05, num_leaves=4, min_child_samples=1, class_weight="balanced", verbose=-1
    )
    return model.fit(df[STACKED_FEATURES], df["label"].astype(int))


def predict_lightgbm(model: LGBMClassifier, df: pd.DataFrame) -> np.ndarray:
    """Returns the probability that each flagged session is a true anomaly."""
    return model.predict_proba(df[STACKED_FEATURES])[:, 1]
