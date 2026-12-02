from typing import Literal

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from generator import FEATURES, generate_sessions
from models import predict_lightgbm, score_isolation_forest, train_isolation_forest, train_lightgbm

app = FastAPI(title="HITL Anomaly ML Service")
state = {"iforest": train_isolation_forest(generate_sessions(3000, "initial", seed=7)), "lgbm": None}


class GenerateRequest(BaseModel):
    phase: Literal["initial", "shift"] = "initial"
    n: int = 200


class Sample(BaseModel):
    features: dict[str, float]
    ifScore: float
    label: bool | None = None


class SamplesRequest(BaseModel):
    samples: list[Sample]


def to_frame(samples: list[Sample]) -> pd.DataFrame:
    """Converts API samples into the feature frame expected by LightGBM."""
    return pd.DataFrame([{**s.features, "if_score": s.ifScore, "label": s.label} for s in samples])


@app.post("/generate")
def generate(req: GenerateRequest) -> list[dict]:
    """Generates a batch of sessions, scores them with Isolation Forest and, if trained, with LightGBM."""
    scored = score_isolation_forest(state["iforest"], generate_sessions(req.n, req.phase))
    lgbm_scores = predict_lightgbm(state["lgbm"], scored) if state["lgbm"] is not None else [None] * len(scored)
    return [
        {
            "pattern": row.pattern,
            "groundTruth": row.ground_truth,
            "phase": row.phase,
            "features": {f: getattr(row, f) for f in FEATURES},
            "ifScore": float(row.if_score),
            "isFlagged": bool(row.if_flag),
            "lgbmScore": None if score is None else float(score),
        }
        for row, score in zip(scored.itertuples(), lgbm_scores)
    ]


@app.post("/train")
def train(req: SamplesRequest) -> dict:
    """Retrains the LightGBM filter on sessions labelled by the security expert."""
    df = to_frame(req.samples)
    if df.empty or df["label"].nunique() < 2:
        raise HTTPException(400, "Label at least one True Anomaly and one False Positive before retraining.")
    state["lgbm"] = train_lightgbm(df)
    return {"trainedOn": len(df)}


@app.post("/predict")
def predict(req: SamplesRequest) -> dict:
    """Returns LightGBM true-anomaly probabilities for the given flagged sessions."""
    if state["lgbm"] is None or not req.samples:
        return {"scores": [None] * len(req.samples)}
    return {"scores": predict_lightgbm(state["lgbm"], to_frame(req.samples)).tolist()}
