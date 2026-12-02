# HITL Anomaly Detection Demo

Isolation Forest → Human Feedback → LightGBM, on synthetic banking sessions.
See [blog.md](blog.md) for the architecture write-up (Turkish).

```
ml/        Python: data generator, models, FastAPI service, CLI demo   :8000
backend/   NestJS + TypeORM + SQLite REST API                          :3001
frontend/  Next.js (App Router) + Tailwind dashboard                   :3000
```

## Run

```bash
cd ml && python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/uvicorn service:app --port 8000

cd backend && npm install && npm run start

cd frontend && npm install && npm run dev
```

Open http://localhost:3000, then:

1. **Generate Normal Traffic**: Isolation Forest flags only the real anomalies. Mark them **True Anomaly**.
2. **Simulate Seasonal Transition**: crypto sessions flood the alert list.
3. Label ~20 alerts as **True Anomaly** / **False Positive**, then **Retrain LightGBM**. Repeat 2-3 rounds;
   the list is ordered by active learning (most uncertain alerts on top).
4. Simulate the transition again: the "Demo evaluation" cards show crypto alarms dropping to ~0% while real anomalies stay escalated.

## Headless demo

Prints a stage-by-stage table for one run; pass a number to average over that many seeds.

```bash
cd ml && .venv/bin/python demo.py
cd ml && .venv/bin/python demo.py 10
```

Regenerate the blog figures in `docs/images`:

```bash
cd ml && .venv/bin/python figures.py
```
