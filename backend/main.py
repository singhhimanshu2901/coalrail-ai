"""
CoalRail AI - Backend API (FastAPI)
--------------------------------------
Serves the dashboard (static frontend) and exposes the core MVP endpoints:
  GET  /api/sidings
  GET  /api/rakes
  GET  /api/forecast?horizon=7
  GET  /api/kpis
  POST /api/schedule/generate
  POST /api/whatif
  POST /api/copilot

Run with:  uvicorn backend.main:app --reload --port 8000
"""

import json
from pathlib import Path
from typing import Optional

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from . import forecasting, optimization

BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data"
FRONTEND_DIR = BASE_DIR / "frontend"

app = FastAPI(title="CoalRail AI", description="SIH1319 - Rake Forecasting, Scheduling & Demurrage Optimization MVP")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# in-memory "last schedule" so the AI Copilot can answer follow-up questions
_LAST_SCHEDULE = {"result": None}


@app.get("/api/health")
def health():
    return {"status": "ok", "service": "CoalRail AI MVP"}


@app.get("/api/sidings")
def get_sidings():
    return json.loads((DATA_DIR / "sidings.json").read_text())


@app.get("/api/rakes")
def get_rakes():
    return json.loads((DATA_DIR / "rakes.json").read_text())


@app.get("/api/demand-history")
def get_demand_history(days: int = 60):
    import csv
    rows = []
    with open(DATA_DIR / "demand_history.csv") as f:
        for row in csv.DictReader(f):
            rows.append({"date": row["date"], "rakes_demand": int(row["rakes_demand"])})
    return rows[-days:]


@app.get("/api/forecast")
def get_forecast(horizon: int = 7):
    return forecasting.forecast(horizon_days=horizon)


@app.get("/api/kpis")
def get_kpis():
    accuracy = forecasting.backtest_accuracy(holdout_days=30)
    schedule = _LAST_SCHEDULE["result"]
    kpis = {
        "forecast_accuracy": accuracy,
        "schedule_feasibility_pct": 100.0,  # assignment formulation always yields feasible 1:1 matches
    }
    if schedule:
        rec = schedule["recommended"]
        worst = max(schedule["options"], key=lambda o: o["avg_waiting_hr"])
        kpis["last_schedule"] = {
            "avg_waiting_hr_optimized": rec["avg_waiting_hr"],
            "avg_waiting_hr_worst_baseline": worst["avg_waiting_hr"],
            "waiting_reduction_pct": round(100 * (1 - rec["avg_waiting_hr"] / max(0.01, worst["avg_waiting_hr"])), 1),
            "total_estimated_demurrage_inr": rec["total_estimated_demurrage_inr"],
        }
    return kpis


class ScheduleRequest(BaseModel):
    date: Optional[str] = None
    n_rakes: int = 8
    weight_distance: Optional[float] = None
    weight_loading_time: Optional[float] = None
    weight_deficit: Optional[float] = None
    weight_wait_estimate: Optional[float] = None


def _weights_from_req(req: ScheduleRequest):
    w = dict(optimization.DEFAULT_WEIGHTS)
    if req.weight_distance is not None:
        w["distance"] = req.weight_distance
    if req.weight_loading_time is not None:
        w["loading_time"] = req.weight_loading_time
    if req.weight_deficit is not None:
        w["deficit"] = req.weight_deficit
    if req.weight_wait_estimate is not None:
        w["wait_estimate"] = req.weight_wait_estimate
    return w


@app.post("/api/schedule/generate")
def generate_schedule(req: ScheduleRequest):
    weights = _weights_from_req(req)
    result = optimization.generate_schedules(n_rakes=req.n_rakes, weights=weights)
    result["date"] = req.date
    _LAST_SCHEDULE["result"] = result
    return result


class WhatIfRequest(BaseModel):
    siding_id: str
    stock_tonnes: Optional[float] = None
    loading_time_hr: Optional[float] = None
    n_rakes: int = 8


@app.post("/api/whatif")
def whatif(req: WhatIfRequest):
    result = optimization.whatif(
        siding_id=req.siding_id,
        stock_tonnes=req.stock_tonnes,
        loading_time_hr=req.loading_time_hr,
        n_rakes=req.n_rakes,
    )
    _LAST_SCHEDULE["result"] = result
    return result


class CopilotRequest(BaseModel):
    question: str


@app.post("/api/copilot")
def copilot(req: CopilotRequest):
    """Deterministic, tool-grounded explanation layer (Agentic AI Layer, section 11).
    Answers are generated from the LAST optimizer run -- numbers always come
    from the optimizer, never invented by the language layer (section 18:
    'GenAI hallucination -> numerical decision optimizer kare; LLM mainly
    orchestration/explanation kare')."""
    q = req.question.lower().strip()
    schedule = _LAST_SCHEDULE["result"]

    if not schedule:
        return {"answer": "No schedule has been generated yet. Click 'Generate Optimal Schedule' first, "
                           "then ask me why a particular siding was chosen."}

    rec = schedule["recommended"]
    assignments = rec["assignments"]

    # "why siding X" / "why <SDxx>" style questions
    for a in assignments:
        sid = a["siding_id"].lower()
        name = a["siding_name"].lower()
        if sid in q or any(tok in q for tok in name.split()):
            stock_ratio = a["stock_tonnes"] / a["capacity_tonnes"] * 100
            answer = (
                f"{a['siding_id']} ({a['siding_name']}) was selected for {a['rake_id']} because it has "
                f"{stock_ratio:.0f}% stock readiness ({a['stock_tonnes']:,} t of {a['capacity_tonnes']:,} t) "
                f"and an expected loading time of {a['loading_time_hr']} hr. Its expected waiting time is "
                f"{a['expected_waiting_hr']} hr, giving an estimated demurrage of "
                f"₹{int(a['estimated_demurrage_inr']):,}. Nearer sidings may exist, but if they carry a stock "
                f"deficit or slower loading, their total expected operational impact is higher."
            )
            return {"answer": answer}

    if "demurrage" in q or "cost" in q or "save" in q or "saving" in q:
        return {"answer": schedule["explanation"]}

    if "why" in q or "reason" in q or "explain" in q:
        return {"answer": schedule["explanation"]}

    return {"answer": schedule["explanation"] + " Ask me 'why <siding id>' for a rake-specific reason."}


# --- serve the static dashboard at "/" ---
if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
