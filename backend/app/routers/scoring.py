"""Predictive Lead Scoring API endpoints."""

from typing import Any, Dict

from fastapi import APIRouter

from app.database import db_session
from app.ml_engine import (
    get_latest_model_comparison,
    predict_lead_score,
    rescore_all_leads_in_db,
    train_and_evaluate_all_models,
)
from app.schemas import WhatIfScoreRequest

router = APIRouter(prefix="/api/scoring", tags=["Predictive Scoring"])


@router.get("/models")
def get_model_comparison() -> Dict[str, Any]:
    """Return latest 5-fold CV comparison across XGBoost, Random Forest, and Logistic Regression."""
    latest = get_latest_model_comparison()
    if latest is None:
        latest = train_and_evaluate_all_models(persist=True)
    return latest


@router.post("/train")
def train_models() -> Dict[str, Any]:
    """Train and evaluate XGBoost, Random Forest, and Logistic Regression via Stratified 5-Fold CV and rescore leads."""
    result = train_and_evaluate_all_models(persist=True)
    rescored = rescore_all_leads_in_db()
    result["rescored_leads"] = rescored
    return result


@router.get("/leads")
def get_scored_leads() -> Dict[str, Any]:
    """Return all CRM leads ordered by trained XGBoost conversion probability."""
    with db_session() as conn:
        rows = [
            dict(r)
            for r in conn.execute(
                """
                SELECT lead_id, full_name, company, industry, lead_source, pipeline_stage,
                       lead_status, conversion_status, conversion_probability, lead_priority,
                       predicted_conversion, website_visits, time_on_website, email_engagement
                FROM leads
                ORDER BY conversion_probability DESC
                """
            ).fetchall()
        ]
    for r in rows:
        r["predicted_conversion"] = bool(r["predicted_conversion"])
        r["conversion_percentage"] = round(float(r["conversion_probability"]) * 100.0, 1)

    high = sum(1 for r in rows if r["lead_priority"] == "High")
    med = sum(1 for r in rows if r["lead_priority"] == "Medium")
    low = sum(1 for r in rows if r["lead_priority"] == "Low")
    return {
        "items": rows,
        "total": len(rows),
        "priority_counts": {"High": high, "Medium": med, "Low": low},
    }


@router.post("/rescore-all")
def rescore_all_leads() -> Dict[str, Any]:
    """Recompute XGBoost conversion probabilities for every lead in SQLite."""
    count = rescore_all_leads_in_db()
    return {"rescored_count": count}


@router.post("/simulate")
def simulate_what_if_score(payload: WhatIfScoreRequest) -> Dict[str, Any]:
    """Run live XGBoost predict_proba on custom lead attributes."""
    lead_dict = payload.model_dump()
    score = predict_lead_score(lead_dict)
    return {
        **score,
        "model": "XGBoost (n_estimators=200, max_depth=6, lr=0.1)",
    }
