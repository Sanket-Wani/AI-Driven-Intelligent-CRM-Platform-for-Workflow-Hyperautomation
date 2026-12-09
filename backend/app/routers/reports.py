"""Analytics, Reports, Export (CSV/JSON/PDF), and Sales Pipeline Simulation API endpoints."""

import json
from typing import Any, Dict

import pandas as pd
from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import Response

from app.config import (
    DATA_DIR,
    PIPELINE_SIMULATION_PARADIGMS,
    PIPELINE_SPEEDUP_SCENARIOS,
)
from app.data_generator import ensure_datasets_generated
from app.reports import REPORT_TYPES, build_report, export_report_csv, export_report_pdf

router = APIRouter(prefix="/api/reports", tags=["Analytics & Reports"])


@router.get("/simulation")
def get_pipeline_simulation() -> Dict[str, Any]:
    """Return Appendix deployment simulation projections and DS-3 synthetic dataset breakdowns."""
    ensure_datasets_generated(force=False)
    ds3 = pd.read_csv(DATA_DIR / "ds3_pipeline.csv")

    paradigm_stats = []
    for p in PIPELINE_SIMULATION_PARADIGMS:
        sub = ds3[ds3["automation_paradigm"] == p["paradigm"]]
        paradigm_stats.append(
            {
                **p,
                "ds3_sample_count": int(len(sub)),
                "ds3_win_rate_pct": round(float(sub["won"].mean() * 100.0), 1) if len(sub) > 0 else 47.0,
                "ds3_avg_response_hours": round(float(sub["avg_response_hours"].mean()), 2) if len(sub) > 0 else 0.0,
            }
        )

    return {
        "disclaimer": "Parametric simulation projections based on paper appendix equations; not measured production outcomes.",
        "ds3_summary": {
            "total_records": int(len(ds3)),
            "features_count": int(ds3.shape[1] - 1),
            "won_rate_pct": round(float(ds3["won"].mean() * 100.0), 2),
            "avg_deal_value_usd": round(float(ds3["deal_value_usd"].mean()), 2),
        },
        "paradigms": paradigm_stats,
        "speedup_scenarios": PIPELINE_SPEEDUP_SCENARIOS,
    }


@router.get("/{report_type}")
def get_report(report_type: str) -> Dict[str, Any]:
    """Generate and return any of the 7 structured analytics reports."""
    if report_type not in REPORT_TYPES:
        raise HTTPException(status_code=404, detail=f"Unknown report type. Available: {REPORT_TYPES}")
    return build_report(report_type)


@router.get("/{report_type}/export")
def export_report(
    report_type: str,
    format: str = Query(default="csv", pattern="^(csv|json|pdf)$"),
):
    """Export any of the 7 reports as downloadable CSV, JSON, or PDF."""
    if report_type not in REPORT_TYPES:
        raise HTTPException(status_code=404, detail=f"Unknown report type. Available: {REPORT_TYPES}")
    report = build_report(report_type)
    filename_base = f"crm_research_{report_type}"

    if format == "csv":
        csv_text = export_report_csv(report)
        return Response(
            content=csv_text,
            media_type="text/csv",
            headers={"Content-Disposition": f'attachment; filename="{filename_base}.csv"'},
        )
    if format == "json":
        json_text = json.dumps(report, indent=2)
        return Response(
            content=json_text,
            media_type="application/json",
            headers={"Content-Disposition": f'attachment; filename="{filename_base}.json"'},
        )
    pdf_bytes = export_report_pdf(report)
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{filename_base}.pdf"'},
    )
