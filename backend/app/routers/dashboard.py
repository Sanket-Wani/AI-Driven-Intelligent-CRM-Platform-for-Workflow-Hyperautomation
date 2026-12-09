"""Overview Dashboard API endpoints."""

from collections import Counter, defaultdict
from typing import Any, Dict

from fastapi import APIRouter

from app.config import PIPELINE_STAGES
from app.database import db_session

router = APIRouter(prefix="/api/dashboard", tags=["Dashboard"])


@router.get("/overview")
def get_dashboard_overview() -> Dict[str, Any]:
    """Compute live KPI cards, pipeline funnel, trends, distributions, and agent activity from SQLite."""
    with db_session() as conn:
        leads = [dict(r) for r in conn.execute("SELECT * FROM leads").fetchall()]
        convs = [dict(r) for r in conn.execute("SELECT * FROM conversations").fetchall()]
        runs = [dict(r) for r in conn.execute("SELECT * FROM workflow_runs ORDER BY id DESC").fetchall()]
        activities = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM lead_activities ORDER BY created_at DESC LIMIT 20"
            ).fetchall()
        ]

    total_leads = len(leads)
    qualified_leads = sum(
        1 for l in leads if l["lead_status"] in ("Qualified", "Nurturing", "Converted")
    )
    converted_leads = sum(1 for l in leads if l["conversion_status"] == "Converted")
    conversion_rate = round((converted_leads / max(total_leads, 1)) * 100.0, 1)
    avg_lead_score = round(
        (sum(float(l["conversion_probability"]) for l in leads) / max(total_leads, 1)) * 100.0,
        1,
    )

    # Automated tasks count across workflow runs & logged agent actions
    import json
    completed_tasks = 0
    pending_tasks = 0
    failed_tasks = 0
    for r in runs:
        for node in json.loads(r["nodes_json"]):
            st = node.get("status", "Pending")
            if st == "Completed":
                completed_tasks += 1
            elif st == "Failed":
                failed_tasks += 1
            else:
                pending_tasks += 1

    # Funnel counts across the 6 paper stages
    stage_counts = Counter(l["pipeline_stage"] for l in leads)
    funnel = [
        {
            "stage": stage,
            "count": stage_counts.get(stage, 0),
            "percentage": round((stage_counts.get(stage, 0) / max(total_leads, 1)) * 100.0, 1),
        }
        for stage in PIPELINE_STAGES
    ]

    # Conversion trends aggregated by week/month prefix (YYYY-MM or weekly buckets)
    trend_map: Dict[str, Dict[str, int]] = defaultdict(lambda: {"total": 0, "converted": 0})
    for l in leads:
        # Bucket by YYYY-MM-DD week start (or YYYY-MM)
        dt_str = str(l["created_date"])[:7]
        trend_map[dt_str]["total"] += 1
        if l["conversion_status"] == "Converted":
            trend_map[dt_str]["converted"] += 1

    conversion_trends = [
        {
            "period": period,
            "new_leads": vals["total"],
            "converted_leads": vals["converted"],
            "conversion_rate": round((vals["converted"] / max(vals["total"], 1)) * 100.0, 1),
        }
        for period, vals in sorted(trend_map.items())
    ]

    # Distributions
    by_source = [
        {"name": k, "value": v}
        for k, v in Counter(l["lead_source"] for l in leads).most_common()
    ]
    by_industry = [
        {"name": k, "value": v}
        for k, v in Counter(l["industry"] for l in leads).most_common()
    ]
    by_status = [
        {"name": k, "value": v}
        for k, v in Counter(l["lead_status"] for l in leads).most_common()
    ]
    prob_bands = {"High (70-100%)": 0, "Medium (40-69%)": 0, "Low (0-39%)": 0}
    for l in leads:
        p = float(l["conversion_probability"])
        if p >= 0.70:
            prob_bands["High (70-100%)"] += 1
        elif p >= 0.40:
            prob_bands["Medium (40-69%)"] += 1
        else:
            prob_bands["Low (0-39%)"] += 1
    by_probability = [{"name": k, "value": v} for k, v in prob_bands.items()]

    return {
        "kpis": {
            "total_leads": total_leads,
            "qualified_leads": qualified_leads,
            "converted_leads": converted_leads,
            "conversion_rate": conversion_rate,
            "average_lead_score": avg_lead_score,
            "active_ai_agents": 6,
            "total_conversations": len(convs),
            "automated_tasks_completed": completed_tasks,
        },
        "funnel": funnel,
        "conversion_trends": conversion_trends,
        "distributions": {
            "by_source": by_source,
            "by_industry": by_industry,
            "by_status": by_status,
            "by_probability": by_probability,
        },
        "agent_activity": {
            "completed_tasks": completed_tasks,
            "pending_tasks": pending_tasks,
            "failed_tasks": failed_tasks,
            "total_runs": len(runs),
            "recent_activities": activities,
        },
        "is_synthetic_demo_data": True,
    }
