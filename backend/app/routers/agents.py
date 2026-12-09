"""AI Agent DAG Orchestration API endpoints."""

import json
from typing import Any, Dict

from fastapi import APIRouter, HTTPException

from app.agent_engine import DAG_EDGES, run_agent_workflow
from app.database import db_session
from app.schemas import WorkflowRunRequest

router = APIRouter(prefix="/api/agents", tags=["AI Agents"])


@router.get("/topology")
def get_dag_topology() -> Dict[str, Any]:
    """Return the 6-stage simulated agent DAG topology and lead selector options."""
    with db_session() as conn:
        leads = [
            dict(r)
            for r in conn.execute(
                "SELECT lead_id, full_name, company, pipeline_stage, verification_status, conversion_probability FROM leads ORDER BY id ASC LIMIT 50"
            ).fetchall()
        ]
        runs = [
            {
                "run_id": r["run_id"],
                "target_lead_id": r["target_lead_id"],
                "scenario_name": r["scenario_name"],
                "status": r["status"],
                "started_at": r["started_at"],
                "completed_at": r["completed_at"],
                "nodes": json.loads(r["nodes_json"]),
                "logs": json.loads(r["logs_json"]),
            }
            for r in conn.execute("SELECT * FROM workflow_runs ORDER BY id DESC LIMIT 20").fetchall()
        ]
    return {
        "stages": [
            "Lead Discovery",
            "Verification",
            "Contact",
            "Nurturing",
            "Conversion",
            "Onboarding",
        ],
        "edges": DAG_EDGES,
        "available_leads": leads,
        "recent_runs": runs,
        "simulated_notice": "Simulated orchestration engine — no external email, voice, or LLM calls.",
    }


@router.post("/run")
def execute_workflow(payload: WorkflowRunRequest) -> Dict[str, Any]:
    """Execute the 6-stage AI Agent DAG workflow against a selected or newly discovered lead."""
    try:
        return run_agent_workflow(
            lead_id=payload.lead_id,
            discover_new_lead=payload.discover_new_lead,
            simulate_failure=payload.simulate_failure,
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
