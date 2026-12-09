"""Lead Management CRUD, stage updates, and detailed inspection APIs."""

import json
from datetime import datetime
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, Query

from app.agent_engine import generate_lead_recommendations
from app.config import PIPELINE_STAGES
from app.database import db_session
from app.ml_engine import predict_lead_score
from app.schemas import LeadCreate, LeadStageUpdate, LeadUpdate

router = APIRouter(prefix="/api/leads", tags=["Leads"])


def _row_to_lead_dict(row) -> Dict[str, Any]:
    d = dict(row)
    d["missing_fields"] = json.loads(d.pop("missing_fields_json", "[]") or "[]")
    d["communication_history"] = json.loads(d.pop("communication_history_json", "[]") or "[]")
    d["predicted_conversion"] = bool(d.get("predicted_conversion", 0))
    return d


@router.get("")
def list_leads(
    search: Optional[str] = None,
    status: Optional[str] = None,
    stage: Optional[str] = None,
    source: Optional[str] = None,
    industry: Optional[str] = None,
    priority: Optional[str] = None,
    sort_by: str = Query(default="created_date"),
    sort_dir: str = Query(default="desc"),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=15, ge=1, le=200),
) -> Dict[str, Any]:
    """List leads with search, multi-facet filtering, sorting, and pagination."""
    allowed_sort = {
        "created_date": "created_date",
        "conversion_probability": "conversion_probability",
        "full_name": "full_name",
        "company": "company",
        "website_visits": "website_visits",
        "lead_id": "lead_id",
    }
    sort_col = allowed_sort.get(sort_by, "created_date")
    order_dir = "ASC" if sort_dir.lower() == "asc" else "DESC"

    clauses: List[str] = []
    params: List[Any] = []

    if search:
        q = f"%{search.strip()}%"
        clauses.append("(lead_id LIKE ? OR full_name LIKE ? OR company LIKE ? OR email LIKE ?)")
        params.extend([q, q, q, q])
    if status:
        clauses.append("lead_status = ?")
        params.append(status)
    if stage:
        clauses.append("pipeline_stage = ?")
        params.append(stage)
    if source:
        clauses.append("lead_source = ?")
        params.append(source)
    if industry:
        clauses.append("industry = ?")
        params.append(industry)
    if priority:
        clauses.append("lead_priority = ?")
        params.append(priority)

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""

    with db_session() as conn:
        total = conn.execute(f"SELECT COUNT(*) FROM leads {where_sql}", params).fetchone()[0]
        offset = (page - 1) * page_size
        rows = conn.execute(
            f"SELECT * FROM leads {where_sql} ORDER BY {sort_col} {order_dir}, id DESC LIMIT ? OFFSET ?",
            [*params, page_size, offset],
        ).fetchall()

        # Filter facets for dropdowns
        sources = [r[0] for r in conn.execute("SELECT DISTINCT lead_source FROM leads ORDER BY lead_source").fetchall()]
        industries = [r[0] for r in conn.execute("SELECT DISTINCT industry FROM leads ORDER BY industry").fetchall()]

    return {
        "items": [_row_to_lead_dict(r) for r in rows],
        "total": total,
        "page": page,
        "page_size": page_size,
        "total_pages": max(1, (total + page_size - 1) // page_size),
        "facets": {
            "sources": sources,
            "industries": industries,
            "stages": PIPELINE_STAGES,
        },
    }


@router.get("/{lead_id}")
def get_lead_detail(lead_id: str) -> Dict[str, Any]:
    """Return full Lead Detail View data: profile, activities, conversations, sentiment history, ML score & AI recs."""
    with db_session() as conn:
        row = conn.execute("SELECT * FROM leads WHERE lead_id = ?", (lead_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail=f"Lead {lead_id} not found")
        lead = _row_to_lead_dict(row)

        activities = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM lead_activities WHERE lead_id = ? ORDER BY created_at DESC",
                (lead_id,),
            ).fetchall()
        ]
        conv_rows = conn.execute(
            "SELECT * FROM conversations WHERE lead_id = ? ORDER BY conversation_date DESC",
            (lead_id,),
        ).fetchall()

    conversations = []
    sentiment_history = []
    for c in conv_rows:
        cd = dict(c)
        cd["transcript"] = json.loads(cd.pop("transcript_json", "[]"))
        cd["key_points"] = json.loads(cd.pop("key_points_json", "[]"))
        cd["buying_signals"] = json.loads(cd.pop("buying_signals_json", "[]"))
        cd["objections"] = json.loads(cd.pop("objections_json", "[]"))
        cd["follow_up_recommendations"] = json.loads(cd.pop("follow_up_recommendations_json", "[]"))
        cd["is_simulated"] = bool(cd.get("is_simulated", 1))
        conversations.append(cd)
        sentiment_history.append(
            {
                "conversation_id": cd["conversation_id"],
                "date": cd["conversation_date"],
                "sentiment": cd["sentiment_label"],
                "polarity_score": cd["polarity_score"],
            }
        )

    agent_activities = [a for a in activities if "Agent" in a.get("actor", "")]
    ai_recommendations = generate_lead_recommendations(lead, conversations)

    return {
        "lead": lead,
        "activities": activities,
        "conversations": conversations,
        "sentiment_history": sentiment_history,
        "ai_recommendations": ai_recommendations,
        "agent_activities": agent_activities,
    }


@router.post("", status_code=201)
def create_lead(payload: LeadCreate) -> Dict[str, Any]:
    """Create a new lead, verify completeness, score via trained XGBoost model, and store in SQLite."""
    now_iso = datetime.utcnow().isoformat() + "Z"
    created_date = payload.created_date or datetime.utcnow().strftime("%Y-%m-%d")

    lead_dict = payload.model_dump()
    missing = [f for f in ["email", "phone", "company", "industry"] if not str(lead_dict.get(f, "")).strip()]
    verification_status = "Incomplete" if missing else "Verified"
    score = predict_lead_score(lead_dict)

    with db_session() as conn:
        max_id = conn.execute("SELECT COALESCE(MAX(id), 0) FROM leads").fetchone()[0]
        lead_id = f"LD-{1001 + int(max_id) + 100}"
        while conn.execute("SELECT 1 FROM leads WHERE lead_id = ?", (lead_id,)).fetchone():
            max_id += 1
            lead_id = f"LD-{1001 + int(max_id) + 100}"

        comm_history = [
            {
                "date": created_date,
                "channel": "Manual Entry",
                "summary": f"Lead created via CRM interface ({payload.lead_source}).",
                "outcome": "Active",
            }
        ]
        conn.execute(
            """
            INSERT INTO leads (
                lead_id, full_name, company, email, phone, industry, country, city,
                lead_source, company_size, website_visits, page_views, time_on_website,
                email_engagement, previous_interactions, lead_status, pipeline_stage,
                conversion_status, assigned_sales_rep, created_date, verification_status,
                missing_fields_json, communication_history_json, conversion_probability,
                lead_priority, predicted_conversion, occupation, lead_origin, last_activity,
                tags, lead_quality, asymmetrique_activity_score, asymmetrique_profile_score, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                lead_id,
                payload.full_name,
                payload.company,
                payload.email,
                payload.phone,
                payload.industry,
                payload.country,
                payload.city,
                payload.lead_source,
                payload.company_size,
                payload.website_visits,
                payload.page_views,
                payload.time_on_website,
                payload.email_engagement,
                payload.previous_interactions,
                payload.lead_status,
                payload.pipeline_stage,
                payload.conversion_status,
                payload.assigned_sales_rep,
                created_date,
                verification_status,
                json.dumps(missing),
                json.dumps(comm_history),
                score["conversion_probability"],
                score["lead_priority"],
                int(score["predicted_conversion"]),
                payload.occupation,
                payload.lead_origin,
                payload.last_activity,
                payload.tags,
                payload.lead_quality,
                payload.asymmetrique_activity_score,
                payload.asymmetrique_profile_score,
                now_iso,
            ),
        )
        conn.execute(
            "INSERT INTO lead_activities (lead_id, activity_type, description, actor, created_at) VALUES (?, ?, ?, ?, ?)",
            (
                lead_id,
                "Lead Created",
                f"Created lead {payload.full_name} ({payload.company}); initial XGBoost score {score['conversion_percentage']}%.",
                "CRM User",
                now_iso,
            ),
        )
        created_row = conn.execute("SELECT * FROM leads WHERE lead_id = ?", (lead_id,)).fetchone()
    return _row_to_lead_dict(created_row)


@router.put("/{lead_id}")
def update_lead(lead_id: str, payload: LeadUpdate) -> Dict[str, Any]:
    """Update lead fields, recompute XGBoost conversion score, and log activity."""
    updates = payload.model_dump(exclude_unset=True)
    if not updates:
        raise HTTPException(status_code=400, detail="No fields provided for update")

    now_iso = datetime.utcnow().isoformat() + "Z"
    with db_session() as conn:
        row = conn.execute("SELECT * FROM leads WHERE lead_id = ?", (lead_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail=f"Lead {lead_id} not found")
        current = dict(row)
        current.update(updates)

        # Keep conversion_status and lead_status consistent when stage changes to Conversion/Onboarding
        if updates.get("pipeline_stage") in ("Conversion", "Onboarding") and "conversion_status" not in updates:
            pass
        if updates.get("conversion_status") == "Converted":
            current["lead_status"] = "Converted"
        elif updates.get("lead_status") == "Converted":
            current["conversion_status"] = "Converted"

        missing = [f for f in ["email", "phone", "company", "industry"] if not str(current.get(f, "")).strip()]
        current["verification_status"] = "Incomplete" if missing else "Verified"
        current["missing_fields_json"] = json.dumps(missing)

        score = predict_lead_score(current)
        current["conversion_probability"] = score["conversion_probability"]
        current["lead_priority"] = score["lead_priority"]
        current["predicted_conversion"] = int(score["predicted_conversion"])
        current["updated_at"] = now_iso

        conn.execute(
            """
            UPDATE leads SET
                full_name = :full_name, company = :company, email = :email, phone = :phone,
                industry = :industry, country = :country, city = :city, lead_source = :lead_source,
                company_size = :company_size, website_visits = :website_visits, page_views = :page_views,
                time_on_website = :time_on_website, email_engagement = :email_engagement,
                previous_interactions = :previous_interactions, lead_status = :lead_status,
                pipeline_stage = :pipeline_stage, conversion_status = :conversion_status,
                assigned_sales_rep = :assigned_sales_rep, verification_status = :verification_status,
                missing_fields_json = :missing_fields_json, conversion_probability = :conversion_probability,
                lead_priority = :lead_priority, predicted_conversion = :predicted_conversion,
                occupation = :occupation, lead_origin = :lead_origin, last_activity = :last_activity,
                tags = :tags, lead_quality = :lead_quality,
                asymmetrique_activity_score = :asymmetrique_activity_score,
                asymmetrique_profile_score = :asymmetrique_profile_score, updated_at = :updated_at
            WHERE lead_id = :lead_id
            """,
            current,
        )
        conn.execute(
            "INSERT INTO lead_activities (lead_id, activity_type, description, actor, created_at) VALUES (?, ?, ?, ?, ?)",
            (
                lead_id,
                "Lead Updated",
                f"Updated lead attributes; re-scored probability = {score['conversion_percentage']}% ({score['lead_priority']}).",
                "CRM User",
                now_iso,
            ),
        )
        updated_row = conn.execute("SELECT * FROM leads WHERE lead_id = ?", (lead_id,)).fetchone()
    return _row_to_lead_dict(updated_row)


@router.patch("/{lead_id}/stage")
def update_lead_stage(lead_id: str, payload: LeadStageUpdate) -> Dict[str, Any]:
    """Manually change a lead's pipeline stage and update status/dashboard metrics."""
    if payload.pipeline_stage not in PIPELINE_STAGES:
        raise HTTPException(status_code=400, detail=f"Invalid stage. Must be one of {PIPELINE_STAGES}")

    now_iso = datetime.utcnow().isoformat() + "Z"
    with db_session() as conn:
        row = conn.execute("SELECT * FROM leads WHERE lead_id = ?", (lead_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail=f"Lead {lead_id} not found")
        old_stage = row["pipeline_stage"]
        conv_status = row["conversion_status"]
        lead_status = row["lead_status"]
        if payload.pipeline_stage in ("Conversion", "Onboarding"):
            conv_status = "Converted"
            lead_status = "Converted"
        elif payload.pipeline_stage == "Nurturing" and lead_status == "New":
            lead_status = "Nurturing"
        elif payload.pipeline_stage == "Contact" and lead_status == "New":
            lead_status = "Contacted"

        conn.execute(
            """
            UPDATE leads
            SET pipeline_stage = ?, conversion_status = ?, lead_status = ?, updated_at = ?
            WHERE lead_id = ?
            """,
            (payload.pipeline_stage, conv_status, lead_status, now_iso, lead_id),
        )
        conn.execute(
            "INSERT INTO lead_activities (lead_id, activity_type, description, actor, created_at) VALUES (?, ?, ?, ?, ?)",
            (
                lead_id,
                "Stage Changed",
                f"Pipeline stage manually updated from '{old_stage}' to '{payload.pipeline_stage}'.",
                "CRM User",
                now_iso,
            ),
        )
        updated = conn.execute("SELECT * FROM leads WHERE lead_id = ?", (lead_id,)).fetchone()
    return _row_to_lead_dict(updated)


@router.delete("/{lead_id}")
def delete_lead(lead_id: str) -> Dict[str, Any]:
    """Delete a lead from the local SQLite database."""
    with db_session() as conn:
        res = conn.execute("DELETE FROM leads WHERE lead_id = ?", (lead_id,))
        if res.rowcount == 0:
            raise HTTPException(status_code=404, detail=f"Lead {lead_id} not found")
    return {"deleted": True, "lead_id": lead_id}
