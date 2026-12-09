"""Conversational Intelligence API endpoints."""

import json
from collections import Counter
from typing import Any, Dict, Optional

from fastapi import APIRouter, HTTPException

from app.config import SENTIMENT_CLASSES, SENTIMENT_DISTRIBUTION
from app.database import db_session

router = APIRouter(prefix="/api/conversations", tags=["Conversations"])


def _row_to_conv(row) -> Dict[str, Any]:
    d = dict(row)
    d["transcript"] = json.loads(d.pop("transcript_json", "[]"))
    d["key_points"] = json.loads(d.pop("key_points_json", "[]"))
    d["buying_signals"] = json.loads(d.pop("buying_signals_json", "[]"))
    d["objections"] = json.loads(d.pop("objections_json", "[]"))
    d["follow_up_recommendations"] = json.loads(d.pop("follow_up_recommendations_json", "[]"))
    d["is_simulated"] = bool(d.get("is_simulated", 1))
    return d


@router.get("")
def list_conversations(
    sentiment: Optional[str] = None,
    search: Optional[str] = None,
) -> Dict[str, Any]:
    """Return simulated conversations joined with lead info and sentiment distribution stats."""
    with db_session() as conn:
        all_rows = conn.execute(
            """
            SELECT c.*, l.full_name AS lead_name, l.company AS lead_company, l.industry AS lead_industry
            FROM conversations c
            LEFT JOIN leads l ON c.lead_id = l.lead_id
            ORDER BY c.conversation_date DESC
            """
        ).fetchall()

    all_convs = [_row_to_conv(r) for r in all_rows]
    total_all = len(all_convs)
    sent_counts = Counter(c["sentiment_label"] for c in all_convs)
    distribution = [
        {
            "sentiment": cls,
            "count": sent_counts.get(cls, 0),
            "actual_pct": round((sent_counts.get(cls, 0) / max(total_all, 1)) * 100.0, 1),
            "paper_target_pct": round(SENTIMENT_DISTRIBUTION[cls] * 100.0, 1),
        }
        for cls in SENTIMENT_CLASSES
    ]
    mean_polarity = round(
        sum(float(c["polarity_score"]) for c in all_convs) / max(total_all, 1),
        3,
    )

    filtered = all_convs
    if sentiment and sentiment != "All":
        filtered = [c for c in filtered if c["sentiment_label"] == sentiment]
    if search:
        q = search.strip().lower()
        filtered = [
            c
            for c in filtered
            if q in c["conversation_id"].lower()
            or q in (c.get("lead_name") or "").lower()
            or q in (c.get("lead_company") or "").lower()
            or q in c["summary"].lower()
        ]

    return {
        "items": filtered,
        "total": len(filtered),
        "overall_total": total_all,
        "mean_polarity": mean_polarity,
        "distribution": distribution,
        "all_simulated_notice": "All conversations and sentiment analyses are simulated locally with no external channels.",
    }


@router.get("/{conversation_id}")
def get_conversation_detail(conversation_id: str) -> Dict[str, Any]:
    """Return full simulated conversation transcript and sentiment analysis."""
    with db_session() as conn:
        row = conn.execute(
            """
            SELECT c.*, l.full_name AS lead_name, l.company AS lead_company, l.industry AS lead_industry,
                   l.email AS lead_email, l.pipeline_stage AS lead_stage, l.conversion_probability AS lead_score
            FROM conversations c
            LEFT JOIN leads l ON c.lead_id = l.lead_id
            WHERE c.conversation_id = ?
            """,
            (conversation_id,),
        ).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail=f"Conversation {conversation_id} not found")
    return _row_to_conv(row)
