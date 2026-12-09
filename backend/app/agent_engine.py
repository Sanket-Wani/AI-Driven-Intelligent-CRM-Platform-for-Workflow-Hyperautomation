"""Simulated 6-stage AI Agent DAG Orchestration engine and deterministic CRM reasoning."""

import json
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional

import numpy as np

from app.config import RANDOM_SEED, SENTIMENT_POLARITY_RANGES
from app.database import db_session
from app.ml_engine import predict_lead_score

DAG_EDGES = [
    {"from": "discovery", "to": "verification", "label": "Stage 1 -> 2"},
    {"from": "verification", "to": "email", "label": "Verified Outreach"},
    {"from": "verification", "to": "voice", "label": "Verified Voice"},
    {"from": "email", "to": "followup", "label": "Email Activity"},
    {"from": "voice", "to": "followup", "label": "Transcript & Sentiment"},
    {"from": "followup", "to": "onboarding", "label": "Score & Convert"},
]


def generate_lead_recommendations(lead: Dict[str, Any], conversations: List[Dict[str, Any]]) -> List[str]:
    """Generate deterministic simulated AI recommendations based on lead metrics, stage, and sentiment."""
    recs: List[str] = []
    prob = float(lead.get("conversion_probability", 0.5))
    stage = lead.get("pipeline_stage", "Lead Discovery")
    email_eng = float(lead.get("email_engagement", 0.0))
    visits = int(lead.get("website_visits", 0))
    missing = lead.get("missing_fields", [])
    if isinstance(missing, str):
        try:
            missing = json.loads(missing)
        except Exception:
            missing = []

    if missing:
        recs.append(f"Data Completeness Alert: Enrich missing fields ({', '.join(missing)}) via Verification Agent before scheduling outbound calls.")

    if conversations:
        latest_conv = conversations[0]
        sent = latest_conv.get("sentiment_label", "Neutral")
        pol = float(latest_conv.get("polarity_score", 0.0))
        if sent in ("Angry", "Frustrated"):
            recs.append(f"Sentiment Escalation ({sent}, {pol:+.2f}): Pause automated cadence and route to Senior Account Manager for de-escalation.")
        elif sent == "Positive":
            recs.append(f"High Conversational Momentum ({sent}, {pol:+.2f}): Fast-track enterprise pricing proposal and executive demo.")
        else:
            recs.append(f"Conversational State ({sent}, {pol:+.2f}): Deliver case study tailored to {lead.get('industry', 'B2B')} vertical.")
    else:
        recs.append("No simulated conversation recorded yet: Trigger Voice Agent or Email Agent to capture conversational signals.")

    if prob >= 0.70:
        recs.append(f"High Predicted Conversion ({prob * 100:.1f}%): Prioritize immediate human-in-the-loop closing sequence or Onboarding prep.")
    elif prob >= 0.40:
        recs.append(f"Moderate Conversion Propensity ({prob * 100:.1f}%): Maintain multi-touch nurturing sequence focusing on ROI benchmarks.")
    else:
        recs.append(f"Low Conversion Propensity ({prob * 100:.1f}%): Keep in low-cost automated nurturing; monitor website revisit triggers.")

    if email_eng < 0.30 and visits >= 4:
        recs.append("Channel Shift Signal: High website activity but low email engagement — test simulated voice outreach or in-app chat.")
    if stage == "Onboarding":
        recs.append("Onboarding Active: Verify workspace provisioning checklist and schedule 14-day adoption review.")

    return recs


def _create_discovered_lead(conn) -> Dict[str, Any]:
    """Create a fresh synthetic B2B lead via simulated Lead Discovery Agent."""
    max_row = conn.execute("SELECT COUNT(*) FROM leads").fetchone()[0]
    next_num = 1001 + int(max_row) + 1
    lead_id = f"LD-{next_num}"
    rng = np.random.default_rng(RANDOM_SEED + next_num)

    first_names = ["Elena", "Vikram", "Claire", "Mateo", "Hannah", "Rohan"]
    last_names = ["Vance", "Kapoor", "Mercer", "Silva", "Keller", "Joshi"]
    companies = ["Stratos Cloud", "Aether Analytics", "Cobalt Systems", "Meridian AI", "Lumen Dynamics"]
    industries = ["Technology", "Financial Services", "Healthcare", "Manufacturing", "Consulting"]
    sources = ["Organic Search", "Partner Referral", "Google", "Olark Chat"]

    fn = str(rng.choice(first_names))
    ln = str(rng.choice(last_names))
    comp = f"{rng.choice(companies)} #{next_num % 100}"
    now_iso = datetime.utcnow().isoformat() + "Z"
    today = datetime.utcnow().strftime("%Y-%m-%d")

    lead = {
        "lead_id": lead_id,
        "full_name": f"{fn} {ln}",
        "company": comp,
        "email": f"{fn.lower()}.{ln.lower()}@{comp.lower().replace(' ', '').replace('#', '')}.example.com",
        "phone": f"+1-555-{int(rng.integers(200, 999))}-{int(rng.integers(1000, 9999))}",
        "industry": str(rng.choice(industries)),
        "country": "United States",
        "city": "San Francisco",
        "lead_source": str(rng.choice(sources)),
        "company_size": "201-500",
        "website_visits": int(rng.integers(4, 14)),
        "page_views": int(rng.integers(8, 30)),
        "time_on_website": int(rng.integers(520, 1450)),
        "email_engagement": float(np.round(rng.uniform(0.45, 0.88), 2)),
        "previous_interactions": 1,
        "lead_status": "New",
        "pipeline_stage": "Lead Discovery",
        "conversion_status": "Not Converted",
        "assigned_sales_rep": "Maya Lin",
        "created_date": today,
        "verification_status": "Pending",
        "missing_fields_json": "[]",
        "communication_history_json": json.dumps(
            [{"date": today, "channel": "Discovery Feed", "summary": "Captured by simulated Lead Discovery Agent.", "outcome": "Ingested"}]
        ),
        "conversion_probability": 0.5,
        "lead_priority": "Medium",
        "predicted_conversion": 0,
        "occupation": "Working Professional",
        "lead_origin": "Landing Page Submission",
        "last_activity": "Page Visited on Website",
        "tags": "Will revert after reading the email",
        "lead_quality": "High in Relevance",
        "asymmetrique_activity_score": 15.5,
        "asymmetrique_profile_score": 17.0,
        "updated_at": now_iso,
    }
    score = predict_lead_score(lead)
    lead["conversion_probability"] = score["conversion_probability"]
    lead["lead_priority"] = score["lead_priority"]
    lead["predicted_conversion"] = int(score["predicted_conversion"])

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
        ) VALUES (
            :lead_id, :full_name, :company, :email, :phone, :industry, :country, :city,
            :lead_source, :company_size, :website_visits, :page_views, :time_on_website,
            :email_engagement, :previous_interactions, :lead_status, :pipeline_stage,
            :conversion_status, :assigned_sales_rep, :created_date, :verification_status,
            :missing_fields_json, :communication_history_json, :conversion_probability,
            :lead_priority, :predicted_conversion, :occupation, :lead_origin, :last_activity,
            :tags, :lead_quality, :asymmetrique_activity_score, :asymmetrique_profile_score, :updated_at
        )
        """,
        lead,
    )
    return lead


def run_agent_workflow(
    lead_id: Optional[str] = None,
    discover_new_lead: bool = False,
    simulate_failure: bool = False,
) -> Dict[str, Any]:
    """
    Execute the 6-stage simulated AI Agent DAG workflow:
    1. Lead Discovery Agent -> 2. Verification Agent -> 3. Email & Voice Agents
    -> 4. Follow-up Agent (triggers XGBoost scoring) -> 5. Conversion -> 6. Onboarding Agent.
    """
    run_id = f"WF-{uuid.uuid4().hex[:6].upper()}"
    started_at = datetime.utcnow().isoformat() + "Z"
    logs: List[Dict[str, str]] = []

    def log(node: str, level: str, message: str) -> None:
        logs.append(
            {
                "timestamp": datetime.utcnow().isoformat() + "Z",
                "node": node,
                "level": level,
                "message": message,
            }
        )

    with db_session() as conn:
        # Step 1: Lead Discovery Agent
        if discover_new_lead or not lead_id:
            if discover_new_lead:
                lead = _create_discovered_lead(conn)
                discovery_msg = f"Discovered & created synthetic lead {lead['lead_id']} ({lead['full_name']} @ {lead['company']}) from {lead['lead_source']}."
            else:
                row = conn.execute("SELECT * FROM leads ORDER BY id ASC LIMIT 1").fetchone()
                if not row:
                    lead = _create_discovered_lead(conn)
                else:
                    lead = dict(row)
                discovery_msg = f"Selected lead {lead['lead_id']} ({lead['full_name']} @ {lead['company']}) from {lead['lead_source']}."
        else:
            row = conn.execute("SELECT * FROM leads WHERE lead_id = ?", (lead_id,)).fetchone()
            if not row:
                raise ValueError(f"Lead {lead_id} not found.")
            lead = dict(row)
            discovery_msg = f"Loaded target lead {lead['lead_id']} ({lead['full_name']} @ {lead['company']}) into workflow."

        target_lid = lead["lead_id"]
        log("discovery", "INFO", discovery_msg)
        conn.execute(
            "INSERT INTO lead_activities (lead_id, activity_type, description, actor, created_at) VALUES (?, ?, ?, ?, ?)",
            (target_lid, "Agent Execution", discovery_msg, "Lead Discovery Agent", datetime.utcnow().isoformat() + "Z"),
        )

        discovery_node = {
            "id": "discovery",
            "name": "Lead Discovery Agent",
            "stage": "Lead Discovery",
            "status": "Completed",
            "duration_ms": 135,
            "summary": discovery_msg,
            "output": {"lead_id": target_lid, "lead_source": lead["lead_source"], "company": lead["company"]},
        }

        # Step 2: Verification Agent
        required_fields = ["full_name", "company", "email", "phone", "industry", "company_size"]
        missing = [f for f in required_fields if not str(lead.get(f, "")).strip()]

        if simulate_failure or (missing and not discover_new_lead):
            fail_reason = (
                "Simulated validation check failed: missing phone/verification consent."
                if simulate_failure
                else f"Incomplete CRM fields detected: {', '.join(missing)}."
            )
            log("verification", "ERROR", fail_reason)
            conn.execute(
                "UPDATE leads SET verification_status = ?, missing_fields_json = ?, updated_at = ? WHERE lead_id = ?",
                ("Failed" if simulate_failure else "Incomplete", json.dumps(missing or ["phone"]), datetime.utcnow().isoformat() + "Z", target_lid),
            )
            conn.execute(
                "INSERT INTO lead_activities (lead_id, activity_type, description, actor, created_at) VALUES (?, ?, ?, ?, ?)",
                (target_lid, "Agent Failure", fail_reason, "Verification Agent", datetime.utcnow().isoformat() + "Z"),
            )

            nodes = [
                discovery_node,
                {
                    "id": "verification",
                    "name": "Verification Agent",
                    "stage": "Verification",
                    "status": "Failed",
                    "duration_ms": 92,
                    "summary": fail_reason,
                    "output": {"verification_status": "Failed", "missing_fields": missing or ["phone"]},
                },
                {"id": "email", "name": "Email Agent", "stage": "Contact", "status": "Pending", "duration_ms": 0, "summary": "Blocked by Verification failure.", "output": {}},
                {"id": "voice", "name": "Voice Agent", "stage": "Contact", "status": "Pending", "duration_ms": 0, "summary": "Blocked by Verification failure.", "output": {}},
                {"id": "followup", "name": "Follow-up Agent", "stage": "Nurturing", "status": "Pending", "duration_ms": 0, "summary": "Awaiting contact stage.", "output": {}},
                {"id": "onboarding", "name": "Onboarding Agent", "stage": "Onboarding", "status": "Pending", "duration_ms": 0, "summary": "Awaiting conversion.", "output": {}},
            ]
            completed_at = datetime.utcnow().isoformat() + "Z"
            conn.execute(
                """
                INSERT INTO workflow_runs (run_id, target_lead_id, scenario_name, status, started_at, completed_at, nodes_json, logs_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (run_id, target_lid, f"DAG Pipeline for {lead['company']}", "Failed", started_at, completed_at, json.dumps(nodes), json.dumps(logs)),
            )
            return {
                "run_id": run_id,
                "target_lead_id": target_lid,
                "status": "Failed",
                "started_at": started_at,
                "completed_at": completed_at,
                "nodes": nodes,
                "edges": DAG_EDGES,
                "logs": logs,
            }

        verif_msg = f"All {len(required_fields)} mandatory B2B fields verified for {lead['company']}."
        log("verification", "INFO", verif_msg)
        conn.execute(
            "UPDATE leads SET verification_status = 'Verified', missing_fields_json = '[]', pipeline_stage = 'Verification', updated_at = ? WHERE lead_id = ?",
            (datetime.utcnow().isoformat() + "Z", target_lid),
        )
        verification_node = {
            "id": "verification",
            "name": "Verification Agent",
            "stage": "Verification",
            "status": "Completed",
            "duration_ms": 112,
            "summary": verif_msg,
            "output": {"verification_status": "Verified", "checked_fields": required_fields},
        }

        # Step 3A: Email Agent (Simulated)
        subject = f"Workflow Hyperautomation Benchmark for {lead['company']}"
        email_body = (
            f"Hi {lead['full_name'].split()[0]},\n\n"
            f"Noticed your team at {lead['company']} exploring {lead['industry']} automation. "
            f"Our research-backed 6-stage orchestration reduces mean sales cycle from 26.1 days to 3.3 days "
            f"while gating conversational sentiment via Bonferroni-validated scoring.\n\n"
            f"Would Thursday work for a 15-minute technical walkthrough?\nBest,\n{lead['assigned_sales_rep']} (Simulated Email Agent)"
        )
        email_msg = f"Generated simulated outreach email ('{subject}') and updated communication history."
        log("email", "INFO", email_msg)

        comm_hist = json.loads(lead.get("communication_history_json") or "[]")
        comm_hist.append(
            {
                "date": datetime.utcnow().strftime("%Y-%m-%d"),
                "channel": "Simulated Email",
                "summary": subject,
                "outcome": "Delivered (Simulated)",
            }
        )
        new_email_eng = min(0.98, round(float(lead.get("email_engagement", 0.45)) + 0.08, 2))
        new_prev_inter = int(lead.get("previous_interactions", 0)) + 1

        email_node = {
            "id": "email",
            "name": "Email Agent",
            "stage": "Contact",
            "status": "Completed",
            "duration_ms": 168,
            "summary": email_msg,
            "output": {"subject": subject, "body_preview": email_body, "simulated": True},
        }

        # Step 3B: Voice Agent (Simulated conversation + sentiment)
        score_preview = predict_lead_score(lead)["conversion_probability"]
        if score_preview >= 0.55:
            sent_label = "Positive"
            intent = "High"
            signals = ["Asked about pilot deployment timeline", "Confirmed executive sponsorship"]
            objections = ["Needs CSV export compatibility"]
        elif score_preview >= 0.30:
            sent_label = "Neutral"
            intent = "Medium"
            signals = ["Requested technical brief"]
            objections = ["Budget review scheduled next month"]
        else:
            sent_label = "Negative"
            intent = "Low"
            signals = []
            objections = ["Limited engineering bandwidth this quarter"]

        low_p, high_p = SENTIMENT_POLARITY_RANGES[sent_label]
        rng = np.random.default_rng(RANDOM_SEED + len(comm_hist) + int(score_preview * 1000))
        polarity = float(np.round(rng.uniform(low_p, high_p), 3))
        conv_id = f"CONV-{uuid.uuid4().hex[:5].upper()}"
        transcript = [
            {"speaker": lead["assigned_sales_rep"], "role": "rep", "text": f"Hi {lead['full_name']}, calling regarding {lead['company']}'s workflow inquiry.", "timestamp": "00:00:18"},
            {"speaker": lead["full_name"], "role": "lead", "text": "Thanks for reaching out. We are evaluating ways to cut manual lead qualification latency.", "timestamp": "00:01:05"},
            {"speaker": lead["assigned_sales_rep"], "role": "rep", "text": "Our predictive XGBoost pipeline scores leads immediately after verification and routes high-intent accounts.", "timestamp": "00:02:10"},
            {"speaker": lead["full_name"], "role": "lead", "text": "Please send over the ROI breakdown and pilot checklist." if sent_label == "Positive" else "Send the technical specs by email and our ops team will review.", "timestamp": "00:03:22"},
        ]

        conn.execute(
            """
            INSERT INTO conversations (
                conversation_id, lead_id, sales_rep, conversation_date, duration_minutes,
                channel, transcript_json, sentiment_label, polarity_score, summary,
                key_points_json, buying_intent, buying_signals_json, objections_json,
                follow_up_recommendations_json, is_simulated
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1)
            """,
            (
                conv_id,
                target_lid,
                lead["assigned_sales_rep"],
                datetime.utcnow().strftime("%Y-%m-%d %H:%M"),
                11,
                "Simulated Voice Agent Call",
                json.dumps(transcript),
                sent_label,
                polarity,
                f"Simulated Voice Agent discovery call with {lead['full_name']} ({sent_label}, polarity {polarity:+.3f}).",
                json.dumps([f"Simulated call outcome: {sent_label}", f"Buying intent: {intent}"]),
                intent,
                json.dumps(signals),
                json.dumps(objections),
                json.dumps(["Trigger Follow-up Agent predictive re-scoring"]),
            ),
        )
        voice_msg = f"Simulated voice call ({conv_id}) logged: Sentiment={sent_label}, Polarity={polarity:+.3f}."
        log("voice", "INFO", voice_msg)
        voice_node = {
            "id": "voice",
            "name": "Voice Agent",
            "stage": "Contact",
            "status": "Completed",
            "duration_ms": 234,
            "summary": voice_msg,
            "output": {
                "conversation_id": conv_id,
                "sentiment": sent_label,
                "polarity_score": polarity,
                "transcript_preview": transcript,
                "simulated": True,
            },
        }

        # Step 4: Follow-up Agent -> updates fields, triggers real XGBoost scoring, updates stage & priority
        lead_for_scoring = dict(lead)
        lead_for_scoring["email_engagement"] = new_email_eng
        lead_for_scoring["previous_interactions"] = new_prev_inter + 1
        lead_for_scoring["last_activity"] = "Had a Phone Conversation" if sent_label == "Positive" else "Email Opened"
        ml_score = predict_lead_score(lead_for_scoring)
        prob = ml_score["conversion_probability"]
        priority = ml_score["lead_priority"]
        pred_conv = int(ml_score["predicted_conversion"])

        converted_now = bool(prob >= 0.65 and sent_label == "Positive")
        next_stage = "Conversion" if converted_now else "Nurturing"
        next_status = "Converted" if converted_now else "Nurturing"
        conv_status = "Converted" if converted_now else lead["conversion_status"]

        followup_msg = (
            f"Evaluated sentiment ({sent_label}) & triggered XGBoost scoring: "
            f"Probability={prob * 100:.1f}%, Priority={priority}, Stage -> {next_stage}."
        )
        log("followup", "INFO", followup_msg)
        followup_node = {
            "id": "followup",
            "name": "Follow-up Agent",
            "stage": "Nurturing",
            "status": "Completed",
            "duration_ms": 156,
            "summary": followup_msg,
            "output": {
                "conversion_probability": prob,
                "lead_priority": priority,
                "updated_stage": next_stage,
                "recommended_action": "Advance to Onboarding" if converted_now else "Continue automated nurturing",
            },
        }

        # Step 5: Onboarding Agent
        if converted_now or conv_status == "Converted":
            next_stage = "Onboarding"
            onboard_msg = f"Lead {target_lid} qualified/converted (prob={prob * 100:.1f}%): Provisioned simulated onboarding workspace & welcome packet."
            onboard_status = "Completed"
            onboard_out = {
                "checklist": ["Provision demo workspace", "Assign Customer Success Lead", "Schedule Kickoff"],
                "final_stage": "Onboarding",
            }
        else:
            onboard_msg = f"Lead {target_lid} retained in {next_stage} (prob={prob * 100:.1f}% < 65% conversion gate); onboarding on standby."
            onboard_status = "Completed"
            onboard_out = {"standby": True, "final_stage": next_stage}

        log("onboarding", "INFO", onboard_msg)
        onboarding_node = {
            "id": "onboarding",
            "name": "Onboarding Agent",
            "stage": "Onboarding",
            "status": onboard_status,
            "duration_ms": 118,
            "summary": onboard_msg,
            "output": onboard_out,
        }

        now_iso = datetime.utcnow().isoformat() + "Z"
        conn.execute(
            """
            UPDATE leads
            SET email_engagement = ?, previous_interactions = ?, last_activity = ?,
                communication_history_json = ?, conversion_probability = ?,
                lead_priority = ?, predicted_conversion = ?, pipeline_stage = ?,
                lead_status = ?, conversion_status = ?, updated_at = ?
            WHERE lead_id = ?
            """,
            (
                new_email_eng,
                new_prev_inter + 1,
                lead_for_scoring["last_activity"],
                json.dumps(comm_hist),
                prob,
                priority,
                pred_conv,
                next_stage,
                next_status,
                conv_status,
                now_iso,
                target_lid,
            ),
        )

        for actor, msg in [
            ("Verification Agent", verif_msg),
            ("Email Agent", email_msg),
            ("Voice Agent", voice_msg),
            ("Follow-up Agent", followup_msg),
            ("Onboarding Agent", onboard_msg),
        ]:
            conn.execute(
                "INSERT INTO lead_activities (lead_id, activity_type, description, actor, created_at) VALUES (?, ?, ?, ?, ?)",
                (target_lid, "Agent Execution", msg, actor, now_iso),
            )

        nodes = [discovery_node, verification_node, email_node, voice_node, followup_node, onboarding_node]
        completed_at = datetime.utcnow().isoformat() + "Z"
        conn.execute(
            """
            INSERT INTO workflow_runs (run_id, target_lead_id, scenario_name, status, started_at, completed_at, nodes_json, logs_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                target_lid,
                f"DAG Pipeline for {lead['company']}",
                "Completed",
                started_at,
                completed_at,
                json.dumps(nodes),
                json.dumps(logs),
            ),
        )

    return {
        "run_id": run_id,
        "target_lead_id": target_lid,
        "status": "Completed",
        "started_at": started_at,
        "completed_at": completed_at,
        "nodes": nodes,
        "edges": DAG_EDGES,
        "logs": logs,
    }
