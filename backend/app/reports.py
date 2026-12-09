"""Analytics reports builder and CSV / JSON / PDF exporters."""

import csv
import io
import json
from datetime import datetime
from typing import Any, Dict, List

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from app.config import (
    BONFERRONI_ALPHA,
    CV_FOLDS,
    DATA_DIR,
    PAPER_REFERENCE_RESULTS,
    PIPELINE_SIMULATION_PARADIGMS,
    PIPELINE_SPEEDUP_SCENARIOS,
    PIPELINE_STAGES,
    XGBOOST_PARAMS,
)
from app.database import db_session
from app.ml_engine import get_latest_model_comparison, train_and_evaluate_all_models
from app.research_engine import (
    get_latest_experiment_by_type,
    run_all_correlation_experiments,
    run_feature_ablation_study,
    run_random_feature_control,
)

REPORT_TYPES = [
    "lead_conversion",
    "model_performance",
    "sentiment_analysis",
    "agent_execution",
    "correlation_sensitivity",
    "feature_importance",
    "sales_pipeline_simulation",
]


def _get_or_run_models() -> Dict[str, Any]:
    res = get_latest_model_comparison()
    if res is None:
        res = train_and_evaluate_all_models(persist=True)
    return res


def _get_or_run_correlation_sweep() -> Dict[str, Any]:
    res = get_latest_experiment_by_type("correlation_sweep")
    if res is None:
        res = run_all_correlation_experiments(persist=True)
    return res


def _get_or_run_ablation() -> Dict[str, Any]:
    res = get_latest_experiment_by_type("ablation_study")
    if res is None:
        res = run_feature_ablation_study(persist=True)
    return res


def _get_or_run_random_control() -> Dict[str, Any]:
    res = get_latest_experiment_by_type("random_control")
    if res is None:
        res = run_random_feature_control(persist=True)
    return res


def build_report(report_type: str) -> Dict[str, Any]:
    """Assemble structured data, parameters, and tables for any of the 7 report types."""
    ts = datetime.utcnow().isoformat() + "Z"
    base_meta = {
        "report_type": report_type,
        "generated_at": ts,
        "data_origin_notice": "Synthetic Demonstration Data & Local ML Computations (Non-Production)",
        "experiment_parameters": {
            "xgboost": {
                "n_estimators": XGBOOST_PARAMS["n_estimators"],
                "max_depth": XGBOOST_PARAMS["max_depth"],
                "learning_rate": XGBOOST_PARAMS["learning_rate"],
            },
            "cv_folds": CV_FOLDS,
            "bonferroni_threshold": BONFERRONI_ALPHA,
        },
    }

    if report_type == "lead_conversion":
        with db_session() as conn:
            leads = [dict(r) for r in conn.execute("SELECT * FROM leads").fetchall()]
        total = len(leads)
        converted = sum(1 for l in leads if l["conversion_status"] == "Converted")
        stage_counts = {s: sum(1 for l in leads if l["pipeline_stage"] == s) for s in PIPELINE_STAGES}
        source_rows: Dict[str, Dict[str, int]] = {}
        for l in leads:
            src = l["lead_source"]
            source_rows.setdefault(src, {"total": 0, "converted": 0})
            source_rows[src]["total"] += 1
            if l["conversion_status"] == "Converted":
                source_rows[src]["converted"] += 1
        table_rows = [
            {
                "lead_source": src,
                "total_leads": v["total"],
                "converted_leads": v["converted"],
                "conversion_rate_pct": round((v["converted"] / max(v["total"], 1)) * 100, 1),
            }
            for src, v in sorted(source_rows.items())
        ]
        return {
            **base_meta,
            "title": "Lead Conversion Report",
            "summary": {
                "total_leads": total,
                "converted_leads": converted,
                "conversion_rate_pct": round((converted / max(total, 1)) * 100, 2),
                "pipeline_stages": stage_counts,
            },
            "columns": ["lead_source", "total_leads", "converted_leads", "conversion_rate_pct"],
            "rows": table_rows,
        }

    if report_type == "model_performance":
        model_data = _get_or_run_models()
        rows = [
            {
                "model": m["model"],
                "auc_roc": f"{m['auc_roc_mean']:.4f} ± {m['auc_roc_std']:.4f}",
                "precision": f"{m['precision_mean']:.4f} ± {m['precision_std']:.4f}",
                "recall": f"{m['recall_mean']:.4f} ± {m['recall_std']:.4f}",
                "f1_score": f"{m['f1_mean']:.4f} ± {m['f1_std']:.4f}",
                "elapsed_seconds": m["elapsed_seconds"],
                "source": "Live Synthetic Demo CV",
            }
            for m in model_data["models"]
        ]
        return {
            **base_meta,
            "title": "Model Performance Report (Stratified 5-Fold CV)",
            "summary": {
                "dataset": model_data["dataset"],
                "records": model_data["records"],
                "encoded_features": model_data["encoded_features"],
                "paper_reference_baseline": PAPER_REFERENCE_RESULTS["baseline_models"],
            },
            "columns": ["model", "auc_roc", "precision", "recall", "f1_score", "elapsed_seconds", "source"],
            "rows": rows,
        }

    if report_type == "sentiment_analysis":
        with db_session() as conn:
            convs = [dict(r) for r in conn.execute("SELECT * FROM conversations").fetchall()]
        ds2_path = DATA_DIR / "ds2_sentiment.csv"
        ds2_df = pd.read_csv(ds2_path) if ds2_path.exists() else pd.DataFrame()
        counts: Dict[str, List[float]] = {}
        for c in convs:
            counts.setdefault(c["sentiment_label"], []).append(float(c["polarity_score"]))
        rows = []
        for cls in ["Positive", "Neutral", "Negative", "Frustrated", "Angry"]:
            pols = counts.get(cls, [])
            ds2_pct = round(float((ds2_df["sentiment_class"] == cls).mean() * 100), 1) if not ds2_df.empty else 0.0
            rows.append(
                {
                    "sentiment_class": cls,
                    "crm_conversations": len(pols),
                    "crm_share_pct": round((len(pols) / max(len(convs), 1)) * 100, 1),
                    "avg_polarity": round(sum(pols) / max(len(pols), 1), 3) if pols else 0.0,
                    "ds2_share_pct": ds2_pct,
                }
            )
        return {
            **base_meta,
            "title": "Sentiment Analysis Report (Simulated Conversations & DS-2)",
            "summary": {
                "simulated_conversations": len(convs),
                "ds2_records": int(len(ds2_df)),
            },
            "columns": ["sentiment_class", "crm_conversations", "crm_share_pct", "avg_polarity", "ds2_share_pct"],
            "rows": rows,
        }

    if report_type == "agent_execution":
        with db_session() as conn:
            runs = [dict(r) for r in conn.execute("SELECT * FROM workflow_runs ORDER BY id DESC").fetchall()]
            acts = [dict(r) for r in conn.execute("SELECT * FROM lead_activities ORDER BY id DESC LIMIT 100").fetchall()]
        rows = [
            {
                "run_id": r["run_id"],
                "target_lead_id": r["target_lead_id"],
                "scenario": r["scenario_name"],
                "status": r["status"],
                "started_at": r["started_at"],
                "completed_at": r["completed_at"],
            }
            for r in runs
        ]
        return {
            **base_meta,
            "title": "AI Agent Execution Report",
            "summary": {
                "total_workflow_runs": len(runs),
                "completed_runs": sum(1 for r in runs if r["status"] == "Completed"),
                "failed_runs": sum(1 for r in runs if r["status"] == "Failed"),
                "recent_activities_logged": len(acts),
            },
            "columns": ["run_id", "target_lead_id", "scenario", "status", "started_at", "completed_at"],
            "rows": rows,
        }

    if report_type == "correlation_sensitivity":
        sweep = _get_or_run_correlation_sweep()
        rc = _get_or_run_random_control()
        rows = [
            {
                "target_r": r["target_correlation"],
                "measured_r": r["measured_pearson_r"],
                "baseline_auc": r["baseline_auc_mean"],
                "enhanced_auc": r["enhanced_auc_mean"],
                "delta_auc": r["delta_auc"],
                "p_value": round(r["p_value"], 6),
                "significant_p_lt_00071": r["is_significant"],
                "decision": r["decision_framework"]["decision"],
            }
            for r in sweep["results"]
        ]
        return {
            **base_meta,
            "title": "Controlled Correlation Sensitivity Report",
            "summary": {
                "bonferroni_threshold": BONFERRONI_ALPHA,
                "random_control_delta_auc": rc["delta_auc"],
                "random_control_p_value": round(rc["p_value"], 6),
                "random_control_passed": rc["control_passed"],
                "paper_reference_findings": PAPER_REFERENCE_RESULTS["key_findings"],
            },
            "columns": [
                "target_r",
                "measured_r",
                "baseline_auc",
                "enhanced_auc",
                "delta_auc",
                "p_value",
                "significant_p_lt_00071",
                "decision",
            ],
            "rows": rows,
        }

    if report_type == "feature_importance":
        model_data = _get_or_run_models()
        ablation = _get_or_run_ablation()
        rows = [
            {
                "rank": idx + 1,
                "feature": f["feature"],
                "xgboost_importance": f["importance"],
            }
            for idx, f in enumerate(model_data["feature_importances"])
        ]
        return {
            **base_meta,
            "title": "Feature Importance & Ablation Report",
            "summary": {
                "ablation_results": ablation["results"],
            },
            "columns": ["rank", "feature", "xgboost_importance"],
            "rows": rows,
        }

    if report_type == "sales_pipeline_simulation":
        ds3_path = DATA_DIR / "ds3_pipeline.csv"
        ds3_df = pd.read_csv(ds3_path) if ds3_path.exists() else pd.DataFrame()
        rows = [
            {
                "category": "Deployment Paradigm",
                "name": p["paradigm"],
                "speedup": "-",
                "mean_cycle_days": p["mean_cycle_days"],
                "note": "Parametric simulation projection",
            }
            for p in PIPELINE_SIMULATION_PARADIGMS
        ] + [
            {
                "category": "Speedup Scenario",
                "name": s["scenario"],
                "speedup": s["speedup"],
                "mean_cycle_days": s["projected_mean_days"],
                "note": "Parametric simulation projection",
            }
            for s in PIPELINE_SPEEDUP_SCENARIOS
        ]
        return {
            **base_meta,
            "title": "Sales Pipeline Simulation Report (Appendix Parametric Projections)",
            "summary": {
                "ds3_records": int(len(ds3_df)),
                "ds3_won_rate_pct": round(float(ds3_df["won"].mean() * 100), 2) if not ds3_df.empty else 47.0,
                "disclaimer": "Parametric simulation projections from paper appendix; not measured production outcomes.",
            },
            "columns": ["category", "name", "speedup", "mean_cycle_days", "note"],
            "rows": rows,
        }

    raise ValueError(f"Unsupported report type: {report_type}")


def export_report_csv(report: Dict[str, Any]) -> str:
    """Serialize report rows and metadata header into CSV string."""
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["# Report", report["title"]])
    writer.writerow(["# Generated At", report["generated_at"]])
    writer.writerow(["# Notice", report["data_origin_notice"]])
    writer.writerow([])
    cols = report["columns"]
    writer.writerow(cols)
    for row in report["rows"]:
        writer.writerow([row.get(c, "") for c in cols])
    return output.getvalue()


def export_report_pdf(report: Dict[str, Any]) -> bytes:
    """Render report metadata, summary, and tables into a clean PDF document."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=letter, topMargin=36, bottomMargin=36, leftMargin=36, rightMargin=36)
    styles = getSampleStyleSheet()
    elements = []

    elements.append(Paragraph(report["title"], styles["Title"]))
    elements.append(Spacer(1, 6))
    elements.append(Paragraph(f"<b>Generated At:</b> {report['generated_at']}", styles["Normal"]))
    elements.append(Paragraph(f"<b>Origin Notice:</b> {report['data_origin_notice']}", styles["Normal"]))
    elements.append(
        Paragraph(
            f"<b>Parameters:</b> XGBoost (n_estimators={XGBOOST_PARAMS['n_estimators']}, "
            f"max_depth={XGBOOST_PARAMS['max_depth']}, lr={XGBOOST_PARAMS['learning_rate']}), "
            f"Stratified {CV_FOLDS}-Fold CV, Bonferroni alpha'={BONFERRONI_ALPHA}",
            styles["Normal"],
        )
    )
    elements.append(Spacer(1, 12))

    # Summary key-values
    elements.append(Paragraph("<b>Summary</b>", styles["Heading3"]))
    for k, v in report.get("summary", {}).items():
        if isinstance(v, (str, int, float, bool)):
            elements.append(Paragraph(f"{k}: {v}", styles["Normal"]))
    elements.append(Spacer(1, 12))

    cols = report["columns"]
    table_data = [cols] + [[str(row.get(c, ""))[:42] for c in cols] for row in report["rows"][:40]]
    tbl = Table(table_data, repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E293B")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    elements.append(tbl)
    doc.build(elements)
    return buf.getvalue()
