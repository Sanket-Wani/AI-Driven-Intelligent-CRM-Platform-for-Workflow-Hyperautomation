"""Demo environment settings, reset, and sample scenario loader endpoints."""

from typing import Any, Dict

from fastapi import APIRouter

from app.agent_engine import run_agent_workflow
from app.config import (
    BONFERRONI_ALPHA,
    BREAK_EVEN_CORRELATION,
    CORRELATION_LEVELS,
    CV_FOLDS,
    DATA_DIR,
    DB_PATH,
    RANDOM_SEED,
    XGBOOST_PARAMS,
)
from app.data_generator import seed_database
from app.database import db_session
from app.ml_engine import rescore_all_leads_in_db, train_and_evaluate_all_models
from app.research_engine import (
    run_all_correlation_experiments,
    run_feature_ablation_study,
    run_random_feature_control,
    run_single_correlation_experiment,
)

router = APIRouter(prefix="/api/demo", tags=["Demo & Settings"])


@router.get("/status")
def get_demo_status() -> Dict[str, Any]:
    """Return local Demo Mode status, dataset inventory, and simulated integration flags."""
    with db_session() as conn:
        leads_cnt = conn.execute("SELECT COUNT(*) FROM leads").fetchone()[0]
        convs_cnt = conn.execute("SELECT COUNT(*) FROM conversations").fetchone()[0]
        wf_cnt = conn.execute("SELECT COUNT(*) FROM workflow_runs").fetchone()[0]
        exp_cnt = conn.execute("SELECT COUNT(*) FROM experiment_runs").fetchone()[0]

    return {
        "demo_mode": True,
        "random_seed": RANDOM_SEED,
        "database_path": str(DB_PATH),
        "data_directory": str(DATA_DIR),
        "counts": {
            "leads": leads_cnt,
            "conversations": convs_cnt,
            "workflow_runs": wf_cnt,
            "experiment_runs": exp_cnt,
        },
        "experiment_defaults": {
            "primary_model": "XGBoost",
            "n_estimators": XGBOOST_PARAMS["n_estimators"],
            "max_depth": XGBOOST_PARAMS["max_depth"],
            "learning_rate": XGBOOST_PARAMS["learning_rate"],
            "cv_folds": CV_FOLDS,
            "bonferroni_threshold": BONFERRONI_ALPHA,
            "break_even_correlation": BREAK_EVEN_CORRELATION,
            "correlation_levels": CORRELATION_LEVELS,
        },
        "integrations": [
            {"service": "Email Channel", "mode": "Simulated Local Generator", "external_api": False},
            {"service": "Voice & Telephony", "mode": "Simulated Pre-generated Transcripts", "external_api": False},
            {"service": "Sentiment Analysis", "mode": "Local Synthetic Polarity Engine", "external_api": False},
            {"service": "LLM Reasoning", "mode": "Deterministic Rule & ML Scoring Engine", "external_api": False},
            {"service": "Workflow Orchestration", "mode": "Local 6-Stage DAG Engine", "external_api": False},
            {"service": "Persistence", "mode": "Local SQLite & CSV/JSON Exports", "external_api": False},
        ],
    }


@router.post("/reset")
def reset_demo_data() -> Dict[str, Any]:
    """Reset SQLite to clean initial deterministic demo data and re-score leads with XGBoost."""
    seed_res = seed_database(reset=True, sample_scenario=False)
    rescored = rescore_all_leads_in_db()
    return {
        "status": "reset_complete",
        "seed": RANDOM_SEED,
        "rescored_leads": rescored,
        **seed_res,
    }


@router.post("/load-sample-scenario")
def load_sample_scenario() -> Dict[str, Any]:
    """Populate a coherent, pre-evaluated showcase scenario across CRM, Agents, ML Scoring, and Research."""
    seed_res = seed_database(reset=True, sample_scenario=False)
    rescored = rescore_all_leads_in_db()
    model_eval = train_and_evaluate_all_models(persist=True)
    run_single_correlation_experiment(target_r=0.20, persist=True)
    sweep = run_all_correlation_experiments(persist=True)
    rc = run_random_feature_control(persist=True)
    ab = run_feature_ablation_study(sentiment_r=0.20, persist=True)
    wf1 = run_agent_workflow(discover_new_lead=True, simulate_failure=False)
    wf2 = run_agent_workflow(lead_id="LD-1002", discover_new_lead=False, simulate_failure=False)

    return {
        "status": "sample_scenario_loaded",
        "seed": RANDOM_SEED,
        "rescored_leads": rescored,
        "models_evaluated": len(model_eval["models"]),
        "correlation_levels_executed": len(sweep["results"]),
        "random_control_passed": rc["control_passed"],
        "ablation_configs_evaluated": len(ab["results"]),
        "workflows_executed": [wf1["run_id"], wf2["run_id"]],
        **seed_res,
    }
