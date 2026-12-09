"""Research & Experiments API endpoints (Datasets, Correlation Sensitivity, Random Control, Ablation, Build-vs-Skip)."""

from typing import Any, Dict

import pandas as pd
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from app.config import (
    BONFERRONI_ALPHA,
    BREAK_EVEN_CORRELATION,
    CORRELATION_LEVELS,
    CV_FOLDS,
    DATA_DIR,
    NUM_CORRELATION_TESTS,
    PAPER_REFERENCE_RESULTS,
    XGBOOST_PARAMS,
)
from app.data_generator import DS1_FEATURE_COLUMNS, ensure_datasets_generated
from app.ml_engine import load_ds1_encoded
from app.research_engine import (
    evaluate_build_vs_skip_decision,
    get_latest_experiment_by_type,
    run_all_correlation_experiments,
    run_feature_ablation_study,
    run_random_feature_control,
    run_single_correlation_experiment,
)
from app.schemas import CorrelationRunRequest, DecisionEvaluateRequest

router = APIRouter(prefix="/api/research", tags=["Research & Experiments"])


@router.get("/datasets")
def get_datasets_overview() -> Dict[str, Any]:
    """Return metadata, summary distributions, and 15-row previews for DS-1, DS-2, and DS-3."""
    ensure_datasets_generated(force=False)
    ds1_df = pd.read_csv(DATA_DIR / "ds1_lead_scoring.csv")
    ds2_df = pd.read_csv(DATA_DIR / "ds2_sentiment.csv")
    ds3_df = pd.read_csv(DATA_DIR / "ds3_pipeline.csv")
    X_enc, _ = load_ds1_encoded()

    ds2_dist = [
        {
            "sentiment": cls,
            "count": int((ds2_df["sentiment_class"] == cls).sum()),
            "percentage": round(float((ds2_df["sentiment_class"] == cls).mean() * 100.0), 1),
        }
        for cls in ["Positive", "Neutral", "Negative", "Frustrated", "Angry"]
    ]

    return {
        "datasets": [
            {
                "id": "ds1",
                "name": "DS-1: Lead Scoring Dataset",
                "label": "Synthetic X-Education Reference Approximation (Not Original Kaggle Data)",
                "records": int(len(ds1_df)),
                "original_features": len(DS1_FEATURE_COLUMNS),
                "encoded_features": int(X_enc.shape[1]),
                "target_column": "Converted",
                "positive_rate_pct": round(float(ds1_df["Converted"].mean() * 100.0), 2),
                "download_url": "/api/research/datasets/ds1/download",
                "columns": list(ds1_df.columns[:12]) + ["Converted"],
                "preview": ds1_df[list(ds1_df.columns[:12]) + ["Converted"]].head(15).to_dict(orient="records"),
            },
            {
                "id": "ds2",
                "name": "DS-2: Sentiment Dataset",
                "label": "Synthetic 5-Class Conversational Sentiment Dataset",
                "records": int(len(ds2_df)),
                "original_features": int(ds2_df.shape[1]),
                "encoded_features": int(ds2_df.shape[1]),
                "target_column": "sentiment_class",
                "positive_rate_pct": round(float((ds2_df["sentiment_class"] == "Positive").mean() * 100.0), 2),
                "distribution": ds2_dist,
                "download_url": "/api/research/datasets/ds2/download",
                "columns": list(ds2_df.columns),
                "preview": ds2_df.head(15).to_dict(orient="records"),
            },
            {
                "id": "ds3",
                "name": "DS-3: Pipeline Simulation Dataset",
                "label": "Synthetic B2B Sales Pipeline Dataset",
                "records": int(len(ds3_df)),
                "original_features": int(ds3_df.shape[1] - 1),
                "encoded_features": int(ds3_df.shape[1] - 1),
                "target_column": "won",
                "positive_rate_pct": round(float(ds3_df["won"].mean() * 100.0), 2),
                "download_url": "/api/research/datasets/ds3/download",
                "columns": list(ds3_df.columns),
                "preview": ds3_df.head(15).to_dict(orient="records"),
            },
        ]
    }


@router.get("/datasets/{dataset_id}/download")
def download_dataset_csv(dataset_id: str):
    """Download DS-1, DS-2, or DS-3 as a local CSV file."""
    ensure_datasets_generated(force=False)
    mapping = {
        "ds1": ("ds1_lead_scoring.csv", "ds1_synthetic_lead_scoring.csv"),
        "ds2": ("ds2_sentiment.csv", "ds2_synthetic_sentiment.csv"),
        "ds3": ("ds3_pipeline.csv", "ds3_synthetic_pipeline.csv"),
    }
    if dataset_id not in mapping:
        raise HTTPException(status_code=404, detail="Dataset must be ds1, ds2, or ds3")
    fname, download_name = mapping[dataset_id]
    path = DATA_DIR / fname
    return FileResponse(path=str(path), media_type="text/csv", filename=download_name)


@router.get("/state")
def get_research_state() -> Dict[str, Any]:
    """Return configuration, latest persisted experiment outputs, and published paper reference values."""
    return {
        "config": {
            "primary_model": "XGBoost",
            "xgboost_params": {
                "n_estimators": XGBOOST_PARAMS["n_estimators"],
                "max_depth": XGBOOST_PARAMS["max_depth"],
                "learning_rate": XGBOOST_PARAMS["learning_rate"],
            },
            "cv_folds": CV_FOLDS,
            "statistical_test": "Paired t-test",
            "correction": "Bonferroni correction",
            "num_tests": NUM_CORRELATION_TESTS,
            "bonferroni_alpha": BONFERRONI_ALPHA,
            "break_even_correlation": BREAK_EVEN_CORRELATION,
            "correlation_levels": CORRELATION_LEVELS,
        },
        "latest_single": get_latest_experiment_by_type("correlation_single"),
        "latest_sweep": get_latest_experiment_by_type("correlation_sweep"),
        "latest_random_control": get_latest_experiment_by_type("random_control"),
        "latest_ablation": get_latest_experiment_by_type("ablation_study"),
        "paper_reference": PAPER_REFERENCE_RESULTS,
    }


@router.post("/correlation/run")
def run_single_correlation(payload: CorrelationRunRequest) -> Dict[str, Any]:
    """Run Controlled Correlation Sensitivity Experiment for one selected correlation strength r."""
    return run_single_correlation_experiment(target_r=payload.correlation, persist=True)


@router.post("/correlation/run-all")
def run_all_correlations() -> Dict[str, Any]:
    """Run Controlled Correlation Sensitivity Experiment across all 7 correlation strengths."""
    return run_all_correlation_experiments(persist=True)


@router.post("/random-control/run")
def run_random_control() -> Dict[str, Any]:
    """Run Gaussian random feature N(0,1) negative control experiment."""
    return run_random_feature_control(persist=True)


@router.post("/ablation/run")
def run_ablation() -> Dict[str, Any]:
    """Run 5-configuration Feature Group Ablation Study."""
    return run_feature_ablation_study(sentiment_r=0.20, persist=True)


@router.post("/decision/evaluate")
def evaluate_decision(payload: DecisionEvaluateRequest) -> Dict[str, Any]:
    """Evaluate Build-versus-Skip decision framework from supplied or latest experiment metrics."""
    if not payload.sentiment_available:
        return evaluate_build_vs_skip_decision(
            sentiment_available=False,
            measured_correlation=0.0,
            baseline_auc=payload.baseline_auc or 0.0,
            enhanced_auc=payload.enhanced_auc or 0.0,
            p_value=1.0,
        )

    if payload.correlation is None or payload.baseline_auc is None or payload.enhanced_auc is None or payload.p_value is None:
        latest = get_latest_experiment_by_type("correlation_single")
        if latest is None:
            latest = run_single_correlation_experiment(target_r=payload.correlation or 0.20, persist=True)
        return evaluate_build_vs_skip_decision(
            sentiment_available=True,
            measured_correlation=latest["measured_pearson_r"],
            baseline_auc=latest["baseline_auc_mean"],
            enhanced_auc=latest["enhanced_auc_mean"],
            p_value=latest["p_value"],
        )

    return evaluate_build_vs_skip_decision(
        sentiment_available=True,
        measured_correlation=payload.correlation,
        baseline_auc=payload.baseline_auc,
        enhanced_auc=payload.enhanced_auc,
        p_value=payload.p_value,
    )


@router.get("/paper-reference")
def get_paper_reference() -> Dict[str, Any]:
    """Return published research paper benchmark results clearly distinct from live demo runs."""
    return PAPER_REFERENCE_RESULTS
