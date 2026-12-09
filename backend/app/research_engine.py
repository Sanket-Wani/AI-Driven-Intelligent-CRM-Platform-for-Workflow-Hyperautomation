"""Controlled Correlation Sensitivity Framework, Random Control, Ablation Study, and Build-vs-Skip Engine."""

import json
from datetime import datetime
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from scipy import stats
from xgboost import XGBClassifier

from app.config import (
    BONFERRONI_ALPHA,
    BREAK_EVEN_CORRELATION,
    CORRELATION_LEVELS,
    CV_FOLDS,
    NUM_CORRELATION_TESTS,
    RANDOM_SEED,
    XGBOOST_PARAMS,
)
from app.data_generator import (
    BEHAVIORAL_ORIGINAL_COLS,
    COMMUNICATION_ORIGINAL_COLS,
    DS1_FEATURE_COLUMNS,
    FIRMOGRAPHIC_ORIGINAL_COLS,
)
from app.database import db_session
from app.ml_engine import evaluate_model_cv, load_ds1_encoded


def generate_controlled_sentiment_feature(
    y: np.ndarray,
    target_r: float,
    seed: Optional[int] = None,
) -> np.ndarray:
    """
    Generate a controlled synthetic sentiment polarity probe at target Pearson correlation r with y.
    When r == 0.0, generates pure N(0, 1) Gaussian noise completely independent of y.
    When r > 0.0, constructs per-sample i.i.d. probe S_i = r * z(y_i) + sqrt(1 - r^2) * eps_i
    with zero cross-sample CV leakage. Clearly labeled as an experimental correlation probe.
    """
    if seed is None:
        seed = RANDOM_SEED + 144
    rng = np.random.default_rng(seed)
    eps = rng.normal(0.0, 1.0, size=len(y))

    if target_r <= 0.0:
        return eps

    p = float(np.mean(y))
    denom = np.sqrt(max(p * (1.0 - p), 1e-8))
    y_std = (y.astype(float) - p) / denom
    r_clamped = float(np.clip(target_r, 0.0, 0.99))
    sentiment = r_clamped * y_std + np.sqrt(1.0 - r_clamped ** 2) * eps
    return sentiment


def evaluate_build_vs_skip_decision(
    sentiment_available: bool,
    measured_correlation: float,
    baseline_auc: float,
    enhanced_auc: float,
    p_value: float,
) -> Dict[str, Any]:
    """
    Execute the research paper's Build-versus-Skip decision framework (Section 10E)
    directly from computed experiment outputs.
    """
    delta_auc = round(float(enhanced_auc - baseline_auc), 6)

    if not sentiment_available:
        decision = "SKIP SENTIMENT PIPELINE"
        reason = "Conversational sentiment data is unavailable; retain static-feature XGBoost baseline."
        rule_triggered = "Rule 1: Sentiment unavailable"
    elif measured_correlation < BREAK_EVEN_CORRELATION:
        decision = "SKIP SENTIMENT PIPELINE"
        reason = (
            f"Measured Pearson correlation (r = {measured_correlation:.4f}) is below the "
            f"r = {BREAK_EVEN_CORRELATION:.2f} break-even threshold; sentiment adds noise rather than actionable signal (H1)."
        )
        rule_triggered = "Rule 3: Correlation < 0.05 break-even threshold"
    elif p_value < BONFERRONI_ALPHA and delta_auc > 0:
        decision = "BUILD SENTIMENT PIPELINE"
        reason = (
            f"Correlation (r = {measured_correlation:.4f} >= {BREAK_EVEN_CORRELATION:.2f}) yields a positive AUC-ROC gain "
            f"(+{delta_auc:.4f}) that satisfies Bonferroni-corrected significance (p = {p_value:.6f} < {BONFERRONI_ALPHA:.4f}) (H2)."
        )
        rule_triggered = "Rule 5: Significant improvement (p < 0.0071)"
    else:
        decision = "SKIP SENTIMENT PIPELINE"
        reason = (
            f"Correlation reached r = {measured_correlation:.4f}, but AUC-ROC difference ({delta_auc:+.4f}) "
            f"did not achieve statistical significance at Bonferroni threshold alpha' = {BONFERRONI_ALPHA:.4f} (p = {p_value:.6f})."
        )
        rule_triggered = "Rule 6: Failed Bonferroni significance criterion"

    return {
        "decision": decision,
        "sentiment_available": sentiment_available,
        "measured_correlation": round(float(measured_correlation), 4),
        "baseline_auc": round(float(baseline_auc), 5),
        "enhanced_auc": round(float(enhanced_auc), 5),
        "auc_improvement": round(float(delta_auc), 5),
        "p_value": float(p_value),
        "bonferroni_threshold": BONFERRONI_ALPHA,
        "break_even_threshold": BREAK_EVEN_CORRELATION,
        "is_statistically_significant": bool(p_value < BONFERRONI_ALPHA and delta_auc > 0),
        "rule_triggered": rule_triggered,
        "reason": reason,
    }


def _run_paired_xgboost_comparison(
    X_base: np.ndarray,
    extra_col: np.ndarray,
    y: np.ndarray,
    baseline_res: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Compare Baseline XGBoost vs XGBoost + Extra Feature on identical Stratified 5-Fold CV splits."""
    if baseline_res is None:
        baseline_res = evaluate_model_cv(lambda: XGBClassifier(**XGBOOST_PARAMS), X_base, y, n_splits=CV_FOLDS)

    X_enhanced = np.column_stack([X_base, extra_col])
    enhanced_res = evaluate_model_cv(lambda: XGBClassifier(**XGBOOST_PARAMS), X_enhanced, y, n_splits=CV_FOLDS)

    base_aucs = np.array(baseline_res["fold_aucs"], dtype=float)
    enh_aucs = np.array(enhanced_res["fold_aucs"], dtype=float)

    t_stat, p_val = stats.ttest_rel(enh_aucs, base_aucs)
    if np.isnan(p_val):
        t_stat, p_val = 0.0, 1.0

    pearson_r, pearson_p = stats.pearsonr(extra_col, y)
    delta_auc = float(enhanced_res["auc_roc_mean"] - baseline_res["auc_roc_mean"])
    is_significant = bool(float(p_val) < BONFERRONI_ALPHA and delta_auc > 0)

    fold_comparison = [
        {
            "fold": idx + 1,
            "baseline_auc": round(float(b), 5),
            "enhanced_auc": round(float(e), 5),
            "diff": round(float(e - b), 5),
        }
        for idx, (b, e) in enumerate(zip(base_aucs, enh_aucs))
    ]

    return {
        "baseline_auc_mean": round(baseline_res["auc_roc_mean"], 5),
        "baseline_auc_std": round(baseline_res["auc_roc_std"], 5),
        "enhanced_auc_mean": round(enhanced_res["auc_roc_mean"], 5),
        "enhanced_auc_std": round(enhanced_res["auc_roc_std"], 5),
        "delta_auc": round(delta_auc, 5),
        "baseline_precision": round(baseline_res["precision_mean"], 5),
        "baseline_recall": round(baseline_res["recall_mean"], 5),
        "baseline_f1": round(baseline_res["f1_mean"], 5),
        "enhanced_precision": round(enhanced_res["precision_mean"], 5),
        "enhanced_recall": round(enhanced_res["recall_mean"], 5),
        "enhanced_f1": round(enhanced_res["f1_mean"], 5),
        "measured_pearson_r": round(float(pearson_r), 5),
        "pearson_p_value": float(pearson_p),
        "t_statistic": round(float(t_stat), 4),
        "p_value": float(p_val),
        "bonferroni_threshold": BONFERRONI_ALPHA,
        "num_tests": NUM_CORRELATION_TESTS,
        "is_significant": is_significant,
        "fold_comparison": fold_comparison,
        "baseline_raw": baseline_res,
    }


def run_single_correlation_experiment(target_r: float, persist: bool = True) -> Dict[str, Any]:
    """Run Controlled Correlation Sensitivity experiment for a single correlation strength r."""
    X_encoded, y = load_ds1_encoded()
    X_np = X_encoded.to_numpy()

    sentiment_col = generate_controlled_sentiment_feature(y, target_r=target_r)
    comp = _run_paired_xgboost_comparison(X_np, sentiment_col, y)
    decision = evaluate_build_vs_skip_decision(
        sentiment_available=True,
        measured_correlation=comp["measured_pearson_r"],
        baseline_auc=comp["baseline_auc_mean"],
        enhanced_auc=comp["enhanced_auc_mean"],
        p_value=comp["p_value"],
    )

    result = {
        "target_correlation": round(float(target_r), 2),
        **{k: v for k, v in comp.items() if k != "baseline_raw"},
        "decision_framework": decision,
        "hypothesis_context": (
            "H1 Null Regime (r = 0.00): Expect no meaningful predictive improvement."
            if target_r == 0.0
            else (
                "H2 Break-Even Threshold (r = 0.05): Paper identifies r = 0.05 as break-even onset."
                if abs(target_r - 0.05) < 1e-6
                else f"Signal Regime (r = {target_r:.2f}): Evaluating statistical significance under Bonferroni alpha' = {BONFERRONI_ALPHA}."
            )
        ),
        "generated_at": datetime.utcnow().isoformat() + "Z",
        "is_synthetic_demo_result": True,
    }

    if persist:
        with db_session() as conn:
            conn.execute(
                """
                INSERT INTO experiment_runs (experiment_type, params_json, results_json, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (
                    "correlation_single",
                    json.dumps({"target_correlation": target_r}),
                    json.dumps(result),
                    result["generated_at"],
                ),
            )
    return result


def run_all_correlation_experiments(persist: bool = True) -> Dict[str, Any]:
    """Run Controlled Correlation Sensitivity across all 7 correlation levels from the paper."""
    X_encoded, y = load_ds1_encoded()
    X_np = X_encoded.to_numpy()

    # Compute baseline once on the exact shared 5-fold CV split
    baseline_res = evaluate_model_cv(lambda: XGBClassifier(**XGBOOST_PARAMS), X_np, y, n_splits=CV_FOLDS)

    sweep_results: List[Dict[str, Any]] = []
    for r in CORRELATION_LEVELS:
        sentiment_col = generate_controlled_sentiment_feature(y, target_r=r)
        comp = _run_paired_xgboost_comparison(X_np, sentiment_col, y, baseline_res=baseline_res)
        decision = evaluate_build_vs_skip_decision(
            sentiment_available=True,
            measured_correlation=comp["measured_pearson_r"],
            baseline_auc=comp["baseline_auc_mean"],
            enhanced_auc=comp["enhanced_auc_mean"],
            p_value=comp["p_value"],
        )
        sweep_results.append(
            {
                "target_correlation": round(float(r), 2),
                **{k: v for k, v in comp.items() if k != "baseline_raw"},
                "decision_framework": decision,
            }
        )

    payload = {
        "experiment": "Controlled Correlation Sensitivity Sweep",
        "correlation_levels": CORRELATION_LEVELS,
        "bonferroni_threshold": BONFERRONI_ALPHA,
        "num_tests": NUM_CORRELATION_TESTS,
        "cv_folds": CV_FOLDS,
        "baseline_auc_mean": round(baseline_res["auc_roc_mean"], 5),
        "baseline_auc_std": round(baseline_res["auc_roc_std"], 5),
        "results": sweep_results,
        "generated_at": datetime.utcnow().isoformat() + "Z",
        "is_synthetic_demo_result": True,
    }

    if persist:
        with db_session() as conn:
            conn.execute(
                """
                INSERT INTO experiment_runs (experiment_type, params_json, results_json, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (
                    "correlation_sweep",
                    json.dumps({"levels": CORRELATION_LEVELS}),
                    json.dumps(payload),
                    payload["generated_at"],
                ),
            )
    return payload


def run_random_feature_control(persist: bool = True) -> Dict[str, Any]:
    """Run Negative Control Experiment with an independent Gaussian random feature R ~ N(0, 1)."""
    X_encoded, y = load_ds1_encoded()
    X_np = X_encoded.to_numpy()

    rng = np.random.default_rng(RANDOM_SEED + 999)
    random_feature = rng.normal(0.0, 1.0, size=len(y))
    comp = _run_paired_xgboost_comparison(X_np, random_feature, y)

    result = {
        "experiment": "Random Feature Negative Control R ~ N(0, 1)",
        **{k: v for k, v in comp.items() if k != "baseline_raw"},
        "control_passed": not comp["is_significant"],
        "interpretation": (
            "Negative control confirmed: independent Gaussian feature R ~ N(0,1) produced no statistically significant AUC-ROC gain."
            if not comp["is_significant"]
            else "Unexpected variance exceeded significance threshold."
        ),
        "generated_at": datetime.utcnow().isoformat() + "Z",
        "is_synthetic_demo_result": True,
    }

    if persist:
        with db_session() as conn:
            conn.execute(
                """
                INSERT INTO experiment_runs (experiment_type, params_json, results_json, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (
                    "random_control",
                    json.dumps({"distribution": "N(0,1)"}),
                    json.dumps(result),
                    result["generated_at"],
                ),
            )
    return result


def _columns_for_original_group(encoded_columns: List[str], orig_cols: List[str]) -> List[str]:
    """Match encoded column names originating from a list of raw feature columns."""
    matched: List[str] = []
    for col in encoded_columns:
        for orig in orig_cols:
            if col == orig or col.startswith(f"{orig}_"):
                matched.append(col)
                break
    return matched


def run_feature_ablation_study(sentiment_r: float = 0.20, persist: bool = True) -> Dict[str, Any]:
    """Run Feature Group Ablation Study across the 5 paper configurations."""
    X_encoded, y = load_ds1_encoded()
    cols = list(X_encoded.columns)
    sentiment_col = generate_controlled_sentiment_feature(y, target_r=sentiment_r)

    X_with_sent = X_encoded.copy()
    X_with_sent["__sentiment_polarity__"] = sentiment_col

    behav_cols = set(_columns_for_original_group(cols, BEHAVIORAL_ORIGINAL_COLS))
    comm_cols = set(_columns_for_original_group(cols, COMMUNICATION_ORIGINAL_COLS))
    firm_cols = _columns_for_original_group(cols, FIRMOGRAPHIC_ORIGINAL_COLS)

    configs = [
        ("Full Feature System", list(X_with_sent.columns)),
        ("Without Sentiment", cols),
        ("Without Behavioral Features", [c for c in X_with_sent.columns if c not in behav_cols]),
        ("Without Communication Features", [c for c in X_with_sent.columns if c not in comm_cols]),
        ("Firmographic Features Only", firm_cols),
    ]

    ablation_rows: List[Dict[str, Any]] = []
    full_auc = None
    for config_name, selected_cols in configs:
        X_sub = X_with_sent[selected_cols].to_numpy()
        res = evaluate_model_cv(lambda: XGBClassifier(**XGBOOST_PARAMS), X_sub, y, n_splits=CV_FOLDS)
        if full_auc is None:
            full_auc = res["auc_roc_mean"]
        ablation_rows.append(
            {
                "configuration": config_name,
                "feature_count": len(selected_cols),
                "auc_roc_mean": round(res["auc_roc_mean"], 5),
                "auc_roc_std": round(res["auc_roc_std"], 5),
                "delta_vs_full": round(res["auc_roc_mean"] - full_auc, 5),
                "precision_mean": round(res["precision_mean"], 5),
                "recall_mean": round(res["recall_mean"], 5),
                "f1_mean": round(res["f1_mean"], 5),
            }
        )

    payload = {
        "experiment": "Feature Group Ablation Study",
        "sentiment_correlation_used": sentiment_r,
        "cv_folds": CV_FOLDS,
        "results": ablation_rows,
        "generated_at": datetime.utcnow().isoformat() + "Z",
        "is_synthetic_demo_result": True,
    }

    if persist:
        with db_session() as conn:
            conn.execute(
                """
                INSERT INTO experiment_runs (experiment_type, params_json, results_json, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (
                    "ablation_study",
                    json.dumps({"sentiment_r": sentiment_r}),
                    json.dumps(payload),
                    payload["generated_at"],
                ),
            )
    return payload


def get_latest_experiment_by_type(experiment_type: str) -> Optional[Dict[str, Any]]:
    """Fetch the most recent persisted experiment output of a given type."""
    with db_session() as conn:
        row = conn.execute(
            "SELECT results_json FROM experiment_runs WHERE experiment_type = ? ORDER BY id DESC LIMIT 1",
            (experiment_type,),
        ).fetchone()
        if row:
            return json.loads(row["results_json"])
    return None
