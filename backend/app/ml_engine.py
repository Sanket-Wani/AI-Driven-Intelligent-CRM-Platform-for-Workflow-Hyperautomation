"""Machine Learning engine for model comparison, 5-fold CV, feature importance, and lead scoring."""

import json
import time
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from app.config import CV_FOLDS, DATA_DIR, RANDOM_SEED, XGBOOST_PARAMS
from app.data_generator import DS1_FEATURE_COLUMNS, ensure_datasets_generated
from app.database import db_session

# Cached inference artifacts
_CACHED_MODEL: Optional[XGBClassifier] = None
_CACHED_FEATURE_COLUMNS: Optional[List[str]] = None
_CACHED_FEATURE_IMPORTANCES: Optional[List[Dict[str, Any]]] = None
_CACHED_DS1_ENCODED: Optional[Tuple[pd.DataFrame, np.ndarray]] = None


def load_ds1_encoded() -> Tuple[pd.DataFrame, np.ndarray]:
    """Load DS-1 and return the exact 166-column encoded DataFrame and binary target array."""
    global _CACHED_DS1_ENCODED
    if _CACHED_DS1_ENCODED is not None:
        return _CACHED_DS1_ENCODED

    ensure_datasets_generated(force=False)
    df = pd.read_csv(DATA_DIR / "ds1_lead_scoring.csv")
    X_encoded = pd.get_dummies(df[DS1_FEATURE_COLUMNS], drop_first=False, dtype=float)
    y = df["Converted"].astype(int).to_numpy()
    _CACHED_DS1_ENCODED = (X_encoded, y)
    return X_encoded, y


def invalidate_ml_cache() -> None:
    """Clear cached ML artifacts when datasets are regenerated."""
    global _CACHED_MODEL, _CACHED_FEATURE_COLUMNS, _CACHED_FEATURE_IMPORTANCES, _CACHED_DS1_ENCODED
    _CACHED_MODEL = None
    _CACHED_FEATURE_COLUMNS = None
    _CACHED_FEATURE_IMPORTANCES = None
    _CACHED_DS1_ENCODED = None


def _build_models() -> Dict[str, Any]:
    return {
        "XGBoost": XGBClassifier(**XGBOOST_PARAMS),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=14,
            random_state=RANDOM_SEED,
            n_jobs=-1,
        ),
        "Logistic Regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(solver="liblinear", C=0.5, max_iter=1000, random_state=RANDOM_SEED)),
            ]
        ),
    }


def evaluate_model_cv(
    model_builder,
    X: np.ndarray,
    y: np.ndarray,
    n_splits: int = CV_FOLDS,
) -> Dict[str, Any]:
    """Evaluate a model across shared Stratified 5-Fold CV splits."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_SEED)
    fold_metrics: List[Dict[str, float]] = []

    t_start = time.perf_counter()
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X, y), start=1):
            model = model_builder()
            model.fit(X[train_idx], y[train_idx])
            y_prob = model.predict_proba(X[val_idx])[:, 1]
            y_pred = (y_prob >= 0.5).astype(int)

            fold_metrics.append(
                {
                    "fold": fold_idx,
                    "auc_roc": float(roc_auc_score(y[val_idx], y_prob)),
                    "precision": float(precision_score(y[val_idx], y_pred, zero_division=0)),
                    "recall": float(recall_score(y[val_idx], y_pred, zero_division=0)),
                    "f1_score": float(f1_score(y[val_idx], y_pred, zero_division=0)),
                }
            )
    elapsed = time.perf_counter() - t_start

    aucs = [m["auc_roc"] for m in fold_metrics]
    precs = [m["precision"] for m in fold_metrics]
    recs = [m["recall"] for m in fold_metrics]
    f1s = [m["f1_score"] for m in fold_metrics]

    return {
        "auc_roc_mean": float(np.mean(aucs)),
        "auc_roc_std": float(np.std(aucs, ddof=1)),
        "precision_mean": float(np.mean(precs)),
        "precision_std": float(np.std(precs, ddof=1)),
        "recall_mean": float(np.mean(recs)),
        "recall_std": float(np.std(recs, ddof=1)),
        "f1_mean": float(np.mean(f1s)),
        "f1_std": float(np.std(f1s, ddof=1)),
        "fold_aucs": aucs,
        "folds": fold_metrics,
        "elapsed_seconds": round(elapsed, 3),
    }


def ensure_scoring_model() -> Tuple[XGBClassifier, List[str], List[Dict[str, Any]]]:
    """Ensure the operational XGBoost inference model is trained and cached."""
    global _CACHED_MODEL, _CACHED_FEATURE_COLUMNS, _CACHED_FEATURE_IMPORTANCES
    if _CACHED_MODEL is not None and _CACHED_FEATURE_COLUMNS is not None and _CACHED_FEATURE_IMPORTANCES is not None:
        return _CACHED_MODEL, _CACHED_FEATURE_COLUMNS, _CACHED_FEATURE_IMPORTANCES

    X_encoded, y = load_ds1_encoded()
    model = XGBClassifier(**XGBOOST_PARAMS)
    model.fit(X_encoded.to_numpy(), y)

    importances = model.feature_importances_
    cols = list(X_encoded.columns)
    top_idx = np.argsort(importances)[::-1][:20]
    feat_list = [
        {"feature": cols[i], "importance": round(float(importances[i]), 5)}
        for i in top_idx
    ]

    _CACHED_MODEL = model
    _CACHED_FEATURE_COLUMNS = cols
    _CACHED_FEATURE_IMPORTANCES = feat_list
    return model, cols, feat_list


def train_and_evaluate_all_models(persist: bool = True) -> Dict[str, Any]:
    """Train and compare XGBoost, Random Forest, and Logistic Regression using Stratified 5-Fold CV."""
    X_encoded, y = load_ds1_encoded()
    X_np = X_encoded.to_numpy()

    builders = {
        "XGBoost": lambda: XGBClassifier(**XGBOOST_PARAMS),
        "Random Forest": lambda: RandomForestClassifier(
            n_estimators=200,
            max_depth=14,
            random_state=RANDOM_SEED,
            n_jobs=-1,
        ),
        "Logistic Regression": lambda: Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(solver="liblinear", C=0.5, max_iter=1000, random_state=RANDOM_SEED)),
            ]
        ),
    }

    comparison = []
    for name, builder in builders.items():
        res = evaluate_model_cv(builder, X_np, y, n_splits=CV_FOLDS)
        comparison.append({"model": name, **res})

    _, _, feat_importances = ensure_scoring_model()

    payload = {
        "dataset": "DS-1 (Synthetic X-Education Approximation)",
        "records": int(len(y)),
        "original_features": len(DS1_FEATURE_COLUMNS),
        "encoded_features": int(X_encoded.shape[1]),
        "cv_folds": CV_FOLDS,
        "xgboost_config": {
            "n_estimators": XGBOOST_PARAMS["n_estimators"],
            "max_depth": XGBOOST_PARAMS["max_depth"],
            "learning_rate": XGBOOST_PARAMS["learning_rate"],
        },
        "models": comparison,
        "feature_importances": feat_importances,
        "generated_at": datetime.utcnow().isoformat() + "Z",
        "is_synthetic_demo_result": True,
    }

    if persist:
        with db_session() as conn:
            conn.execute(
                """
                INSERT INTO model_runs (dataset_name, results_json, feature_importances_json, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (
                    payload["dataset"],
                    json.dumps(payload),
                    json.dumps(feat_importances),
                    payload["generated_at"],
                ),
            )

    return payload


def get_latest_model_comparison() -> Optional[Dict[str, Any]]:
    """Retrieve the latest persisted model comparison run if available."""
    with db_session() as conn:
        row = conn.execute(
            "SELECT results_json FROM model_runs ORDER BY id DESC LIMIT 1"
        ).fetchone()
        if row:
            return json.loads(row["results_json"])
    return None


def _company_size_to_count(size: str) -> int:
    mapping = {
        "1-50": 25,
        "51-200": 120,
        "201-500": 350,
        "501-1000": 750,
        "1000+": 2500,
    }
    return mapping.get(size, 150)


def lead_dict_to_feature_row(lead: Dict[str, Any]) -> Dict[str, Any]:
    """Map an operational CRM lead record into the 37-feature schema used by the trained XGBoost model."""
    visits = max(int(lead.get("website_visits", 0)), 0)
    page_views = max(int(lead.get("page_views", 0)), 0)
    ppv = round(page_views / max(visits, 1), 2)
    act_score = float(lead.get("asymmetrique_activity_score", 14.0))
    prof_score = float(lead.get("asymmetrique_profile_score", 16.0))

    return {
        "TotalVisits": visits,
        "Total Time Spent on Website": int(lead.get("time_on_website", 0)),
        "Page Views Per Visit": ppv,
        "Asymmetrique Activity Score": act_score,
        "Asymmetrique Profile Score": prof_score,
        "Email Engagement Score": float(lead.get("email_engagement", 0.45)),
        "Previous Interactions": int(lead.get("previous_interactions", 0)),
        "Days Since Last Activity": 5 if int(lead.get("previous_interactions", 0)) >= 2 else 14,
        "Company Employee Count": _company_size_to_count(str(lead.get("company_size", "51-200"))),
        "Response Latency Hours": 6.0 if float(lead.get("email_engagement", 0.45)) >= 0.5 else 22.0,
        "Lead Origin": lead.get("lead_origin", "Landing Page Submission"),
        "Lead Source": lead.get("lead_source", "Organic Search"),
        "Last Activity": lead.get("last_activity", "Email Opened"),
        "Country": lead.get("country", "United States"),
        "Specialization": "Business Administration",
        "How did you hear about X Education": "Online Search",
        "What is your current occupation": lead.get("occupation", "Working Professional"),
        "What matters most to you in choosing a course": "Better Career Prospects",
        "Tags": lead.get("tags", "Will revert after reading the email"),
        "Lead Quality": lead.get("lead_quality", "Might be"),
        "Lead Profile": "Potential Lead" if act_score >= 14.5 else "Other Leads",
        "City": lead.get("city", "San Francisco"),
        "Asymmetrique Activity Index": "01.High" if act_score >= 15.0 else ("02.Medium" if act_score >= 13.0 else "03.Low"),
        "Asymmetrique Profile Index": "01.High" if prof_score >= 17.0 else ("02.Medium" if prof_score >= 14.5 else "03.Low"),
        "Last Notable Activity": lead.get("last_activity", "Email Opened"),
        "Industry": lead.get("industry", "Technology"),
        "Company Size": lead.get("company_size", "51-200"),
        "Do Not Email": "No",
        "Do Not Call": "No",
        "Search": "No",
        "Magazine": "No",
        "Newspaper Article": "No",
        "X Education Forums": "No",
        "Newspaper": "No",
        "Digital Advertisement": "No",
        "Through Recommendations": "No",
        "A free copy of Mastering The Interview": "Yes" if float(lead.get("email_engagement", 0.45)) > 0.5 else "No",
    }


def predict_lead_score(lead: Dict[str, Any]) -> Dict[str, Any]:
    """Score a single lead using the trained XGBoost model."""
    model, feature_cols, _ = ensure_scoring_model()
    raw_row = lead_dict_to_feature_row(lead)
    df_row = pd.DataFrame([raw_row])[DS1_FEATURE_COLUMNS]
    encoded = pd.get_dummies(df_row, drop_first=False, dtype=float)
    aligned = encoded.reindex(columns=feature_cols, fill_value=0.0)

    prob = float(model.predict_proba(aligned.to_numpy())[0, 1])
    if prob >= 0.70:
        priority = "High"
    elif prob >= 0.40:
        priority = "Medium"
    else:
        priority = "Low"

    return {
        "conversion_probability": round(prob, 4),
        "conversion_percentage": round(prob * 100.0, 1),
        "lead_priority": priority,
        "predicted_conversion": bool(prob >= 0.50),
    }


def rescore_all_leads_in_db() -> int:
    """Batch score all leads stored in SQLite using the trained XGBoost model."""
    model, feature_cols, _ = ensure_scoring_model()
    with db_session() as conn:
        rows = conn.execute("SELECT * FROM leads").fetchall()
        if not rows:
            return 0
        raw_rows = [lead_dict_to_feature_row(dict(r)) for r in rows]
        df_batch = pd.DataFrame(raw_rows)[DS1_FEATURE_COLUMNS]
        encoded = pd.get_dummies(df_batch, drop_first=False, dtype=float)
        aligned = encoded.reindex(columns=feature_cols, fill_value=0.0)
        probs = model.predict_proba(aligned.to_numpy())[:, 1]

        now_iso = datetime.utcnow().isoformat() + "Z"
        for row, prob in zip(rows, probs):
            p = float(prob)
            priority = "High" if p >= 0.70 else ("Medium" if p >= 0.40 else "Low")
            pred_conv = 1 if p >= 0.50 else 0
            conn.execute(
                """
                UPDATE leads
                SET conversion_probability = ?, lead_priority = ?, predicted_conversion = ?, updated_at = ?
                WHERE lead_id = ?
                """,
                (round(p, 4), priority, pred_conv, now_iso, row["lead_id"]),
            )
    return len(rows)
