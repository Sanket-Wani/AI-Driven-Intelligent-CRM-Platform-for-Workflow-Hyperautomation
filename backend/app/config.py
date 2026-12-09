"""Configuration, constants, and research paper reference parameters."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = BASE_DIR.parent
DATA_DIR = PROJECT_ROOT / "data"
EXPORTS_DIR = DATA_DIR / "exports"
DB_PATH = BASE_DIR / "crm_demo.db"

RANDOM_SEED = 42

# Research Experiment Parameters (Section 2)
XGBOOST_PARAMS = {
    "n_estimators": 200,
    "max_depth": 6,
    "learning_rate": 0.1,
    "random_state": RANDOM_SEED,
    "eval_metric": "logloss",
    "n_jobs": -1,
}

CV_FOLDS = 5
ALPHA = 0.05
NUM_CORRELATION_TESTS = 7
BONFERRONI_ALPHA = 0.0071  # 0.05 / 7 rounded per paper specification; significance condition: p < 0.0071
CORRELATION_LEVELS = [0.00, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50]
BREAK_EVEN_CORRELATION = 0.05

# Sentiment Categories & Distributions (Section 7 & 10A)
SENTIMENT_CLASSES = ["Positive", "Neutral", "Negative", "Frustrated", "Angry"]
SENTIMENT_DISTRIBUTION = {
    "Positive": 0.22,
    "Neutral": 0.35,
    "Negative": 0.20,
    "Frustrated": 0.13,
    "Angry": 0.10,
}

SENTIMENT_POLARITY_RANGES = {
    "Positive": (0.50, 0.96),
    "Neutral": (-0.15, 0.15),
    "Negative": (-0.55, -0.20),
    "Frustrated": (-0.82, -0.45),
    "Angry": (-1.00, -0.75),
}

# Six-Stage CRM Pipeline (Section 5 & 8)
PIPELINE_STAGES = [
    "Lead Discovery",
    "Verification",
    "Contact",
    "Nurturing",
    "Conversion",
    "Onboarding",
]

LEAD_STATUSES = [
    "New",
    "Contacted",
    "Qualified",
    "Nurturing",
    "Converted",
    "Lost",
]

# Paper Reference Results (Section 12) - Clearly separated from live runs
PAPER_REFERENCE_RESULTS = {
    "label": "Published Paper Reference Values (Static Benchmark — Not Live Experimental Output)",
    "baseline_models": [
        {"model": "Logistic Regression", "auc_roc": 0.978, "std": 0.004},
        {"model": "Random Forest", "auc_roc": 0.973, "std": 0.004},
        {"model": "XGBoost", "auc_roc": 0.979, "std": 0.003},
    ],
    "sentiment_sensitivity": [
        {"r": 0.00, "finding": "No meaningful predictive improvement (supports H1 null hypothesis)", "reported_auc": None, "significant": False},
        {"r": 0.05, "finding": "Break-even threshold; reported statistically significant improvement (supports H2)", "reported_auc": None, "significant": True},
        {"r": 0.10, "finding": "Statistically significant improvement over baseline", "reported_auc": None, "significant": True},
        {"r": 0.15, "finding": "Statistically significant improvement over baseline", "reported_auc": None, "significant": True},
        {"r": 0.20, "finding": "AUC-ROC reaches 0.987 (+0.008 over 0.979 baseline)", "reported_auc": 0.987, "significant": True},
        {"r": 0.30, "finding": "Further improvement over baseline", "reported_auc": None, "significant": True},
        {"r": 0.50, "finding": "Highest tested correlation level", "reported_auc": None, "significant": True},
    ],
    "key_findings": {
        "baseline_xgboost_auc": 0.979,
        "xgboost_sentiment_r020_auc": 0.987,
        "break_even_threshold": 0.05,
        "bonferroni_significance_level": 0.0071,
    },
}

# Appendix Pipeline Simulation Constants (Section 13)
PIPELINE_SIMULATION_PARADIGMS = [
    {"paradigm": "Manual", "mean_cycle_days": 26.1, "description": "Fully manual lead qualification, outreach, and follow-up"},
    {"paradigm": "Partial Automation", "mean_cycle_days": 12.0, "description": "Rule-based email sequences without orchestrated scoring"},
    {"paradigm": "DAG-based Automation", "mean_cycle_days": 3.3, "description": "Six-stage multi-agent DAG orchestration with predictive scoring"},
]

PIPELINE_SPEEDUP_SCENARIOS = [
    {"scenario": "Conservative", "speedup": "2x", "multiplier": 2.0, "projected_mean_days": 13.1},
    {"scenario": "Moderate", "speedup": "4x", "multiplier": 4.0, "projected_mean_days": 6.4},
    {"scenario": "Aggressive", "speedup": "8x", "multiplier": 8.0, "projected_mean_days": 3.3},
    {"scenario": "Extreme", "speedup": "16x", "multiplier": 16.0, "projected_mean_days": 1.7},
]
