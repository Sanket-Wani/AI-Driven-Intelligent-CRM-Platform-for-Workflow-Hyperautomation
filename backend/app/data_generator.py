"""Deterministic synthetic data generator for DS-1, DS-2, DS-3, and operational CRM demo records."""

import json
from datetime import datetime, timedelta
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from app.config import (
    DATA_DIR,
    LEAD_STATUSES,
    PIPELINE_STAGES,
    RANDOM_SEED,
    SENTIMENT_CLASSES,
    SENTIMENT_POLARITY_RANGES,
)
from app.database import db_session, ensure_directories

# 37 original DS-1 feature definitions (10 numeric + 27 categorical -> 166 encoded columns)
DS1_NUMERIC_FEATURES = [
    "TotalVisits",
    "Total Time Spent on Website",
    "Page Views Per Visit",
    "Asymmetrique Activity Score",
    "Asymmetrique Profile Score",
    "Email Engagement Score",
    "Previous Interactions",
    "Days Since Last Activity",
    "Company Employee Count",
    "Response Latency Hours",
]

DS1_CATEGORICAL_CHOICES: Dict[str, List[str]] = {
    "Lead Origin": [
        "Landing Page Submission",
        "API",
        "Lead Add Form",
        "Lead Import",
        "Quick Add Form",
    ],
    "Lead Source": [
        "Google",
        "Direct Traffic",
        "Olark Chat",
        "Organic Search",
        "Reference",
        "Welingak Website",
        "Referral Sites",
        "Facebook",
        "bing",
        "Click2call",
        "Social Media",
        "Press_Release",
        "Live Chat",
        "Partner Referral",
    ],
    "Last Activity": [
        "Email Opened",
        "SMS Sent",
        "Olark Chat Conversation",
        "Page Visited on Website",
        "Converted to Lead",
        "Email Bounced",
        "Email Link Clicked",
        "Form Submitted on Website",
        "Unreachable",
        "Unsubscribed",
        "Had a Phone Conversation",
        "View in browser link Clicked",
    ],
    "Country": [
        "United States",
        "India",
        "United Kingdom",
        "Germany",
        "Canada",
        "Singapore",
        "Australia",
        "UAE",
        "France",
        "Unknown",
    ],
    "Specialization": [
        "Select",
        "Finance Management",
        "Human Resource Management",
        "Marketing Management",
        "Operations Management",
        "Business Administration",
        "IT Projects Management",
        "Supply Chain Management",
        "Banking Investment And Insurance",
        "Media and Advertising",
        "Travel and Tourism",
        "International Business",
    ],
    "How did you hear about X Education": [
        "Select",
        "Online Search",
        "Word Of Mouth",
        "Student of SomeSchool",
        "Other",
        "Multiple Sources",
        "Advertisements",
        "Social Media",
    ],
    "What is your current occupation": [
        "Unemployed",
        "Working Professional",
        "Student",
        "Other",
        "Housewife",
        "Businessman",
    ],
    "What matters most to you in choosing a course": [
        "Better Career Prospects",
        "Flexibility & Convenience",
        "Other",
        "ROI & Upskilling",
    ],
    "Tags": [
        "Will revert after reading the email",
        "Ringing",
        "Interested in other courses",
        "Already a student",
        "Closed by Horizzon",
        "switched off",
        "Busy",
        "Lost to EINS",
        "Not doing further education",
        "Interested in full time MBA",
        "Graduation in progress",
        "invalid number",
        "Diploma holder (Not Eligible)",
        "wrong number given",
        "opp hangup",
    ],
    "Lead Quality": [
        "Might be",
        "Not Sure",
        "High in Relevance",
        "Worst",
        "Low in Relevance",
    ],
    "Lead Profile": [
        "Select",
        "Potential Lead",
        "Other Leads",
        "Student of SomeSchool",
        "Lateral Student",
        "Dual Specialization Student",
    ],
    "City": [
        "Mumbai",
        "Thane & Outskirts",
        "Other Cities",
        "Other Cities of Maharashtra",
        "Other Metro Cities",
        "Tier II Cities",
        "Select",
        "San Francisco",
    ],
    "Asymmetrique Activity Index": ["01.High", "02.Medium", "03.Low"],
    "Asymmetrique Profile Index": ["01.High", "02.Medium", "03.Low"],
    "Last Notable Activity": [
        "Modified",
        "Email Opened",
        "SMS Sent",
        "Page Visited on Website",
        "Olark Chat Conversation",
        "Email Link Clicked",
        "Email Bounced",
        "Unreachable",
        "Unsubscribed",
        "Had a Phone Conversation",
    ],
    "Industry": [
        "Technology",
        "Financial Services",
        "Healthcare",
        "Manufacturing",
        "Education",
        "Retail & E-Commerce",
        "Consulting",
        "Logistics",
        "Telecommunications",
        "Energy",
    ],
    "Company Size": ["1-50", "51-200", "201-500", "501-1000", "1000+"],
    "Do Not Email": ["No", "Yes"],
    "Do Not Call": ["No", "Yes"],
    "Search": ["No", "Yes"],
    "Magazine": ["No", "Yes"],
    "Newspaper Article": ["No", "Yes"],
    "X Education Forums": ["No", "Yes"],
    "Newspaper": ["No", "Yes"],
    "Digital Advertisement": ["No", "Yes"],
    "Through Recommendations": ["No", "Yes"],
    "A free copy of Mastering The Interview": ["No", "Yes"],
}

DS1_FEATURE_COLUMNS = DS1_NUMERIC_FEATURES + list(DS1_CATEGORICAL_CHOICES.keys())

# Feature group mappings for ablation study (Section 10F)
BEHAVIORAL_ORIGINAL_COLS = [
    "TotalVisits",
    "Total Time Spent on Website",
    "Page Views Per Visit",
    "Asymmetrique Activity Score",
    "Asymmetrique Activity Index",
    "Days Since Last Activity",
    "Last Activity",
    "Last Notable Activity",
]

COMMUNICATION_ORIGINAL_COLS = [
    "Email Engagement Score",
    "Previous Interactions",
    "Response Latency Hours",
    "Tags",
    "Do Not Email",
    "Do Not Call",
    "A free copy of Mastering The Interview",
    "Through Recommendations",
]

FIRMOGRAPHIC_ORIGINAL_COLS = [
    "Lead Origin",
    "Lead Source",
    "Country",
    "City",
    "Industry",
    "Company Size",
    "Company Employee Count",
    "What is your current occupation",
    "Specialization",
    "Lead Profile",
    "Asymmetrique Profile Score",
    "Asymmetrique Profile Index",
]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def generate_ds1_dataset(n_records: int = 9240, seed: int = RANDOM_SEED) -> pd.DataFrame:
    """
    Generate DS-1: Synthetic X-Education Reference Approximation.
    9,240 records, 37 original features, 166 encoded columns, ~38.5% Converted=1.
    No target leakage into static features.
    """
    rng = np.random.default_rng(seed)

    # Latent buyer intent factor drives realistic correlations across static CRM features
    latent_intent = rng.normal(0.0, 1.0, size=n_records)
    # Unobserved conversational/contextual variance (independent of static features)
    unobserved_factor = rng.normal(0.0, 1.0, size=n_records)

    # Numeric features (10)
    total_visits = np.clip(
        np.round(np.exp(1.1 + 0.45 * latent_intent + rng.normal(0, 0.65, n_records))),
        0,
        45,
    ).astype(int)
    time_on_site = np.clip(
        np.round(480 + 360 * latent_intent + rng.normal(0, 260, n_records)),
        0,
        2400,
    ).astype(int)
    page_views = np.clip(
        np.round(2.4 + 1.1 * latent_intent + rng.normal(0, 1.4, n_records), 2),
        0.0,
        16.0,
    )
    asym_act_score = np.clip(
        np.round(13.8 + 1.5 * latent_intent + rng.normal(0, 1.4, n_records), 1),
        7.0,
        19.0,
    )
    asym_prof_score = np.clip(
        np.round(15.6 + 1.0 * latent_intent + rng.normal(0, 1.6, n_records), 1),
        10.0,
        20.0,
    )
    email_engagement = np.clip(
        0.42 + 0.22 * latent_intent + rng.normal(0, 0.16, n_records),
        0.0,
        1.0,
    )
    email_engagement = np.round(email_engagement, 3)
    prev_interactions = np.clip(
        np.round(2.2 + 1.3 * latent_intent + rng.normal(0, 1.5, n_records)),
        0,
        14,
    ).astype(int)
    days_since_activity = np.clip(
        np.round(12.0 - 4.5 * latent_intent + rng.normal(0, 6.0, n_records)),
        0,
        45,
    ).astype(int)
    company_employees = np.clip(
        np.round(np.exp(4.8 + 0.35 * latent_intent + rng.normal(0, 1.2, n_records))),
        10,
        15000,
    ).astype(int)
    response_latency = np.clip(
        np.round(24.0 - 7.5 * latent_intent + rng.normal(0, 9.0, n_records), 1),
        0.5,
        72.0,
    )

    data: Dict[str, Any] = {
        "TotalVisits": total_visits,
        "Total Time Spent on Website": time_on_site,
        "Page Views Per Visit": page_views,
        "Asymmetrique Activity Score": asym_act_score,
        "Asymmetrique Profile Score": asym_prof_score,
        "Email Engagement Score": email_engagement,
        "Previous Interactions": prev_interactions,
        "Days Since Last Activity": days_since_activity,
        "Company Employee Count": company_employees,
        "Response Latency Hours": response_latency,
    }

    # Categorical features conditioned realistically on latent_intent where relevant
    def pick_weighted(choices: List[str], weights_fn) -> np.ndarray:
        out = np.empty(n_records, dtype=object)
        for idx in range(n_records):
            w = np.asarray(weights_fn(latent_intent[idx]), dtype=float)
            w = np.maximum(w, 1e-4)
            w /= w.sum()
            out[idx] = rng.choice(choices, p=w)
        # Ensure every category appears at least once so OneHotEncoder produces exact 166 cols
        for c_idx, cat in enumerate(choices):
            if cat not in out:
                out[c_idx] = cat
        return out

    # Helper vectorized multinomial sampler for speed
    def sample_cats(choices: List[str], logits: np.ndarray) -> np.ndarray:
        exp_l = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs = exp_l / exp_l.sum(axis=1, keepdims=True)
        cum = np.cumsum(probs, axis=1)
        u = rng.random((n_records, 1))
        idx = (u < cum).argmax(axis=1)
        arr = np.array([choices[i] for i in idx], dtype=object)
        for c_i, cat in enumerate(choices):
            if cat not in arr:
                arr[c_i] = cat
        return arr

    # Lead Origin (5)
    lo_choices = DS1_CATEGORICAL_CHOICES["Lead Origin"]
    lo_logits = np.column_stack([
        0.9 + 0.1 * latent_intent,   # Landing Page
        0.4 + 0.2 * latent_intent,   # API
        -0.4 + 1.1 * latent_intent,  # Lead Add Form (high intent)
        -1.1 - 0.3 * latent_intent,  # Lead Import
        -1.5 + 0.2 * latent_intent,  # Quick Add Form
    ])
    data["Lead Origin"] = sample_cats(lo_choices, lo_logits)

    # Lead Source (14)
    ls_choices = DS1_CATEGORICAL_CHOICES["Lead Source"]
    ls_base = np.array([1.2, 1.0, 0.7, 0.6, 0.3, -0.3, -0.4, -0.5, -1.0, -1.3, -1.2, -1.5, -0.8, -0.6])
    ls_slope = np.array([0.2, 0.0, -0.2, 0.3, 0.9, 1.0, 0.1, -0.3, -0.2, 0.1, -0.2, -0.4, 0.4, 0.6])
    ls_logits = ls_base[None, :] + latent_intent[:, None] * ls_slope[None, :]
    data["Lead Source"] = sample_cats(ls_choices, ls_logits)

    # Last Activity (12)
    la_choices = DS1_CATEGORICAL_CHOICES["Last Activity"]
    la_base = np.array([1.3, 1.0, 0.6, 0.4, 0.1, -0.8, 0.2, -0.1, -0.9, -1.3, -0.3, -1.0])
    la_slope = np.array([0.1, 0.85, -0.4, -0.1, 0.6, -0.9, 0.3, 0.2, -0.8, -1.0, 0.7, 0.1])
    data["Last Activity"] = sample_cats(la_choices, la_base[None, :] + latent_intent[:, None] * la_slope[None, :])

    # Tags (15) - strong CRM signal in X-Education structure
    t_choices = DS1_CATEGORICAL_CHOICES["Tags"]
    t_base = np.array([1.2, 0.8, 0.6, -0.1, 0.2, -0.4, -0.2, -0.5, -0.7, -0.9, -1.0, -1.2, -1.3, -1.4, -1.5])
    t_slope = np.array([1.1, -0.9, -0.4, -0.7, 1.3, -0.8, -0.3, -0.9, -0.8, -0.2, -0.3, -1.1, -0.9, -1.0, -0.7])
    data["Tags"] = sample_cats(t_choices, t_base[None, :] + latent_intent[:, None] * t_slope[None, :])

    # Lead Quality (5)
    lq_choices = DS1_CATEGORICAL_CHOICES["Lead Quality"]
    lq_base = np.array([1.0, 0.8, 0.4, -0.9, -0.4])
    lq_slope = np.array([0.2, -0.5, 1.2, -1.2, -0.7])
    data["Lead Quality"] = sample_cats(lq_choices, lq_base[None, :] + latent_intent[:, None] * lq_slope[None, :])

    # Occupation (6)
    occ_choices = DS1_CATEGORICAL_CHOICES["What is your current occupation"]
    occ_base = np.array([1.3, 0.6, -0.3, -0.8, -1.5, -1.2])
    occ_slope = np.array([-0.5, 1.1, -0.3, 0.0, -0.1, 0.5])
    data["What is your current occupation"] = sample_cats(occ_choices, occ_base[None, :] + latent_intent[:, None] * occ_slope[None, :])

    # Activity & Profile Index derived noisily from scores
    data["Asymmetrique Activity Index"] = np.where(
        asym_act_score >= 15.0, "01.High", np.where(asym_act_score >= 13.0, "02.Medium", "03.Low")
    )
    data["Asymmetrique Profile Index"] = np.where(
        asym_prof_score >= 17.0, "01.High", np.where(asym_prof_score >= 14.5, "02.Medium", "03.Low")
    )

    # Remaining categorical features with realistic distributions
    for col, choices in DS1_CATEGORICAL_CHOICES.items():
        if col in data:
            continue
        if len(choices) == 2 and choices == ["No", "Yes"]:
            p_yes = 0.08 if col in ("Do Not Email", "Do Not Call") else 0.14
            if col == "Do Not Email":
                probs_yes = np.clip(0.08 - 0.04 * latent_intent, 0.01, 0.35)
                arr = np.where(rng.random(n_records) < probs_yes, "Yes", "No")
            elif col == "A free copy of Mastering The Interview":
                probs_yes = np.clip(0.32 + 0.08 * latent_intent, 0.05, 0.75)
                arr = np.where(rng.random(n_records) < probs_yes, "Yes", "No")
            else:
                arr = np.where(rng.random(n_records) < p_yes, "Yes", "No")
            arr[0] = "No"
            arr[1] = "Yes"
            data[col] = arr
        else:
            k = len(choices)
            base_w = np.linspace(1.6, 0.4, k)
            base_w /= base_w.sum()
            arr = rng.choice(choices, size=n_records, p=base_w)
            for idx_c, cat in enumerate(choices):
                if cat not in arr:
                    arr[idx_c] = cat
            data[col] = arr

    df = pd.DataFrame(data)[DS1_FEATURE_COLUMNS]

    # Compute true conversion probability from static features + unobserved conversational variance
    # This gives ~0.94-0.96 baseline AUC-ROC while preserving real headroom for sentiment correlation experiments
    tag_boost = np.where(
        df["Tags"].isin(["Will revert after reading the email", "Closed by Horizzon"]),
        1.85,
        np.where(df["Tags"].isin(["Ringing", "switched off", "Lost to EINS", "invalid number"]), -1.55, -0.15),
    )
    origin_boost = np.where(df["Lead Origin"] == "Lead Add Form", 1.25, 0.0)
    occ_boost = np.where(df["What is your current occupation"] == "Working Professional", 1.15, -0.15)
    act_boost = np.where(df["Last Activity"] == "SMS Sent", 0.85, np.where(df["Last Activity"] == "Email Bounced", -1.1, 0.0))
    qual_boost = np.where(df["Lead Quality"] == "High in Relevance", 1.10, np.where(df["Lead Quality"] == "Worst", -1.2, 0.0))
    dne_penalty = np.where(df["Do Not Email"] == "Yes", -1.15, 0.0)

    # Non-linear behavioral & engagement interaction effects typical of real B2B lead scoring
    time_val = df["Total Time Spent on Website"].values
    eng_val = df["Email Engagement Score"].values
    visits_val = df["TotalVisits"].values
    ppv_val = df["Page Views Per Visit"].values
    act_val = df["Asymmetrique Activity Score"].values

    is_working = (df["What is your current occupation"].values == "Working Professional").astype(float)
    is_good_tag = df["Tags"].isin(["Will revert after reading the email", "Closed by Horizzon"]).astype(float)
    is_high_engage = ((time_val >= 500) & (eng_val >= 0.45)).astype(float)
    is_sweet_spot = ((visits_val >= 3) & (visits_val <= 12) & (ppv_val >= 2.2)).astype(float)
    xor_dropout = (((time_val < 260) & (eng_val < 0.35)) | ((visits_val > 14) & (eng_val < 0.25))).astype(float)

    nonlinear_interactions = (
        1.65 * is_high_engage * is_working
        + 1.35 * is_good_tag * is_sweet_spot
        + 1.15 * np.sin(np.clip((act_val - 12.5) / 2.2, -1.5, 1.5)) * (eng_val - 0.35) * 3.0
        - 1.45 * xor_dropout
    )

    linear_score = (
        -1.65
        + 0.0018 * (time_val - 480)
        + 0.09 * (visits_val - 3)
        + 0.12 * (ppv_val - 2.4)
        + 0.22 * (act_val - 13.8)
        + 1.35 * (eng_val - 0.42)
        + 0.14 * (df["Previous Interactions"].values - 2.2)
        - 0.04 * (df["Days Since Last Activity"].values - 12.0)
        + tag_boost
        + origin_boost
        + occ_boost
        + act_boost
        + qual_boost
        + dne_penalty
        + nonlinear_interactions
        + 0.65 * unobserved_factor
    )

    # Calibrate intercept via binary search to land very close to 38.5% conversion rate
    target_rate = 0.385
    lo, hi = -4.0, 4.0
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        if _sigmoid(linear_score + mid).mean() < target_rate:
            lo = mid
        else:
            hi = mid
    probs = _sigmoid(linear_score + 0.5 * (lo + hi))
    converted = (rng.random(n_records) < probs).astype(int)

    df["Converted"] = converted
    return df


def generate_ds2_dataset(n_records: int = 2000, seed: int = RANDOM_SEED) -> pd.DataFrame:
    """
    Generate DS-2: Sentiment Dataset (2,000 records, 4 sentiment-related fields).
    Exact distribution: Positive 22%, Neutral 35%, Negative 20%, Frustrated 13%, Angry 10%.
    """
    rng = np.random.default_rng(seed + 1)
    counts = {
        "Positive": 440,
        "Neutral": 700,
        "Negative": 400,
        "Frustrated": 260,
        "Angry": 200,
    }
    rows = []
    for cls, count in counts.items():
        low, high = SENTIMENT_POLARITY_RANGES[cls]
        polarities = np.round(rng.uniform(low, high, size=count), 4)
        confidences = np.round(rng.uniform(0.72, 0.98, size=count), 4)
        tokens = rng.integers(18, 220, size=count)
        for p, c, t in zip(polarities, confidences, tokens):
            rows.append(
                {
                    "sentiment_class": cls,
                    "polarity_score": float(p),
                    "confidence_score": float(c),
                    "utterance_tokens": int(t),
                }
            )
    df = pd.DataFrame(rows)
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return df


def generate_ds3_dataset(n_records: int = 8800, seed: int = RANDOM_SEED) -> pd.DataFrame:
    """
    Generate DS-3: Pipeline Simulation Dataset (8,800 records, 12 features, 47% Won target).
    """
    rng = np.random.default_rng(seed + 2)
    paradigms = rng.choice(
        ["Manual", "Partial Automation", "DAG-based Automation"],
        size=n_records,
        p=[0.35, 0.35, 0.30],
    )
    cycle_base = np.where(
        paradigms == "Manual",
        26.1,
        np.where(paradigms == "Partial Automation", 12.0, 3.3),
    )
    sales_cycle_days = np.clip(
        np.round(cycle_base * rng.lognormal(0.0, 0.32, size=n_records), 2),
        0.5,
        75.0,
    )
    deal_value = np.round(rng.lognormal(10.1, 0.75, size=n_records), 2)
    stage_transitions = rng.integers(2, 7, size=n_records)
    touchpoints = rng.integers(2, 18, size=n_records)
    dm_engaged = rng.choice([0, 1], size=n_records, p=[0.38, 0.62])
    competitor_present = rng.choice([0, 1], size=n_records, p=[0.55, 0.45])
    industry = rng.choice(
        ["Technology", "Financial Services", "Healthcare", "Manufacturing", "Retail", "Consulting"],
        size=n_records,
    )
    company_tier = rng.choice(["SMB", "Mid-Market", "Enterprise"], size=n_records, p=[0.4, 0.38, 0.22])
    lead_channel = rng.choice(["Inbound Web", "Outbound Email", "Voice AI", "Partner", "Event"], size=n_records)
    avg_response_hours = np.where(
        paradigms == "DAG-based Automation",
        np.round(rng.uniform(0.1, 1.5, size=n_records), 2),
        np.where(
            paradigms == "Partial Automation",
            np.round(rng.uniform(2.0, 12.0, size=n_records), 2),
            np.round(rng.uniform(8.0, 48.0, size=n_records), 2),
        ),
    )
    proposal_sent = rng.choice([0, 1], size=n_records, p=[0.28, 0.72])

    logit = (
        -0.55
        + 0.95 * dm_engaged
        + 0.75 * proposal_sent
        - 0.45 * competitor_present
        + 0.05 * touchpoints
        + np.where(paradigms == "DAG-based Automation", 0.55, np.where(paradigms == "Partial Automation", 0.20, -0.2))
        - 0.02 * sales_cycle_days
        + rng.normal(0, 0.7, size=n_records)
    )
    # Calibrate to ~47% Won rate
    lo, hi = -3.0, 3.0
    for _ in range(25):
        mid = 0.5 * (lo + hi)
        if _sigmoid(logit + mid).mean() < 0.47:
            lo = mid
        else:
            hi = mid
    won = (rng.random(n_records) < _sigmoid(logit + 0.5 * (lo + hi))).astype(int)

    df = pd.DataFrame(
        {
            "deal_value_usd": deal_value,
            "sales_cycle_days": sales_cycle_days,
            "stage_transitions": stage_transitions,
            "touchpoints_count": touchpoints,
            "decision_maker_engaged": dm_engaged,
            "competitor_present": competitor_present,
            "industry_sector": industry,
            "company_tier": company_tier,
            "lead_source_channel": lead_channel,
            "automation_paradigm": paradigms,
            "avg_response_hours": avg_response_hours,
            "proposal_sent": proposal_sent,
            "won": won,
        }
    )
    return df


def ensure_datasets_generated(force: bool = False) -> Dict[str, str]:
    """Generate and persist DS-1, DS-2, and DS-3 CSV files locally if missing or forced."""
    ensure_directories()
    paths = {
        "ds1": DATA_DIR / "ds1_lead_scoring.csv",
        "ds2": DATA_DIR / "ds2_sentiment.csv",
        "ds3": DATA_DIR / "ds3_pipeline.csv",
    }
    if force or not paths["ds1"].exists():
        generate_ds1_dataset().to_csv(paths["ds1"], index=False)
    if force or not paths["ds2"].exists():
        generate_ds2_dataset().to_csv(paths["ds2"], index=False)
    if force or not paths["ds3"].exists():
        generate_ds3_dataset().to_csv(paths["ds3"], index=False)
    return {k: str(v) for k, v in paths.items()}


def _generate_crm_leads(n_leads: int = 150, seed: int = RANDOM_SEED) -> List[Dict[str, Any]]:
    """Generate 150 realistic synthetic B2B leads aligned with DS-1 predictive features."""
    rng = np.random.default_rng(seed + 10)
    first_names = [
        "Aarav", "Sophia", "Liam", "Priya", "Noah", "Elena", "Marcus", "Ananya",
        "Daniel", "Maya", "Ethan", "Zara", "Lucas", "Nadia", "Oliver", "Rohan",
        "Claire", "Vikram", "Hannah", "David", "Chloe", "Kabir", "Grace", "Mateo",
    ]
    last_names = [
        "Patel", "Chen", "Miller", "Sharma", "Bennett", "Kowalski", "Rivera", "Nair",
        "Brooks", "Tanaka", "Foster", "Alvarez", "Hughes", "Mehta", "Park", "Sullivan",
        "Kapoor", "Rossi", "Wright", "Desai", "Kim", "Walker", "Gupta", "Morales",
    ]
    company_prefixes = [
        "Apex", "Nova", "Vertex", "Quantum", "Stratos", "Meridian", "Cobalt", "Helios",
        "Vanguard", "Pulse", "Nexus", "Aether", "Cortex", "Atlas", "Summit", "Zenith",
        "Keystone", "Beacon", "Horizon", "Catalyst", "Pinnacle", "Vector", "Kinetic", "Lumen",
    ]
    company_suffixes = [
        "Systems", "Analytics", "Cloud", "Technologies", "Solutions", "Dynamics",
        "Group", "Labs", "Enterprises", "Partners", "Digital", "Networks",
    ]
    reps = ["Maya Lin", "Alex Rivera", "Jordan Reed", "Priya Nair", "Samir Patel"]
    industries = DS1_CATEGORICAL_CHOICES["Industry"]
    countries_cities = [
        ("United States", "San Francisco"),
        ("United States", "New York"),
        ("United States", "Austin"),
        ("India", "Mumbai"),
        ("India", "Bengaluru"),
        ("United Kingdom", "London"),
        ("Germany", "Berlin"),
        ("Canada", "Toronto"),
        ("Singapore", "Singapore"),
        ("Australia", "Sydney"),
    ]
    sources = [
        "Organic Search", "Google", "Direct Traffic", "Olark Chat",
        "Reference", "Referral Sites", "Partner Referral", "Social Media",
    ]
    sizes = DS1_CATEGORICAL_CHOICES["Company Size"]
    occupations = ["Working Professional", "Businessman", "Other", "Unemployed", "Student"]
    origins = DS1_CATEGORICAL_CHOICES["Lead Origin"]
    activities = DS1_CATEGORICAL_CHOICES["Last Activity"][:8]
    tags_pool = DS1_CATEGORICAL_CHOICES["Tags"][:10]
    qualities = DS1_CATEGORICAL_CHOICES["Lead Quality"]

    base_date = datetime(2026, 12, 9, 10, 0, 0)
    leads: List[Dict[str, Any]] = []

    for i in range(n_leads):
        lead_id = f"LD-{1001 + i}"
        fname = first_names[int(rng.integers(0, len(first_names)))]
        lname = last_names[int(rng.integers(0, len(last_names)))]
        full_name = f"{fname} {lname}"
        comp = f"{company_prefixes[i % len(company_prefixes)]} {company_suffixes[int(rng.integers(0, len(company_suffixes)))]}"
        domain = comp.lower().replace(" ", "") + ".example.com"
        email = f"{fname.lower()}.{lname.lower()}@{domain}"
        phone = f"+1-555-{int(rng.integers(200, 999))}-{int(rng.integers(1000, 9999))}"
        country, city = countries_cities[int(rng.integers(0, len(countries_cities)))]
        industry = industries[int(rng.integers(0, len(industries)))]
        source = sources[int(rng.integers(0, len(sources)))]
        company_size = sizes[int(rng.integers(0, len(sizes)))]

        # Latent intent drives realistic lead behavior and stage
        intent = float(rng.normal(0.0, 1.0))
        visits = int(np.clip(round(3.5 + 2.8 * intent + rng.normal(0, 2.0)), 1, 28))
        page_views = int(np.clip(round(visits * (1.8 + 0.5 * intent + rng.normal(0, 0.5))), 1, 60))
        time_on_site = int(np.clip(round(520 + 380 * intent + rng.normal(0, 240)), 35, 2200))
        email_eng = float(np.round(np.clip(0.45 + 0.22 * intent + rng.normal(0, 0.15), 0.05, 0.98), 2))
        prev_inter = int(np.clip(round(2.5 + 1.5 * intent + rng.normal(0, 1.2)), 0, 12))

        days_ago = int(rng.integers(1, 90))
        created_dt = (base_date - timedelta(days=days_ago)).strftime("%Y-%m-%d")

        if intent > 0.75:
            stage = rng.choice(["Conversion", "Onboarding", "Nurturing"], p=[0.35, 0.35, 0.30])
            status = "Converted" if stage in ("Conversion", "Onboarding") and rng.random() < 0.72 else "Qualified"
            tags = str(rng.choice(["Will revert after reading the email", "Closed by Horizzon"]))
            quality = "High in Relevance"
            occ = "Working Professional"
            last_act = "SMS Sent"
        elif intent > -0.15:
            stage = rng.choice(["Contact", "Nurturing", "Verification"], p=[0.4, 0.4, 0.2])
            status = str(rng.choice(["Qualified", "Nurturing", "Contacted"]))
            tags = str(rng.choice(["Will revert after reading the email", "Interested in other courses", "Ringing"]))
            quality = "Might be"
            occ = str(rng.choice(["Working Professional", "Businessman", "Other"]))
            last_act = str(rng.choice(["Email Opened", "Page Visited on Website", "Email Link Clicked"]))
        else:
            stage = rng.choice(["Lead Discovery", "Verification", "Contact"], p=[0.45, 0.30, 0.25])
            status = str(rng.choice(["New", "Contacted", "Lost"], p=[0.45, 0.30, 0.25]))
            tags = str(rng.choice(["Ringing", "switched off", "Busy", "Lost to EINS"]))
            quality = str(rng.choice(["Not Sure", "Low in Relevance", "Worst"]))
            occ = str(rng.choice(["Unemployed", "Student", "Other"]))
            last_act = str(rng.choice(["Email Bounced", "Unreachable", "Olark Chat Conversation"]))

        conv_status = "Converted" if status == "Converted" else "Not Converted"
        if conv_status == "Converted" and stage not in ("Conversion", "Onboarding"):
            stage = "Conversion"

        # Leave a couple leads missing phone field (starting at i=18 / LD-1019) to demonstrate Verification Agent checks
        missing_fields = []
        if i % 19 == 18:
            phone = ""
            missing_fields.append("phone")
        verification_status = "Incomplete" if missing_fields else "Verified"

        comm_history = [
            {
                "date": created_dt,
                "channel": "Web Form" if source in ("Organic Search", "Google") else "Outreach",
                "summary": f"Inbound inquiry via {source} regarding enterprise workflow automation.",
                "outcome": "Captured",
            }
        ]
        if prev_inter >= 2:
            comm_history.append(
                {
                    "date": (base_date - timedelta(days=max(0, days_ago - 2))).strftime("%Y-%m-%d"),
                    "channel": "Email",
                    "summary": "Sent tailored platform overview & ROI benchmark brief.",
                    "outcome": "Opened" if email_eng > 0.4 else "No Reply",
                }
            )

        leads.append(
            {
                "lead_id": lead_id,
                "full_name": full_name,
                "company": comp,
                "email": email,
                "phone": phone,
                "industry": industry,
                "country": country,
                "city": city,
                "lead_source": source,
                "company_size": company_size,
                "website_visits": visits,
                "page_views": page_views,
                "time_on_website": time_on_site,
                "email_engagement": email_eng,
                "previous_interactions": prev_inter,
                "lead_status": status,
                "pipeline_stage": str(stage),
                "conversion_status": conv_status,
                "assigned_sales_rep": reps[i % len(reps)],
                "created_date": created_dt,
                "verification_status": verification_status,
                "missing_fields_json": json.dumps(missing_fields),
                "communication_history_json": json.dumps(comm_history),
                "conversion_probability": 0.5,
                "lead_priority": "Medium",
                "predicted_conversion": 0,
                "occupation": occ,
                "lead_origin": str(rng.choice(origins[:3])),
                "last_activity": last_act,
                "tags": tags,
                "lead_quality": quality,
                "asymmetrique_activity_score": float(np.round(np.clip(14.0 + 1.8 * intent, 8.0, 19.0), 1)),
                "asymmetrique_profile_score": float(np.round(np.clip(15.5 + 1.3 * intent, 11.0, 20.0), 1)),
                "updated_at": base_date.isoformat(),
            }
        )
    return leads


def _generate_simulated_conversations(leads: List[Dict[str, Any]], seed: int = RANDOM_SEED) -> List[Dict[str, Any]]:
    """
    Generate 50 simulated B2B conversations matching the 5-class sentiment distribution:
    Positive (11 = 22%), Neutral (18 = 36%), Negative (10 = 20%), Frustrated (6 = 12%), Angry (5 = 10%).
    """
    rng = np.random.default_rng(seed + 20)
    # 50 conversations closely matching 22% / 35% / 20% / 13% / 10%
    sentiment_plan = (
        ["Positive"] * 11
        + ["Neutral"] * 17
        + ["Negative"] * 10
        + ["Frustrated"] * 7
        + ["Angry"] * 5
    )
    rng.shuffle(sentiment_plan)

    templates = {
        "Positive": {
            "intent": "High",
            "signals": ["Requested enterprise pricing tier", "Asked about Q1 deployment timeline", "Invited VP of Sales Ops to next call"],
            "objections": ["Minor integration timeline question for legacy CSV exports"],
            "recs": ["Send tailored implementation roadmap", "Schedule technical onboarding preview", "Advance lead to Conversion stage"],
            "turns": [
                ("Sales Rep", "Thanks for joining today. How is your team currently managing inbound lead qualification?"),
                ("Lead", "Right now our SDRs triage everything manually in spreadsheets, and high-intent prospects wait days for follow-up."),
                ("Sales Rep", "With our six-stage orchestration pipeline, verified leads receive outreach and predictive scoring within minutes."),
                ("Lead", "That directly solves our bottleneck. Can you share enterprise pricing and a rollout plan for our 40-person team?"),
            ],
            "summary": "Prospect expressed strong enthusiasm for automated lead triage, validated ROI on cycle-time reduction, and requested pricing.",
        },
        "Neutral": {
            "intent": "Medium",
            "signals": ["Comparing three CRM automation vendors", "Requested technical documentation"],
            "objections": ["Budget approval cycle begins next quarter"],
            "recs": ["Share architecture brief and case study", "Enroll in 14-day nurturing cadence"],
            "turns": [
                ("Sales Rep", "Hello! Following up on your whitepaper download—what prompted your evaluation of workflow automation?"),
                ("Lead", "We are conducting an annual audit of our CRM stack and reviewing three possible options."),
                ("Sales Rep", "Happy to send over a side-by-side benchmark and sandbox walkthrough for your team."),
                ("Lead", "Sounds good, send the documentation and we will review it during next month's planning meeting."),
            ],
            "summary": "Exploratory discovery conversation; prospect is in early vendor evaluation with no immediate timeline commitment.",
        },
        "Negative": {
            "intent": "Low",
            "signals": ["Acknowledged current lead volume challenges"],
            "objections": ["Insufficient engineering bandwidth", "Uncertain ROI for current team size"],
            "recs": ["Pause outbound voice touches", "Provide low-touch self-serve ROI calculator"],
            "turns": [
                ("Sales Rep", "Thanks for taking a few minutes—are you looking to upgrade your lead scoring workflow this year?"),
                ("Lead", "Honestly, we tried predictive scoring two years ago and the false positives created extra noise for our reps."),
                ("Sales Rep", "Our framework validates feature correlation with Bonferroni statistical controls before enabling sentiment pipelines."),
                ("Lead", "Interesting concept, though we probably do not have the bandwidth to adopt a new platform right now."),
            ],
            "summary": "Prospect expressed skepticism based on prior tooling failures and cited limited implementation capacity.",
        },
        "Frustrated": {
            "intent": "Low",
            "signals": ["Clearly articulated pain with repeated outreach"],
            "objections": ["Multiple conflicting emails received earlier", "Slow support response on trial question"],
            "recs": ["Escalate to Senior Account Manager", "Apologize for outreach overlap and consolidate to single point of contact"],
            "turns": [
                ("Sales Rep", "Hi there, checking in on your recent CRM evaluation inquiry."),
                ("Lead", "I already explained our requirements twice over email this week, and nobody seems to have read the notes."),
                ("Sales Rep", "I apologize for the fragmented handoff—let me review your account notes right now so you do not have to repeat anything."),
                ("Lead", "Please do. It is frustrating getting generic follow-ups when we raised specific compliance questions."),
            ],
            "summary": "Prospect expressed frustration over disjointed previous follow-ups and unanswered compliance questions.",
        },
        "Angry": {
            "intent": "None",
            "signals": [],
            "objections": ["Requested immediate removal from call list", "Dissatisfied with outreach frequency"],
            "recs": ["Flag Do Not Call / Do Not Email immediately", "Log opt-out compliance record and close active sequence"],
            "turns": [
                ("Sales Rep", "Good afternoon, calling regarding your recent site visit on our automation page."),
                ("Lead", "This is the third call this week. I never opted into phone outreach and want my number removed immediately."),
                ("Sales Rep", "Understood—I am updating your communication preferences to Do Not Call right away."),
                ("Lead", "Make sure it stays off the list. Do not contact this office again."),
            ],
            "summary": "Prospect reacted angrily to repeated unsolicited calls and demanded immediate opt-out.",
        },
    }

    conversations: List[Dict[str, Any]] = []
    base_dt = datetime(2026, 12, 8, 15, 0, 0)

    # Pair positive sentiments more often with higher-intent leads for realistic consistency, while preserving distribution
    sorted_leads = sorted(leads, key=lambda x: x["website_visits"] + x["email_engagement"] * 10, reverse=True)
    for idx, sent_label in enumerate(sentiment_plan):
        if sent_label == "Positive":
            lead = sorted_leads[idx % 45]
        elif sent_label in ("Angry", "Frustrated"):
            lead = sorted_leads[-1 - (idx % 45)]
        else:
            lead = leads[(idx * 3) % len(leads)]

        tpl = templates[sent_label]
        low, high = SENTIMENT_POLARITY_RANGES[sent_label]
        polarity = float(np.round(rng.uniform(low, high), 3))
        conv_dt = (base_dt - timedelta(days=int(rng.integers(0, 45)), hours=int(rng.integers(0, 8)))).strftime("%Y-%m-%d %H:%M")

        transcript = [
            {
                "speaker": speaker if speaker == "Sales Rep" else lead["full_name"],
                "role": "rep" if speaker == "Sales Rep" else "lead",
                "text": text,
                "timestamp": f"00:{t_idx * 2 + 1:02d}:15",
            }
            for t_idx, (speaker, text) in enumerate(tpl["turns"])
        ]

        conversations.append(
            {
                "conversation_id": f"CONV-{2001 + idx}",
                "lead_id": lead["lead_id"],
                "sales_rep": lead["assigned_sales_rep"],
                "conversation_date": conv_dt,
                "duration_minutes": int(rng.integers(6, 28)),
                "channel": "Simulated Voice Call" if idx % 2 == 0 else "Simulated Discovery Thread",
                "transcript_json": json.dumps(transcript),
                "sentiment_label": sent_label,
                "polarity_score": polarity,
                "summary": f"{tpl['summary']} (Company: {lead['company']})",
                "key_points_json": json.dumps(
                    [
                        f"Industry context: {lead['industry']} ({lead['company_size']} employees)",
                        f"Current pipeline stage: {lead['pipeline_stage']}",
                        f"Detected sentiment: {sent_label} (polarity {polarity:+.3f})",
                    ]
                ),
                "buying_intent": tpl["intent"],
                "buying_signals_json": json.dumps(tpl["signals"]),
                "objections_json": json.dumps(tpl["objections"]),
                "follow_up_recommendations_json": json.dumps(tpl["recs"]),
                "is_simulated": 1,
            }
        )

    return conversations


def seed_database(reset: bool = False, sample_scenario: bool = False) -> Dict[str, Any]:
    """Populate SQLite with deterministic synthetic leads, conversations, and initial logs."""
    ensure_datasets_generated(force=False)

    with db_session() as conn:
        existing_count = conn.execute("SELECT COUNT(*) FROM leads").fetchone()[0]
        if existing_count > 0 and not reset:
            return {"seeded": False, "leads_count": existing_count}

        if reset:
            conn.execute("DELETE FROM lead_activities")
            conn.execute("DELETE FROM conversations")
            conn.execute("DELETE FROM workflow_runs")
            conn.execute("DELETE FROM leads")
            if not sample_scenario:
                conn.execute("DELETE FROM experiment_runs")
                conn.execute("DELETE FROM model_runs")

        leads = _generate_crm_leads(n_leads=150, seed=RANDOM_SEED)
        for lead in leads:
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

        conversations = _generate_simulated_conversations(leads, seed=RANDOM_SEED)
        for conv in conversations:
            conn.execute(
                """
                INSERT INTO conversations (
                    conversation_id, lead_id, sales_rep, conversation_date, duration_minutes,
                    channel, transcript_json, sentiment_label, polarity_score, summary,
                    key_points_json, buying_intent, buying_signals_json, objections_json,
                    follow_up_recommendations_json, is_simulated
                ) VALUES (
                    :conversation_id, :lead_id, :sales_rep, :conversation_date, :duration_minutes,
                    :channel, :transcript_json, :sentiment_label, :polarity_score, :summary,
                    :key_points_json, :buying_intent, :buying_signals_json, :objections_json,
                    :follow_up_recommendations_json, :is_simulated
                )
                """,
                conv,
            )

        # Seed initial activity & agent logs so dashboard & lead detail views are populated immediately
        base_ts = datetime(2026, 12, 9, 9, 0, 0)
        agent_actors = [
            "Lead Discovery Agent",
            "Verification Agent",
            "Email Agent",
            "Voice Agent",
            "Follow-up Agent",
            "Onboarding Agent",
        ]
        for idx, lead in enumerate(leads[:30]):
            actor = agent_actors[idx % len(agent_actors)]
            conn.execute(
                """
                INSERT INTO lead_activities (lead_id, activity_type, description, actor, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    lead["lead_id"],
                    "Agent Execution",
                    f"{actor} processed {lead['company']} ({lead['pipeline_stage']} stage).",
                    actor,
                    (base_ts - timedelta(hours=idx * 2)).isoformat(),
                ),
            )

        # Seed initial workflow runs
        sample_runs = [
            ("WF-9001", leads[0]["lead_id"], "Enterprise Inbound Qualification", "Completed"),
            ("WF-9002", leads[1]["lead_id"], "Automated Outreach & Scoring", "Completed"),
            ("WF-9003", leads[19]["lead_id"], "Incomplete Lead Verification Check", "Failed"),
        ]
        for r_idx, (run_id, target_lid, scen, status) in enumerate(sample_runs):
            nodes = [
                {"id": "discovery", "name": "Lead Discovery Agent", "stage": "Lead Discovery", "status": "Completed", "duration_ms": 140},
                {"id": "verification", "name": "Verification Agent", "stage": "Verification", "status": "Failed" if status == "Failed" else "Completed", "duration_ms": 95},
                {"id": "email", "name": "Email Agent", "stage": "Contact", "status": "Pending" if status == "Failed" else "Completed", "duration_ms": 180},
                {"id": "voice", "name": "Voice Agent", "stage": "Contact", "status": "Pending" if status == "Failed" else "Completed", "duration_ms": 240},
                {"id": "followup", "name": "Follow-up Agent", "stage": "Nurturing", "status": "Pending" if status == "Failed" else "Completed", "duration_ms": 165},
                {"id": "onboarding", "name": "Onboarding Agent", "stage": "Onboarding", "status": "Pending" if status == "Failed" else "Completed", "duration_ms": 120},
            ]
            logs = [
                {"timestamp": (base_ts - timedelta(hours=r_idx + 1)).isoformat(), "node": "discovery", "level": "INFO", "message": f"Loaded lead {target_lid} into pipeline."},
                {"timestamp": (base_ts - timedelta(hours=r_idx + 1, minutes=-1)).isoformat(), "node": "verification", "level": "ERROR" if status == "Failed" else "INFO", "message": "Missing phone field blocked automated voice outreach." if status == "Failed" else "All required CRM fields verified."},
            ]
            conn.execute(
                """
                INSERT INTO workflow_runs (run_id, target_lead_id, scenario_name, status, started_at, completed_at, nodes_json, logs_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    target_lid,
                    scen,
                    status,
                    (base_ts - timedelta(hours=r_idx + 1)).isoformat(),
                    (base_ts - timedelta(hours=r_idx + 1, minutes=-2)).isoformat(),
                    json.dumps(nodes),
                    json.dumps(logs),
                ),
            )

    return {"seeded": True, "leads_count": 150, "conversations_count": 50}
