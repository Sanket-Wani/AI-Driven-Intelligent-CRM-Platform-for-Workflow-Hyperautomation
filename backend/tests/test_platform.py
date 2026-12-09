"""Comprehensive tests for datasets, ML pipeline, statistics, agent workflows, and FastAPI endpoints."""

import json
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from app.config import BONFERRONI_ALPHA, XGBOOST_PARAMS
from app.data_generator import (
    DS1_FEATURE_COLUMNS,
    generate_ds1_dataset,
    generate_ds2_dataset,
    generate_ds3_dataset,
)
from app.main import app
from app.ml_engine import load_ds1_encoded, predict_lead_score, train_and_evaluate_all_models
from app.research_engine import (
    evaluate_build_vs_skip_decision,
    generate_controlled_sentiment_feature,
    run_feature_ablation_study,
    run_random_feature_control,
    run_single_correlation_experiment,
)


def test_dataset_generation_shapes_and_distributions():
    ds1 = generate_ds1_dataset()
    assert len(ds1) == 9240
    assert len(DS1_FEATURE_COLUMNS) == 37
    assert list(ds1.columns) == DS1_FEATURE_COLUMNS + ["Converted"]
    encoded = pd.get_dummies(ds1[DS1_FEATURE_COLUMNS], drop_first=False)
    assert encoded.shape == (9240, 166)
    pos_rate = ds1["Converted"].mean()
    assert 0.36 <= pos_rate <= 0.41

    ds2 = generate_ds2_dataset()
    assert ds2.shape == (2000, 4)
    dist = ds2["sentiment_class"].value_counts(normalize=True).to_dict()
    assert abs(dist["Positive"] - 0.22) < 1e-6
    assert abs(dist["Neutral"] - 0.35) < 1e-6
    assert abs(dist["Negative"] - 0.20) < 1e-6
    assert abs(dist["Frustrated"] - 0.13) < 1e-6
    assert abs(dist["Angry"] - 0.10) < 1e-6
    assert ds2["polarity_score"].between(-1.0, 1.0).all()

    ds3 = generate_ds3_dataset()
    assert ds3.shape == (8800, 13)
    won_rate = ds3["won"].mean()
    assert 0.45 <= won_rate <= 0.49


def test_controlled_sentiment_correlation_generation():
    _, y = load_ds1_encoded()
    s0 = generate_controlled_sentiment_feature(y, target_r=0.00)
    r0 = np.corrcoef(s0, y)[0, 1]
    assert abs(r0) < 0.03

    for target_r in [0.05, 0.15, 0.30, 0.50]:
        s = generate_controlled_sentiment_feature(y, target_r=target_r)
        measured_r = np.corrcoef(s, y)[0, 1]
        assert abs(measured_r - target_r) < 0.025


def test_model_training_stratified_5fold_and_scoring():
    res = train_and_evaluate_all_models(persist=False)
    assert res["cv_folds"] == 5
    assert res["encoded_features"] == 166
    assert res["xgboost_config"] == {
        "n_estimators": XGBOOST_PARAMS["n_estimators"],
        "max_depth": XGBOOST_PARAMS["max_depth"],
        "learning_rate": XGBOOST_PARAMS["learning_rate"],
    }
    models = {m["model"]: m for m in res["models"]}
    assert set(models.keys()) == {"XGBoost", "Random Forest", "Logistic Regression"}
    for m in models.values():
        assert len(m["fold_aucs"]) == 5
        assert 0.85 <= m["auc_roc_mean"] <= 0.999
        assert 0.0 <= m["precision_mean"] <= 1.0
        assert 0.0 <= m["recall_mean"] <= 1.0
        assert 0.0 <= m["f1_mean"] <= 1.0

    # Verify prediction comes from trained model and responds cleanly to high vs low engagement
    high_lead = {
        "website_visits": 12,
        "page_views": 30,
        "time_on_website": 1500,
        "email_engagement": 0.9,
        "previous_interactions": 5,
        "occupation": "Working Professional",
        "tags": "Will revert after reading the email",
        "lead_quality": "High in Relevance",
    }
    low_lead = {
        "website_visits": 1,
        "page_views": 1,
        "time_on_website": 60,
        "email_engagement": 0.1,
        "previous_interactions": 0,
        "occupation": "Unemployed",
        "tags": "Ringing",
        "lead_quality": "Worst",
    }
    p_high = predict_lead_score(high_lead)
    p_low = predict_lead_score(low_lead)
    assert p_high["conversion_probability"] > p_low["conversion_probability"]


def test_statistical_significance_and_random_control():
    # Null correlation r=0.00 must not produce a significant improvement
    res0 = run_single_correlation_experiment(target_r=0.00, persist=False)
    assert res0["is_significant"] is False
    assert res0["decision_framework"]["decision"] == "SKIP SENTIMENT PIPELINE"

    # Strong correlation r=0.50 must produce statistically significant AUC gain
    res50 = run_single_correlation_experiment(target_r=0.50, persist=False)
    assert res50["delta_auc"] > 0.0
    assert res50["p_value"] < BONFERRONI_ALPHA
    assert res50["is_significant"] is True
    assert res50["decision_framework"]["decision"] == "BUILD SENTIMENT PIPELINE"

    # Random control R ~ N(0,1) must not yield significant gain
    rc = run_random_feature_control(persist=False)
    assert rc["control_passed"] is True
    assert rc["is_significant"] is False


def test_build_vs_skip_decision_rules():
    # Rule 1: Sentiment unavailable -> SKIP
    d1 = evaluate_build_vs_skip_decision(False, 0.25, 0.95, 0.97, 0.0001)
    assert d1["decision"] == "SKIP SENTIMENT PIPELINE"

    # Rule 3: r < 0.05 -> SKIP even if p looks low
    d2 = evaluate_build_vs_skip_decision(True, 0.04, 0.95, 0.952, 0.001)
    assert d2["decision"] == "SKIP SENTIMENT PIPELINE"

    # Rule 6: p >= 0.0071 (e.g. 0.0072) must NOT be treated as significant
    d3 = evaluate_build_vs_skip_decision(True, 0.12, 0.95, 0.955, 0.0072)
    assert d3["is_statistically_significant"] is False
    assert d3["decision"] == "SKIP SENTIMENT PIPELINE"

    # Rule 5: r >= 0.05 and p < 0.0071 and delta > 0 -> BUILD
    d4 = evaluate_build_vs_skip_decision(True, 0.15, 0.95, 0.96, 0.002)
    assert d4["is_statistically_significant"] is True
    assert d4["decision"] == "BUILD SENTIMENT PIPELINE"


def test_ablation_study():
    ab = run_feature_ablation_study(sentiment_r=0.20, persist=False)
    configs = [r["configuration"] for r in ab["results"]]
    assert configs == [
        "Full Feature System",
        "Without Sentiment",
        "Without Behavioral Features",
        "Without Communication Features",
        "Firmographic Features Only",
    ]
    assert ab["results"][0]["auc_roc_mean"] > ab["results"][-1]["auc_roc_mean"]


def test_api_endpoints_and_workflow():
    with TestClient(app) as client:
        # Health & Dashboard
        assert client.get("/api/health").status_code == 200
        dash = client.get("/api/dashboard/overview")
        assert dash.status_code == 200
        dash_data = dash.json()
        assert dash_data["kpis"]["total_leads"] >= 150
        assert len(dash_data["funnel"]) == 6

        # Leads CRUD + stage transition
        create_resp = client.post(
            "/api/leads",
            json={
                "full_name": "Test Buyer",
                "company": "TestCorp AI",
                "email": "buyer@testcorp.example.com",
                "phone": "+1-555-333-4444",
                "industry": "Technology",
                "website_visits": 8,
                "page_views": 18,
                "time_on_website": 1100,
                "email_engagement": 0.8,
            },
        )
        assert create_resp.status_code == 201
        created = create_resp.json()
        lid = created["lead_id"]
        assert 0.0 <= created["conversion_probability"] <= 1.0

        stage_resp = client.patch(f"/api/leads/{lid}/stage", json={"pipeline_stage": "Nurturing"})
        assert stage_resp.status_code == 200
        assert stage_resp.json()["pipeline_stage"] == "Nurturing"

        detail_resp = client.get(f"/api/leads/{lid}")
        assert detail_resp.status_code == 200
        assert len(detail_resp.json()["ai_recommendations"]) >= 1

        # Agent workflow transitions: success and simulated failure
        wf_ok = client.post("/api/agents/run", json={"lead_id": lid, "simulate_failure": False})
        assert wf_ok.status_code == 200
        assert wf_ok.json()["status"] == "Completed"
        assert all(n["status"] == "Completed" for n in wf_ok.json()["nodes"])

        wf_fail = client.post("/api/agents/run", json={"lead_id": lid, "simulate_failure": True})
        assert wf_fail.status_code == 200
        assert wf_fail.json()["status"] == "Failed"
        nodes_fail = {n["id"]: n["status"] for n in wf_fail.json()["nodes"]}
        assert nodes_fail["verification"] == "Failed"
        assert nodes_fail["email"] == "Pending"

        # Cleanup test lead
        assert client.delete(f"/api/leads/{lid}").status_code == 200

        # Conversations
        conv_resp = client.get("/api/conversations")
        assert conv_resp.status_code == 200
        assert conv_resp.json()["overall_total"] >= 50

        # Research endpoints & dataset download
        ds_resp = client.get("/api/research/datasets")
        assert ds_resp.status_code == 200
        assert len(ds_resp.json()["datasets"]) == 3

        csv_dl = client.get("/api/research/datasets/ds2/download")
        assert csv_dl.status_code == 200
        assert "sentiment_class" in csv_dl.text

        # Reports & PDF/CSV/JSON export
        rep_sim = client.get("/api/reports/simulation")
        assert rep_sim.status_code == 200
        assert len(rep_sim.json()["paradigms"]) == 3

        exp_csv = client.get("/api/reports/lead_conversion/export?format=csv")
        assert exp_csv.status_code == 200
        assert "Lead Conversion Report" in exp_csv.text

        exp_json = client.get("/api/reports/sales_pipeline_simulation/export?format=json")
        assert exp_json.status_code == 200
        assert json.loads(exp_json.text)["report_type"] == "sales_pipeline_simulation"

        exp_pdf = client.get("/api/reports/lead_conversion/export?format=pdf")
        assert exp_pdf.status_code == 200
        assert exp_pdf.content.startswith(b"%PDF")
