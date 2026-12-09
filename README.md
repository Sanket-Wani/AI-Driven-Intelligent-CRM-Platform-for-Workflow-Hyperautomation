# AI-Driven Intelligent CRM Platform for Workflow Hyperautomation

An academic and research demonstration software platform implementing the methodology, machine learning pipeline, controlled correlation sensitivity framework, and six-stage multi-agent workflow orchestration described in **"An AI-Driven Intelligent CRM Platform for Workflow Hyperautomation."**

> **Demonstration & Data Notice:** This application operates 100% locally using synthetic datasets, simulated conversations, local ML execution, simulated AI agents, and local SQLite/CSV persistence. It requires **zero external APIs, paid services, or production credentials**.

---

## Core Research Methodology Implemented

1. **Controlled Correlation Sensitivity Framework**
   - Tests how predictive lead conversion performance changes when a controlled conversational sentiment variable is introduced at Pearson correlation strengths:
     `r ∈ {0.00, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50}`.
   - **H1 (Null Hypothesis):** At `r = 0.00`, sentiment provides no meaningful predictive improvement.
   - **H2 (Correlation Threshold Hypothesis):** Evaluates the break-even threshold (`r = 0.05`) using **Stratified 5-Fold Cross-Validation**, a **Paired t-test**, and **Bonferroni correction** (`α' = 0.05 / 7 = 0.0071`; significance requires `p < 0.0071`).
2. **Negative Control (`R ~ N(0, 1)`)**: Confirms an independent Gaussian random feature yields no statistically significant AUC-ROC gain.
3. **Build-versus-Skip Decision Framework**: Computes automated `BUILD SENTIMENT PIPELINE` or `SKIP SENTIMENT PIPELINE` recommendations directly from live CV metrics and statistical significance tests.
4. **Feature Group Ablation Study**: Evaluates `Full Feature System`, `Without Sentiment`, `Without Behavioral Features`, `Without Communication Features`, and `Firmographic Features Only`.
5. **Paper Reference Results**: Clearly separated section presenting published paper benchmarks alongside live computed demo metrics.

---

## Synthetic Datasets Generated Locally (`data/`)

- **DS-1 (`ds1_lead_scoring.csv`)**: 9,240 records, 37 original features, 166 encoded features, binary `Converted` target (~38.5% positive rate). Clearly labeled as a deterministic synthetic approximation of the X-Education B2B structure.
- **DS-2 (`ds2_sentiment.csv`)**: 2,000 records, 4 sentiment fields across 5 classes (`Positive 22%`, `Neutral 35%`, `Negative 20%`, `Frustrated 13%`, `Angry 10%`) with polarity scores in `[-1, 1]`.
- **DS-3 (`ds3_pipeline.csv`)**: 8,800 records, 12 features, synthetic B2B pipeline data (~47% `Won` target) used for appendix deployment simulation projections (`Manual: 26.1d`, `Partial: 12.0d`, `DAG-based: 3.3d`; `2x/4x/8x/16x` scenarios).

---

## Tech Stack & Dependencies

### Backend (`backend/requirements.txt`)
- Python 3.9+
- `fastapi`, `uvicorn[standard]`, `pydantic`
- `xgboost`, `scikit-learn`, `numpy`, `pandas`, `scipy`
- `reportlab` (PDF report export)
- `pytest`, `httpx` (automated test suite)
- SQLite (`backend/crm_demo.db`) for local CRM & experiment persistence

### Frontend (`frontend/package.json`)
- Next.js 14 (App Router), React 18, TypeScript
- Tailwind CSS
- Recharts (interactive charts)
- Lucide React (icons)

---

## Application Modules

1. **Overview Dashboard (`/`)**: 8 live KPI cards, 6-stage Pipeline Funnel, Conversion Trends, Lead Distributions, and AI Agent Activity feed.
2. **Leads (`/leads` & `/leads/[id]`)**: 150 deterministic B2B leads with search, multi-facet filtering, sorting, pagination, CRUD modals, manual stage switching, XGBoost conversion probability, simulated AI recommendations, sentiment history, and activity timeline.
3. **Conversations (`/conversations` & `/conversations/[id]`)**: 50 simulated multi-turn conversations matching the 5-class sentiment distribution, polarity gauge, buying signals, objections, and distribution chart.
4. **AI Agents (`/agents`)**: Interactive 6-stage DAG workflow (`Lead Discovery → Verification → Email & Voice → Follow-up → Onboarding`) with real-time state progression (`Pending`, `Running`, `Completed`, `Failed`), clickable node inspector, and execution logs.
5. **Predictive Lead Scoring (`/scoring`)**: Stratified 5-Fold CV training & comparison (`XGBoost` with `n_estimators=200, max_depth=6, learning_rate=0.1`, `Random Forest`, `Logistic Regression`), feature importances, What-If simulator, and live scored CRM queue.
6. **Research & Experiments (`/research`)**: Interactive Dataset Explorer + CSV downloads, Controlled Correlation Sensitivity (`r = 0.00..0.50`), Random Feature Control, Build-vs-Skip Decision Framework, Feature Ablation Study, and Paper Reference Results.
7. **Analytics & Reports (`/analytics`)**: Appendix Sales Pipeline Simulation charts + 7 downloadable reports (`CSV`, `JSON`, `PDF`).
8. **Settings (`/settings`)**: Seed 42 demo status, local integration verification, `Reset Demo Data`, and `Load Sample Scenario`.

---

## Setup & Run Instructions

### 1. Backend Setup

```bash
python3 -m venv backend/.venv
backend/.venv/bin/pip install -r backend/requirements.txt
```

*(macOS without Homebrew `libomp`)*: If `import xgboost` cannot locate `/opt/homebrew/opt/libomp/lib/libomp.dylib`, link `libxgboost.dylib` inside the virtual environment to `scikit-learn`'s bundled `libomp.dylib`:

```bash
install_name_tool -change "@rpath/libomp.dylib" "@loader_path/../../sklearn/.dylibs/libomp.dylib" backend/.venv/lib/python3.9/site-packages/xgboost/lib/libxgboost.dylib
codesign -f -s - backend/.venv/lib/python3.9/site-packages/xgboost/lib/libxgboost.dylib
```

Start the FastAPI backend on port `8000`:

```bash
PYTHONPATH=backend backend/.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000
```

### 2. Frontend Setup

```bash
cd frontend
npm install
npm run dev
```

Open **http://localhost:3000** in your browser. Next.js automatically proxies `/api/*` requests to `http://127.0.0.1:8000/api/*`.

### 3. Run Automated Tests

```bash
PYTHONPATH=backend backend/.venv/bin/pytest backend/tests/test_platform.py -v
```
