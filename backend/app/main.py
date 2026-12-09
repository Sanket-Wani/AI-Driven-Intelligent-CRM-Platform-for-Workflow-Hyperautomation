"""Main FastAPI application entry point."""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.data_generator import seed_database
from app.database import init_db
from app.ml_engine import rescore_all_leads_in_db
from app.routers import agents, conversations, dashboard, demo, leads, reports, research, scoring


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize SQLite schema, generate datasets, seed deterministic demo records, and score leads."""
    init_db()
    seed_res = seed_database(reset=False)
    if seed_res.get("seeded"):
        rescore_all_leads_in_db()
    yield


app = FastAPI(
    title="AI-Driven Intelligent CRM Platform for Workflow Hyperautomation",
    description="Academic & research demonstration platform implementing Controlled Correlation Sensitivity & 6-stage Agent DAG orchestration.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(dashboard.router)
app.include_router(leads.router)
app.include_router(conversations.router)
app.include_router(agents.router)
app.include_router(scoring.router)
app.include_router(research.router)
app.include_router(reports.router)
app.include_router(demo.router)


@app.get("/api/health")
def health_check():
    return {"status": "ok", "demo_mode": True}
