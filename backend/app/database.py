"""SQLite database initialization and helper utilities."""

import sqlite3
from contextlib import contextmanager
from typing import Iterator

from app.config import DATA_DIR, DB_PATH, EXPORTS_DIR


def ensure_directories() -> None:
    """Create local data and export directories if they do not exist."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    EXPORTS_DIR.mkdir(parents=True, exist_ok=True)


def get_connection(db_path=DB_PATH) -> sqlite3.Connection:
    """Return a SQLite connection configured with row factory and foreign keys."""
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


@contextmanager
def db_session(db_path=DB_PATH) -> Iterator[sqlite3.Connection]:
    """Context manager yielding a SQLite connection with commit/rollback handling."""
    conn = get_connection(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path=DB_PATH) -> None:
    """Initialize SQLite tables for the CRM demonstration platform."""
    ensure_directories()
    with db_session(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS leads (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                lead_id TEXT UNIQUE NOT NULL,
                full_name TEXT NOT NULL,
                company TEXT NOT NULL,
                email TEXT NOT NULL,
                phone TEXT NOT NULL,
                industry TEXT NOT NULL,
                country TEXT NOT NULL,
                city TEXT NOT NULL,
                lead_source TEXT NOT NULL,
                company_size TEXT NOT NULL,
                website_visits INTEGER NOT NULL DEFAULT 0,
                page_views INTEGER NOT NULL DEFAULT 0,
                time_on_website INTEGER NOT NULL DEFAULT 0,
                email_engagement REAL NOT NULL DEFAULT 0.0,
                previous_interactions INTEGER NOT NULL DEFAULT 0,
                lead_status TEXT NOT NULL,
                pipeline_stage TEXT NOT NULL,
                conversion_status TEXT NOT NULL,
                assigned_sales_rep TEXT NOT NULL,
                created_date TEXT NOT NULL,
                verification_status TEXT NOT NULL DEFAULT 'Verified',
                missing_fields_json TEXT NOT NULL DEFAULT '[]',
                communication_history_json TEXT NOT NULL DEFAULT '[]',
                conversion_probability REAL NOT NULL DEFAULT 0.5,
                lead_priority TEXT NOT NULL DEFAULT 'Medium',
                predicted_conversion INTEGER NOT NULL DEFAULT 0,
                occupation TEXT NOT NULL DEFAULT 'Executive',
                lead_origin TEXT NOT NULL DEFAULT 'Landing Page Submission',
                last_activity TEXT NOT NULL DEFAULT 'Email Opened',
                tags TEXT NOT NULL DEFAULT 'Interested in other courses',
                lead_quality TEXT NOT NULL DEFAULT 'Might be',
                asymmetrique_activity_score REAL NOT NULL DEFAULT 14.0,
                asymmetrique_profile_score REAL NOT NULL DEFAULT 16.0,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS conversations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id TEXT UNIQUE NOT NULL,
                lead_id TEXT NOT NULL,
                sales_rep TEXT NOT NULL,
                conversation_date TEXT NOT NULL,
                duration_minutes INTEGER NOT NULL,
                channel TEXT NOT NULL,
                transcript_json TEXT NOT NULL,
                sentiment_label TEXT NOT NULL,
                polarity_score REAL NOT NULL,
                summary TEXT NOT NULL,
                key_points_json TEXT NOT NULL,
                buying_intent TEXT NOT NULL,
                buying_signals_json TEXT NOT NULL,
                objections_json TEXT NOT NULL,
                follow_up_recommendations_json TEXT NOT NULL,
                is_simulated INTEGER NOT NULL DEFAULT 1,
                FOREIGN KEY (lead_id) REFERENCES leads (lead_id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS lead_activities (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                lead_id TEXT NOT NULL,
                activity_type TEXT NOT NULL,
                description TEXT NOT NULL,
                actor TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (lead_id) REFERENCES leads (lead_id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS workflow_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT UNIQUE NOT NULL,
                target_lead_id TEXT,
                scenario_name TEXT NOT NULL,
                status TEXT NOT NULL,
                started_at TEXT NOT NULL,
                completed_at TEXT,
                nodes_json TEXT NOT NULL,
                logs_json TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS experiment_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                experiment_type TEXT NOT NULL,
                params_json TEXT NOT NULL,
                results_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS model_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                dataset_name TEXT NOT NULL,
                results_json TEXT NOT NULL,
                feature_importances_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            """
        )
