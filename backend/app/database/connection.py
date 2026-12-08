"""SQLite database initialization, safe migrations, and connection management."""

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS reference_projects (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id TEXT NOT NULL UNIQUE,
    project_title TEXT NOT NULL,
    project_abstract TEXT NOT NULL,
    overlap_label TEXT NULL,
    normalized_title TEXT NOT NULL,
    normalized_abstract TEXT NOT NULL,
    source TEXT NOT NULL DEFAULT 'upload',
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_reference_project_id ON reference_projects(project_id);
CREATE INDEX IF NOT EXISTS idx_reference_overlap_label ON reference_projects(overlap_label);

CREATE TABLE IF NOT EXISTS analysis_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    analysis_id TEXT NOT NULL UNIQUE,
    project_title TEXT NOT NULL,
    project_abstract TEXT NOT NULL,
    uniqueness_indicator REAL NOT NULL,
    highest_similarity REAL NOT NULL,
    reference_count INTEGER NOT NULL,
    related_count INTEGER NOT NULL,
    processing_time_ms REAL NOT NULL,
    classifier_status TEXT NOT NULL,
    predicted_label TEXT NULL,
    predicted_confidence REAL NULL,
    analysis_mode TEXT NOT NULL DEFAULT 'hybrid',
    report_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_history_analysis_id ON analysis_history(analysis_id);
CREATE INDEX IF NOT EXISTS idx_history_created_at ON analysis_history(created_at DESC);

CREATE TABLE IF NOT EXISTS project_embeddings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id TEXT NOT NULL,
    model_name TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    embedding_dim INTEGER NOT NULL,
    embedding_blob BLOB NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE(project_id, model_name)
);

CREATE INDEX IF NOT EXISTS idx_embeddings_project_model ON project_embeddings(project_id, model_name);

CREATE TABLE IF NOT EXISTS external_publications (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    canonical_key TEXT NOT NULL UNIQUE,
    doi TEXT NULL,
    provider_id TEXT NOT NULL,
    source_provider TEXT NOT NULL,
    source_type TEXT NOT NULL DEFAULT 'publication',
    title TEXT NOT NULL,
    normalized_title TEXT NOT NULL,
    abstract TEXT NULL,
    authors_json TEXT NOT NULL DEFAULT '[]',
    publication_year INTEGER NULL,
    publication_date TEXT NULL,
    url TEXT NULL,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_ext_pub_doi ON external_publications(doi);
CREATE INDEX IF NOT EXISTS idx_ext_pub_norm_title ON external_publications(normalized_title);

CREATE TABLE IF NOT EXISTS research_query_cache (
    cache_key TEXT PRIMARY KEY,
    query_text TEXT NOT NULL,
    providers_key TEXT NOT NULL,
    response_json TEXT NOT NULL,
    expires_at TEXT NOT NULL,
    created_at TEXT NOT NULL
);
"""


class DatabaseManager:
    """Manages SQLite connections, schema initialization, and non-destructive migrations."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    def initialize(self) -> None:
        with self.get_connection() as conn:
            conn.executescript(SCHEMA_SQL)
            self._apply_safe_migrations(conn)
            conn.commit()

    def _apply_safe_migrations(self, conn: sqlite3.Connection) -> None:
        """Apply non-destructive column migrations for existing databases."""
        cols = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(analysis_history)").fetchall()
        }
        if "analysis_mode" not in cols:
            conn.execute(
                "ALTER TABLE analysis_history ADD COLUMN analysis_mode TEXT NOT NULL DEFAULT 'hybrid'"
            )

    @contextmanager
    def get_connection(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
        finally:
            conn.close()

    def check_health(self) -> bool:
        try:
            with self.get_connection() as conn:
                conn.execute("SELECT 1").fetchone()
            return True
        except sqlite3.Error:
            return False
