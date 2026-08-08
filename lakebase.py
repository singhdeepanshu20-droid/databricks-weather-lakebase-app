from __future__ import annotations

import base64
import os
from contextlib import contextmanager

import psycopg2
from databricks.sdk import WorkspaceClient
from psycopg2.extras import RealDictCursor
from sqlalchemy import create_engine

try:
    _w = WorkspaceClient()
except Exception:
    _w = None

_SCOPE = os.environ.get("LAKEBASE_SECRET_SCOPE", "database")
_KEY = os.environ.get("LAKEBASE_SECRET_KEY", "lakebase-url")


def _lakebase_url() -> str:
    """Fetch and decode the Lakebase connection URL from environment or Databricks secret scope."""
    if env_url := os.environ.get("LAKEBASE_URL"):
        return env_url
    if _w is not None:
        secret = _w.secrets.get_secret(scope=_SCOPE, key=_KEY)
        return base64.b64decode(secret.value).decode("utf-8")
    raise ValueError("LAKEBASE_URL environment variable is not set and Databricks WorkspaceClient is unavailable.")



@contextmanager
def get_connection():
    """Yield a raw psycopg2 connection with a RealDictCursor factory."""
    conn = psycopg2.connect(_lakebase_url(), cursor_factory=RealDictCursor)
    try:
        yield conn
    finally:
        conn.close()


def get_engine():
    """Return a SQLAlchemy engine for Lakebase."""
    return create_engine(_lakebase_url())


def run_query(sql: str, params: tuple | dict | None = None) -> list[dict]:
    """Run a read query against Lakebase and return rows as list[dict]."""
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, params)
            return cur.fetchall()


def run_write(sql: str, params: tuple | dict | None = None) -> int:
    """Run an INSERT/UPDATE/DELETE against Lakebase, return affected row count."""
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, params)
            conn.commit()
            return cur.rowcount


def ensure_weather_tables(
    docs_table: str = "weather_documents",
    embeds_table: str = "weather_embeddings",
    dim: int = 384,
):
    """Ensure weather_documents and weather_embeddings tables and indexes exist in Lakebase."""
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
            cur.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {docs_table} (
                    id TEXT PRIMARY KEY,
                    location TEXT NOT NULL,
                    source_type TEXT NOT NULL,
                    headline TEXT NOT NULL,
                    narrative_text TEXT NOT NULL,
                    issued_at TIMESTAMPTZ,
                    payload JSONB NOT NULL,
                    synced_at TIMESTAMPTZ NOT NULL DEFAULT now()
                );
                """
            )
            cur.execute(
                f"CREATE INDEX IF NOT EXISTS idx_{docs_table}_location ON {docs_table} (location);"
            )
            cur.execute(
                f"CREATE INDEX IF NOT EXISTS idx_{docs_table}_source_type ON {docs_table} (source_type);"
            )

            cur.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {embeds_table} (
                    id TEXT PRIMARY KEY,
                    document_id TEXT NOT NULL REFERENCES {docs_table}(id) ON DELETE CASCADE,
                    chunk_index INT NOT NULL,
                    chunk_text TEXT NOT NULL,
                    embedding VECTOR({dim}) NOT NULL,
                    model_name TEXT NOT NULL,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
                );
                """
            )
            cur.execute(
                f"CREATE INDEX IF NOT EXISTS idx_{embeds_table}_embedding "
                f"ON {embeds_table} USING hnsw (embedding vector_cosine_ops);"
            )
            conn.commit()

