import json
import os
from typing import Any

import psycopg
from psycopg.rows import dict_row


def get_connection() -> psycopg.Connection[dict[str, Any]]:
    """Open a psycopg connection to Neon Postgres using DATABASE_URL."""
    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        raise RuntimeError("DATABASE_URL environment variable is not set")
    return psycopg.connect(database_url, row_factory=dict_row)


def load_kg() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Fetch all nodes and edges from kg_nodes and kg_edges."""
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT * FROM kg_nodes")
            nodes = cur.fetchall()
            cur.execute("SELECT * FROM kg_edges")
            edges = cur.fetchall()
    return nodes, edges


def get_active_provider_config() -> dict[str, Any] | None:
    """Fetch the active AI provider config, falling back to any row with a non-empty api_key."""
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT * FROM ai_provider_configs WHERE is_active = true LIMIT 1"
            )
            row = cur.fetchone()
            if row and row.get("api_key"):
                return row
            cur.execute(
                "SELECT * FROM ai_provider_configs WHERE api_key IS NOT NULL AND api_key <> '' LIMIT 1"
            )
            fallback = cur.fetchone()
            return fallback or row


def get_provider_config(provider: str) -> dict[str, Any] | None:
    """Fetch the AI provider config for a specific provider."""
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT * FROM ai_provider_configs WHERE provider = %s LIMIT 1",
                (provider,),
            )
            return cur.fetchone()


def update_provider_models(
    provider: str,
    models: list[str],
    status: str,
    message: str,
) -> None:
    """Update available models and verification status for a provider."""
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                UPDATE ai_provider_configs
                SET available_models = %s::jsonb,
                    status = %s,
                    status_message = %s,
                    updated_at = NOW()
                WHERE provider = %s
                """,
                (json.dumps(models), status, message, provider),
            )
        conn.commit()
