"""
PostgreSQL access: connection pooling, pgvector registration, schema bootstrap.

One connection story, two environments
--------------------------------------
Local development runs the `pgvector/pgvector:pg17` container with an ordinary
password. Azure runs Azure Database for PostgreSQL Flexible Server with **no
password at all** — you obtain a short-lived Entra ID access token and present
it where a password would go.

Both paths land in the same pool and execute the same SQL. That is the point:
you should not have to rewrite your data layer to move from a laptop to Azure.

Why a pool?
    Opening a Postgres connection costs a TCP handshake, a TLS handshake, and
    server-side process startup — tens of milliseconds. In a request-per-query
    service that dwarfs the query itself. A pool keeps a handful of connections
    warm and hands them out.

Why `psycopg` version 3?
    It is the current maintained driver, has first-class support in the pgvector
    Python package, and is what Microsoft's own passwordless-auth package
    recommends for new projects.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import psycopg
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from arag.config import ConfigError, get_settings

SCHEMA_PATH = Path(__file__).resolve().parent / "schema.sql"

# Entra ID scope for Azure Database for PostgreSQL. Note this is a *different*
# scope from the one used for Azure OpenAI — each Azure service has its own.
POSTGRES_ENTRA_SCOPE = "https://ossrdbms-aad.database.windows.net/.default"

_POOL: ConnectionPool | None = None


class DatabaseError(RuntimeError):
    """Database problem, phrased so a human can act on it."""


def _entra_password() -> str:
    """Fetch an Entra access token to use as the Postgres password."""
    try:
        from azure.identity import DefaultAzureCredential
    except ImportError as exc:  # pragma: no cover
        raise ConfigError("azure-identity is not installed. Run `uv sync`.") from exc

    try:
        return DefaultAzureCredential().get_token(POSTGRES_ENTRA_SCOPE).token
    except Exception as exc:  # noqa: BLE001
        raise DatabaseError(
            "Could not get an Entra ID token for PostgreSQL.\n"
            "  - Locally: run `az login`.\n"
            "  - The PG_USER must be an Entra principal that has been created as a\n"
            "    role in the database (see docs/05-azure-setup.md).\n"
            f"  - Underlying error: {exc}"
        ) from exc


def _configure_connection(conn: psycopg.Connection) -> None:
    """
    Run for every connection the pool creates.

    `register_vector` teaches psycopg how to convert between Python lists and
    the pgvector `vector` type in both directions. Without it you would be
    formatting vectors into SQL strings by hand — slow, and an injection risk.

    Note the bootstrap ordering problem this handles: registration looks up the
    `vector` type OID, which does not exist until `CREATE EXTENSION vector` has
    run. On a brand-new database that means the very first connection fails
    before it can create the extension. So we create it first, tolerating the
    case where we lack permission — `init_schema` then raises the proper,
    actionable error.
    """
    try:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    except psycopg.Error:
        conn.rollback()

    try:
        register_vector(conn)
    except psycopg.ProgrammingError:
        # The extension is genuinely unavailable. Let the connection through so
        # that non-vector work (and a clear error from init_schema) still runs.
        conn.rollback()


def get_pool() -> ConnectionPool:
    """The process-wide connection pool."""
    global _POOL
    if _POOL is not None:
        return _POOL

    settings = get_settings()
    settings.require_postgres()

    password = _entra_password() if settings.use_entra_for_postgres else None
    conninfo = settings.pg_conninfo(password=password)

    try:
        _POOL = ConnectionPool(
            conninfo=conninfo,
            min_size=1,
            max_size=5,
            configure=_configure_connection,
            kwargs={"row_factory": dict_row, "autocommit": True},
            open=True,
            timeout=15.0,
        )
        # Fail here, loudly, rather than on some later query.
        with _POOL.connection() as conn:
            conn.execute("SELECT 1")
    except Exception as exc:  # noqa: BLE001
        _POOL = None
        raise DatabaseError(
            f"Could not connect to PostgreSQL at "
            f"{settings.pg_host}:{settings.pg_port}/{settings.pg_database}.\n"
            "  - Local development: run `docker compose up -d`, then retry.\n"
            "  - Azure: check the firewall rule for your client IP and that\n"
            "    PG_SSLMODE=require.\n"
            f"  - Underlying error: {exc}"
        ) from exc

    return _POOL


def close_pool() -> None:
    global _POOL
    if _POOL is not None:
        _POOL.close()
        _POOL = None


@contextmanager
def connection() -> Iterator[psycopg.Connection]:
    with get_pool().connection() as conn:
        yield conn


def query(sql: str, params: Any = None) -> list[dict[str, Any]]:
    """Run a read query and return rows as dictionaries.

    `params` is passed to psycopg for **server-side parameter binding**. Values
    never become part of the SQL text, so string values cannot alter the query.
    This is the only correct defence against SQL injection; escaping by hand is
    not. Every query in this repo goes through here.
    """
    with connection() as conn, conn.cursor() as cur:
        cur.execute(sql, params)
        if cur.description is None:
            return []
        return cur.fetchall()


def execute(sql: str, params: Any = None) -> None:
    with connection() as conn, conn.cursor() as cur:
        cur.execute(sql, params)


# ═══════════════════════════════════════════════════════════════════════════
#  Schema bootstrap
# ═══════════════════════════════════════════════════════════════════════════


def render_schema() -> str:
    """Load schema.sql and substitute the configured embedding dimension."""
    settings = get_settings()
    sql = SCHEMA_PATH.read_text()
    return sql.replace("{{EMBEDDING_DIMENSIONS}}", str(settings.embedding_dimensions))


def init_schema() -> None:
    """Create the extension, tables and indexes. Safe to run repeatedly."""
    settings = get_settings()
    sql = render_schema()

    with connection() as conn:
        try:
            conn.execute(sql)
        except psycopg.errors.InsufficientPrivilege as exc:
            raise DatabaseError(
                "Not allowed to CREATE EXTENSION vector.\n"
                "On Azure Database for PostgreSQL you must first add `vector` to the\n"
                "`azure.extensions` server parameter, then reconnect. See\n"
                "docs/05-azure-setup.md.\n"
                f"Underlying error: {exc}"
            ) from exc

    # Catch the classic mismatch early: an existing table built for a different
    # embedding model will silently reject every insert otherwise.
    actual = vector_column_dimensions()
    if actual is not None and actual != settings.embedding_dimensions:
        raise DatabaseError(
            f"The `chunks.embedding` column is vector({actual}) but your configured "
            f"embedding model produces {settings.embedding_dimensions} dimensions.\n"
            "You changed embedding models against an existing database. Fix by either\n"
            "  - setting EMBEDDING_DIMENSIONS back, or\n"
            "  - running `arag init-db --drop` to rebuild and re-ingest."
        )


def vector_column_dimensions() -> int | None:
    """Read back the declared dimension of `chunks.embedding`, if the table exists."""
    rows = query(
        """
        SELECT format_type(a.atttypid, a.atttypmod) AS coltype
        FROM pg_attribute a
        JOIN pg_class c ON c.oid = a.attrelid
        WHERE c.relname = 'chunks' AND a.attname = 'embedding' AND a.attnum > 0
        """
    )
    if not rows:
        return None
    match = re.search(r"vector\((\d+)\)", rows[0]["coltype"])
    return int(match.group(1)) if match else None


def drop_all() -> None:
    """Tear down every table. Used by `arag init-db --drop`."""
    execute(
        """
        DROP TABLE IF EXISTS chunks, documents, rates, fees, transactions, products CASCADE;
        """
    )


def stats() -> dict[str, int]:
    """Row counts, for `arag doctor` and post-ingest confirmation."""
    out: dict[str, int] = {}
    for table in ("documents", "chunks", "products", "rates", "fees", "transactions"):
        try:
            rows = query(f"SELECT count(*) AS n FROM {table}")  # noqa: S608 - fixed identifiers
            out[table] = rows[0]["n"]
        except psycopg.errors.UndefinedTable:
            out[table] = 0
    return out
