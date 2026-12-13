"""PostgreSQL cache for Hugging Face README and Dataset Viewer evidence."""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any

import psycopg

from catalog_db.connection import connect

UPSERT_EVIDENCE = """
INSERT INTO dataset_evidence (
    repo_id, evidence_type, subset, split, source_url, revision,
    fetched_at, payload, status
) VALUES (
    %(repo_id)s, %(evidence_type)s, %(subset)s, %(split)s, %(source_url)s, %(revision)s,
    %(fetched_at)s, %(payload)s::jsonb, %(status)s
)
ON CONFLICT (repo_id, evidence_type, subset, split) DO UPDATE SET
    source_url = EXCLUDED.source_url,
    revision = EXCLUDED.revision,
    fetched_at = EXCLUDED.fetched_at,
    payload = EXCLUDED.payload,
    status = EXCLUDED.status
"""

SELECT_EVIDENCE = """
SELECT
    repo_id,
    evidence_type,
    subset,
    split,
    source_url,
    revision,
    fetched_at,
    payload,
    status
FROM dataset_evidence
WHERE repo_id = %(repo_id)s
  AND evidence_type = %(evidence_type)s
  AND subset = %(subset)s
  AND split = %(split)s
"""


def _payload_dict(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return dict(value)
    if isinstance(value, str) and value.strip():
        parsed = json.loads(value)
        if isinstance(parsed, dict):
            return parsed
    return {}


def fetch_evidence(
    conn: psycopg.Connection[Any],
    repo_id: str,
    evidence_type: str,
    *,
    subset: str = "",
    split: str = "",
) -> dict[str, Any] | None:
    """Return one cache row, or None when this evidence has not been stored."""
    with conn.cursor(row_factory=psycopg.rows.dict_row) as cur:
        cur.execute(
            SELECT_EVIDENCE,
            {
                "repo_id": repo_id,
                "evidence_type": evidence_type,
                "subset": subset or "",
                "split": split or "",
            },
        )
        row = cur.fetchone()
    if not row:
        return None
    record = dict(row)
    record["payload"] = _payload_dict(record.get("payload"))
    return record


def upsert_evidence(conn: psycopg.Connection[Any], record: dict[str, Any]) -> None:
    """Insert or replace one evidence cache row."""
    fetched_at = record.get("fetched_at")
    if not isinstance(fetched_at, datetime):
        raise TypeError("fetched_at must be a datetime")
    payload = record.get("payload")
    if not isinstance(payload, dict):
        payload = {}
    conn.execute(
        UPSERT_EVIDENCE,
        {
            "repo_id": record["repo_id"],
            "evidence_type": record["evidence_type"],
            "subset": record.get("subset") or "",
            "split": record.get("split") or "",
            "source_url": record.get("source_url") or "",
            "revision": record.get("revision"),
            "fetched_at": fetched_at,
            "payload": json.dumps(payload),
            "status": record.get("status") or "ok",
        },
    )


class PostgresEvidenceCache:
    """Read and write ``dataset_evidence`` using short-lived connections.

    Cache failures are swallowed so a focused answer can still use catalog
    metadata or a live Hugging Face response.
    """

    def get(
        self,
        repo_id: str,
        evidence_type: str,
        subset: str = "",
        split: str = "",
    ) -> dict[str, Any] | None:
        try:
            with connect() as conn:
                return fetch_evidence(
                    conn,
                    repo_id,
                    evidence_type,
                    subset=subset,
                    split=split,
                )
        except Exception:
            return None

    def put(self, record: dict[str, Any]) -> None:
        try:
            with connect() as conn:
                upsert_evidence(conn, record)
        except Exception:
            return
