"""DocuVerify — Lightweight SQLite persistence for verifications, comparisons, and settings.

Uses Python's built-in ``sqlite3`` module (zero extra dependencies).
Stores only real processed records — never seeds fake or dummy data.
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from src.config import DATA_DIR

logger = logging.getLogger(__name__)

DEFAULT_PREFERENCES: Dict[str, Any] = {
    "ela_quality": 90,
    "ela_scale": 10,
    "ocr_confidence_threshold": 0.5,
    "include_heatmap": True,
    "report_include_raw_text": True,
    "auto_save_history": True,
}


def _resolve_db_path(db_path: Optional[Path | str] = None) -> Path:
    if db_path is not None:
        return Path(db_path)
    env_path = os.getenv("DOCUVERIFY_DB_PATH")
    if env_path:
        return Path(env_path)
    return DATA_DIR / "docuverify.db"


class HistoryStore:
    """SQLite-backed store for DocuVerify records and preferences."""

    def __init__(self, db_path: Optional[Path | str] = None) -> None:
        self.db_path = _resolve_db_path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=15)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS verifications (
                    id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    file_extension TEXT NOT NULL,
                    file_size_bytes INTEGER NOT NULL,
                    sha256_hash TEXT NOT NULL,
                    content_type TEXT,
                    outcome TEXT NOT NULL,
                    risk_level TEXT NOT NULL,
                    risk_score REAL,
                    processing_time_ms REAL NOT NULL,
                    forgery_status TEXT NOT NULL,
                    extraction_source TEXT NOT NULL,
                    vendor_name TEXT,
                    total_amount REAL,
                    currency TEXT,
                    report_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_verifications_created_at
                ON verifications (created_at DESC)
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS comparisons (
                    id TEXT PRIMARY KEY,
                    doc_a_filename TEXT NOT NULL,
                    doc_b_filename TEXT NOT NULL,
                    overall_status TEXT NOT NULL,
                    match_percentage REAL,
                    matched_count INTEGER NOT NULL,
                    inconsistent_count INTEGER NOT NULL,
                    mismatched_count INTEGER NOT NULL,
                    missing_count INTEGER NOT NULL,
                    result_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS preferences (
                    key TEXT PRIMARY KEY,
                    value_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )

    # ------------------------------------------------------------------
    # Verifications
    # ------------------------------------------------------------------

    def save_verification(self, report: Dict[str, Any]) -> Dict[str, Any]:
        record_id = report.get("id") or str(uuid.uuid4())
        created_at = report.get("timestamp") or datetime.now(timezone.utc).isoformat()
        report["id"] = record_id
        report["timestamp"] = created_at

        meta = report.get("document_metadata", {})
        invoice = report.get("extracted_data", {})
        forgery = report.get("forgery_analysis", {})
        extraction = report.get("extraction_metadata", {})

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO verifications (
                    id, filename, file_extension, file_size_bytes, sha256_hash,
                    content_type, outcome, risk_level, risk_score, processing_time_ms,
                    forgery_status, extraction_source, vendor_name, total_amount,
                    currency, report_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record_id,
                    report.get("filename", "unknown"),
                    meta.get("extension", ""),
                    int(meta.get("size_bytes", 0)),
                    meta.get("sha256", ""),
                    meta.get("content_type"),
                    report.get("outcome", "INCONCLUSIVE"),
                    report.get("risk_level", "INCONCLUSIVE"),
                    report.get("risk_score"),
                    float(report.get("total_processing_time_ms", 0.0)),
                    forgery.get("status", "unavailable"),
                    extraction.get("source", "unavailable"),
                    invoice.get("vendor_name"),
                    invoice.get("total_amount"),
                    invoice.get("currency"),
                    json.dumps(report),
                    created_at,
                ),
            )
        return report

    def get_verification(self, record_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT report_json FROM verifications WHERE id = ?",
                (record_id,),
            ).fetchone()
        if row is None:
            return None
        return json.loads(row["report_json"])

    def list_verifications(
        self,
        search: Optional[str] = None,
        outcome: Optional[str] = None,
        risk_level: Optional[str] = None,
        limit: int = 50,
        offset: int = 0,
    ) -> Dict[str, Any]:
        clauses: List[str] = []
        params: List[Any] = []

        if search and search.strip():
            escaped = (
                search.strip()
                .replace("\\", "\\\\")
                .replace("%", "\\%")
                .replace("_", "\\_")
            )
            like = f"%{escaped}%"
            clauses.append(
                "(filename LIKE ? ESCAPE '\\' "
                "OR COALESCE(vendor_name, '') LIKE ? ESCAPE '\\' "
                "OR sha256_hash LIKE ? ESCAPE '\\')"
            )
            params.extend([like, like, like])
        if outcome and outcome.upper() != "ALL":
            clauses.append("UPPER(outcome) = ?")
            params.append(outcome.upper())
        if risk_level and risk_level.upper() != "ALL":
            clauses.append("UPPER(risk_level) = ?")
            params.append(risk_level.upper())

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        limit = max(1, min(int(limit), 200))
        offset = max(0, int(offset))

        with self._connect() as conn:
            total = conn.execute(
                f"SELECT COUNT(*) AS cnt FROM verifications {where_sql}",
                params,
            ).fetchone()["cnt"]
            rows = conn.execute(
                f"""
                SELECT id, filename, file_extension, file_size_bytes, sha256_hash,
                       outcome, risk_level, risk_score, processing_time_ms,
                       forgery_status, extraction_source, vendor_name,
                       total_amount, currency, created_at
                FROM verifications
                {where_sql}
                ORDER BY created_at DESC
                LIMIT ? OFFSET ?
                """,
                params + [limit, offset],
            ).fetchall()

        return {
            "total": int(total),
            "limit": limit,
            "offset": offset,
            "items": [dict(r) for r in rows],
        }

    def delete_verification(self, record_id: str) -> bool:
        with self._connect() as conn:
            cursor = conn.execute(
                "DELETE FROM verifications WHERE id = ?",
                (record_id,),
            )
            return cursor.rowcount > 0

    def get_dashboard_stats(self) -> Dict[str, Any]:
        with self._connect() as conn:
            totals = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_documents,
                    SUM(CASE WHEN outcome = 'VERIFIED' THEN 1 ELSE 0 END) AS verified_count,
                    SUM(CASE WHEN outcome = 'SUSPICIOUS' THEN 1 ELSE 0 END) AS suspicious_count,
                    SUM(CASE WHEN outcome IN ('PENDING_REVIEW', 'INCONCLUSIVE') THEN 1 ELSE 0 END) AS pending_review_count,
                    AVG(processing_time_ms) AS avg_processing_time_ms
                FROM verifications
                """
            ).fetchone()

            risk_rows = conn.execute(
                """
                SELECT risk_level, COUNT(*) AS count
                FROM verifications
                GROUP BY risk_level
                """
            ).fetchall()

            recent_rows = conn.execute(
                """
                SELECT id, filename, file_extension, outcome, risk_level,
                       risk_score, extraction_source, forgery_status,
                       vendor_name, total_amount, currency, processing_time_ms,
                       created_at
                FROM verifications
                ORDER BY created_at DESC
                LIMIT 8
                """
            ).fetchall()

            daily_rows = conn.execute(
                """
                SELECT substr(created_at, 1, 10) AS date, COUNT(*) AS count,
                       SUM(CASE WHEN outcome = 'VERIFIED' THEN 1 ELSE 0 END) AS verified,
                       SUM(CASE WHEN outcome = 'SUSPICIOUS' THEN 1 ELSE 0 END) AS suspicious,
                       SUM(CASE WHEN outcome IN ('PENDING_REVIEW', 'INCONCLUSIVE') THEN 1 ELSE 0 END) AS review
                FROM verifications
                GROUP BY substr(created_at, 1, 10)
                ORDER BY date DESC
                LIMIT 14
                """
            ).fetchall()

            comparison_count = conn.execute(
                "SELECT COUNT(*) AS cnt FROM comparisons"
            ).fetchone()["cnt"]

        risk_distribution = {row["risk_level"]: int(row["count"]) for row in risk_rows}

        return {
            "total_documents": int(totals["total_documents"] or 0),
            "verified_documents": int(totals["verified_count"] or 0),
            "suspicious_documents": int(totals["suspicious_count"] or 0),
            "pending_reviews": int(totals["pending_review_count"] or 0),
            "comparisons_run": int(comparison_count or 0),
            "avg_processing_time_ms": (
                round(float(totals["avg_processing_time_ms"]), 1)
                if totals["avg_processing_time_ms"] is not None
                else None
            ),
            "risk_distribution": risk_distribution,
            "daily_activity": [dict(r) for r in reversed(daily_rows)],
            "recent_activity": [dict(r) for r in recent_rows],
        }

    # ------------------------------------------------------------------
    # Document Comparisons
    # ------------------------------------------------------------------

    def save_comparison(self, result: Dict[str, Any]) -> Dict[str, Any]:
        comp_id = result.get("id") or str(uuid.uuid4())
        created_at = result.get("timestamp") or datetime.now(timezone.utc).isoformat()
        result["id"] = comp_id
        result["timestamp"] = created_at
        summary = result.get("summary", {})

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO comparisons (
                    id, doc_a_filename, doc_b_filename, overall_status,
                    match_percentage, matched_count, inconsistent_count,
                    mismatched_count, missing_count, result_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    comp_id,
                    result.get("document_a", {}).get("filename", "doc_a"),
                    result.get("document_b", {}).get("filename", "doc_b"),
                    result.get("overall_status", "INSUFFICIENT_DATA"),
                    summary.get("match_percentage"),
                    int(summary.get("matched", 0)),
                    int(summary.get("inconsistent", 0)),
                    int(summary.get("mismatched", 0)),
                    int(summary.get("missing", 0)),
                    json.dumps(result),
                    created_at,
                ),
            )
        return result

    def list_comparisons(self, limit: int = 20) -> List[Dict[str, Any]]:
        limit = max(1, min(int(limit), 100))
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, doc_a_filename, doc_b_filename, overall_status,
                       match_percentage, matched_count, inconsistent_count,
                       mismatched_count, missing_count, created_at
                FROM comparisons
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_comparison(self, comp_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT result_json FROM comparisons WHERE id = ?",
                (comp_id,),
            ).fetchone()
        if row is None:
            return None
        return json.loads(row["result_json"])

    # ------------------------------------------------------------------
    # Preferences
    # ------------------------------------------------------------------

    def get_preferences(self) -> Dict[str, Any]:
        prefs = dict(DEFAULT_PREFERENCES)
        with self._connect() as conn:
            rows = conn.execute("SELECT key, value_json FROM preferences").fetchall()
        for row in rows:
            if row["key"] in DEFAULT_PREFERENCES:
                try:
                    prefs[row["key"]] = json.loads(row["value_json"])
                except json.JSONDecodeError:
                    logger.warning("Ignoring corrupted preference '%s'", row["key"])
        return prefs

    def update_preferences(self, updates: Dict[str, Any]) -> Dict[str, Any]:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            for key, value in updates.items():
                if key not in DEFAULT_PREFERENCES:
                    continue
                conn.execute(
                    """
                    INSERT INTO preferences (key, value_json, updated_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(key) DO UPDATE SET
                        value_json = excluded.value_json,
                        updated_at = excluded.updated_at
                    """,
                    (key, json.dumps(value), now),
                )
        return self.get_preferences()
