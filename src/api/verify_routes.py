"""DocuVerify — Extended Platform Routes (Dashboard, History, Reports, Comparison, Settings)."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, File, HTTPException, Query, UploadFile
from fastapi.responses import Response

from src.api.routes import save_upload_to_temp
from src.api.schemas import PreferencesUpdate
from src.services.document_comparator import compare_documents
from src.services.document_pipeline import get_runtime_capabilities
from src.services.history_store import HistoryStore
from src.services.report_generator import build_verification_pdf

logger = logging.getLogger(__name__)

verify_router = APIRouter(prefix="/api/v1", tags=["DocuVerify Platform"])


# ---------------------------------------------------------------------------
# Dashboard
# ---------------------------------------------------------------------------

@verify_router.get(
    "/dashboard/stats",
    summary="Dashboard verification statistics",
    description="Returns live aggregated metrics computed solely from SQLite history.",
)
async def get_dashboard_stats():
    store = HistoryStore()
    stats = store.get_dashboard_stats()
    stats["runtime"] = get_runtime_capabilities()
    return stats


# ---------------------------------------------------------------------------
# Verification History
# ---------------------------------------------------------------------------

@verify_router.get(
    "/history",
    summary="List verification history",
    description="Search and filter persisted document verifications.",
)
async def list_history(
    search: Optional[str] = Query(None, description="Search filename, vendor, or SHA-256"),
    outcome: Optional[str] = Query(None, description="VERIFIED, SUSPICIOUS, PENDING_REVIEW, INCONCLUSIVE"),
    risk_level: Optional[str] = Query(None, description="LOW, MEDIUM, HIGH, CRITICAL, INCONCLUSIVE"),
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
):
    store = HistoryStore()
    return store.list_verifications(
        search=search,
        outcome=outcome,
        risk_level=risk_level,
        limit=limit,
        offset=offset,
    )


@verify_router.get(
    "/history/{record_id}",
    summary="Get full explainable verification report",
)
async def get_history_item(record_id: str):
    store = HistoryStore()
    record = store.get_verification(record_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Verification record not found.")
    return record


@verify_router.delete(
    "/history/{record_id}",
    summary="Delete a verification record",
)
async def delete_history_item(record_id: str):
    store = HistoryStore()
    deleted = store.delete_verification(record_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Verification record not found.")
    return {"deleted": True, "id": record_id}


# ---------------------------------------------------------------------------
# Feature 1: Explainable Verification Report PDF Export
# ---------------------------------------------------------------------------

@verify_router.get(
    "/reports/{record_id}/pdf",
    summary="Download Explainable Verification Report as PDF",
    responses={200: {"content": {"application/pdf": {}}}},
)
async def download_report_pdf(record_id: str):
    store = HistoryStore()
    record = store.get_verification(record_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Verification record not found.")

    prefs = store.get_preferences()
    try:
        pdf_bytes = build_verification_pdf(
            record,
            include_raw_text=bool(prefs.get("report_include_raw_text", True)),
        )
    except ImportError as exc:
        raise HTTPException(
            status_code=503,
            detail=f"PDF export unavailable (ReportLab missing): {exc}",
        )
    except Exception as exc:
        logger.error("PDF generation failed for %s: %s", record_id, exc, exc_info=True)
        raise HTTPException(status_code=500, detail=f"Failed to generate PDF report: {exc}")

    stem = re.sub(r"[^A-Za-z0-9._-]", "_", Path(record.get("filename", "document")).stem)
    dl_name = f"DocuVerify_Report_{stem}_{record_id[:8]}.pdf"
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{dl_name}"'},
    )


# ---------------------------------------------------------------------------
# Feature 2: Document Comparison & Consistency Check
# ---------------------------------------------------------------------------

@verify_router.post(
    "/compare-documents",
    summary="Compare two documents for field consistency",
    description=(
        "Upload two related documents (e.g. invoice vs purchase order, ID vs form). "
        "Reuses the shared text extraction pipeline and InvoiceParser + RapidFuzz "
        "to report matched, inconsistent, mismatched, and missing fields."
    ),
)
async def compare_two_documents(
    file_a: UploadFile = File(..., description="Reference document (Document A)"),
    file_b: UploadFile = File(..., description="Submitted document (Document B)"),
):
    path_a, _, name_a = await save_upload_to_temp(file_a)
    path_b = ""
    try:
        path_b, _, name_b = await save_upload_to_temp(file_b)
        store = HistoryStore()
        prefs = store.get_preferences()
        result = compare_documents(
            path_a=Path(path_a),
            filename_a=name_a,
            path_b=Path(path_b),
            filename_b=name_b,
            ocr_confidence_threshold=float(prefs.get("ocr_confidence_threshold", 0.5)),
        )
        if prefs.get("auto_save_history", True):
            result = store.save_comparison(result)
        return result
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Document comparison failed: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=str(exc))
    finally:
        Path(path_a).unlink(missing_ok=True)
        if path_b:
            Path(path_b).unlink(missing_ok=True)


@verify_router.get(
    "/comparisons",
    summary="List recent document comparisons",
)
async def list_comparisons(limit: int = Query(20, ge=1, le=100)):
    store = HistoryStore()
    return {"items": store.list_comparisons(limit=limit)}


@verify_router.get(
    "/comparisons/{comp_id}",
    summary="Get full comparison result",
)
async def get_comparison(comp_id: str):
    store = HistoryStore()
    record = store.get_comparison(comp_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Comparison record not found.")
    return record


# ---------------------------------------------------------------------------
# Settings & Runtime Diagnostics
# ---------------------------------------------------------------------------

@verify_router.get(
    "/settings/runtime",
    summary="Get live runtime diagnostics and model availability",
)
async def get_runtime_settings():
    store = HistoryStore()
    return {
        "runtime": get_runtime_capabilities(),
        "preferences": store.get_preferences(),
    }


@verify_router.get(
    "/settings/preferences",
    summary="Get saved application preferences",
)
async def get_preferences():
    store = HistoryStore()
    return store.get_preferences()


@verify_router.put(
    "/settings/preferences",
    summary="Update application preferences",
)
async def update_preferences(payload: PreferencesUpdate):
    store = HistoryStore()
    updates = payload.model_dump(exclude_none=True)
    return store.update_preferences(updates)
