"""DocuVerify — Document Comparison & Consistency Check Service.

Reuses the shared ``extract_document_text`` and ``InvoiceParser`` pipeline,
extended with lightweight regex extractors for general document consistency
fields (names, ID numbers, addresses, emails, phone numbers, dates, amounts).
Uses ``rapidfuzz`` (already installed) for normalized string similarity.
"""

from __future__ import annotations

import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from rapidfuzz import fuzz

from src.services.document_pipeline import extract_document_text


# ---------------------------------------------------------------------------
# Additional general-document field extractors (extending InvoiceParser)
# ---------------------------------------------------------------------------

def _extract_first(patterns: List[re.Pattern], text: str) -> Optional[str]:
    for pat in patterns:
        match = pat.search(text)
        if match:
            value = re.sub(r"\s+", " ", match.group(1)).strip(" :.,;-")
            if value:
                return value
    return None


def extract_comparison_fields(extraction: Dict[str, Any]) -> Dict[str, Any]:
    """Extract normalized comparable fields from an extraction result."""
    inv = extraction.get("invoice_dict", {}) or {}
    raw_text = extraction.get("raw_text") or ""

    name_val = _extract_first(
        [
            re.compile(r"(?:Full\s*Name|Applicant\s*Name|Account\s*Holder|Customer\s*Name|Name|Holder|Bill\s*To|To)\s*[:\-]\s*([A-Za-z][A-Za-z .,'\-]{2,60})", re.IGNORECASE),
        ],
        raw_text,
    )

    id_number = _extract_first(
        [
            re.compile(r"(?:ID\s*(?:No|Number|#)|Identity\s*(?:No|Number)|SSN|Passport\s*(?:No|Number)|PAN|Aadhaar|License\s*(?:No|Number)|National\s*ID|Tax\s*ID|GSTIN|EIN)\s*[:\-#]?\s*([A-Z0-9][A-Z0-9\-/]{3,24})", re.IGNORECASE),
        ],
        raw_text,
    )

    doc_number = inv.get("invoice_number") or _extract_first(
        [
            re.compile(r"(?:PO\s*(?:No|Number|#)|Purchase\s*Order|Reference\s*(?:No|Number|#)|Doc(?:ument)?\s*(?:No|Number|#)|Certificate\s*(?:No|Number|#)|Policy\s*(?:No|Number|#))\s*[:\-#]?\s*([A-Z0-9][A-Z0-9\-/]{2,24})", re.IGNORECASE),
        ],
        raw_text,
    )

    address = _extract_first(
        [
            re.compile(r"(?:Address|Billing\s*Address|Residence|Location)\s*[:\-]\s*([^\n]{8,120})", re.IGNORECASE),
        ],
        raw_text,
    )

    email = _extract_first(
        [re.compile(r"\b([A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,})\b")],
        raw_text,
    )

    phone = _extract_first(
        [re.compile(r"(?:Phone|Tel|Mobile|Contact)\s*[:\-]?\s*(\+?\d[\d\s\-()]{7,18}\d)", re.IGNORECASE)],
        raw_text,
    )

    # Keep numeric amounts normalized to float if present
    def _num_str(val: Any) -> Optional[str]:
        if val is None:
            return None
        try:
            return f"{float(val):.2f}"
        except (TypeError, ValueError):
            return None

    return {
        "vendor_name": inv.get("vendor_name"),
        "name": name_val,
        "date": inv.get("date"),
        "id_number": id_number,
        "document_number": doc_number,
        "address": address,
        "email": email,
        "phone": phone,
        "subtotal": _num_str(inv.get("subtotal")),
        "tax": _num_str(inv.get("tax")),
        "total_amount": _num_str(inv.get("total_amount")),
        "currency": inv.get("currency") if inv.get("total_amount") is not None else None,
    }


FIELD_META: List[Tuple[str, str, str]] = [
    ("vendor_name", "Vendor / Issuing Entity", "text"),
    ("name", "Person / Holder Name", "text"),
    ("date", "Document Date", "date"),
    ("id_number", "Identification Number", "id"),
    ("document_number", "Document / Invoice / PO #", "id"),
    ("address", "Address", "text"),
    ("email", "Email Address", "text"),
    ("phone", "Phone Number", "id"),
    ("subtotal", "Subtotal Amount", "numeric"),
    ("tax", "Tax Amount", "numeric"),
    ("total_amount", "Total Amount", "numeric"),
    ("currency", "Currency", "exact"),
]


def _normalize_text(val: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", val.lower()).strip()


def _normalize_id(val: str) -> str:
    return re.sub(r"[^a-z0-9]", "", val.lower())


def _compare_single_field(
    val_a: Optional[str],
    val_b: Optional[str],
    mode: str,
) -> Tuple[str, Optional[float], str]:
    """Compare two extracted values. Returns ``(status, similarity_0_to_100, note)``."""
    a = (val_a or "").strip() or None
    b = (val_b or "").strip() or None

    if a is None and b is None:
        return "missing", None, "Not extracted from either document."
    if a is None:
        return "missing", None, "Missing from Document A."
    if b is None:
        return "missing", None, "Missing from Document B."

    if mode == "numeric":
        try:
            fa, fb = float(a), float(b)
            diff = abs(fa - fb)
            if diff <= 0.01:
                return "matched", 100.0, "Exact numeric match."
            rel = diff / max(abs(fa), abs(fb), 1e-9)
            sim = round(max(0.0, (1.0 - rel) * 100.0), 1)
            if rel <= 0.02:
                return "inconsistent", sim, f"Minor numeric variance of {diff:.2f} ({rel * 100:.1f}%)."
            return "mismatched", sim, f"Numeric mismatch: difference of {diff:.2f}."
        except ValueError:
            pass

    if mode == "exact":
        if a.lower() == b.lower():
            return "matched", 100.0, "Exact match."
        return "mismatched", 0.0, f"Values differ ('{a}' vs '{b}')."

    if mode == "date":
        if a == b:
            return "matched", 100.0, "Dates match exactly."
        try:
            da = datetime.strptime(a, "%Y-%m-%d").date()
            db = datetime.strptime(b, "%Y-%m-%d").date()
            day_diff = abs((da - db).days)
            if day_diff <= 3:
                return "inconsistent", max(60.0, 100.0 - day_diff * 10.0), f"Dates differ by {day_diff} day(s)."
            return "mismatched", 0.0, f"Dates differ by {day_diff} day(s)."
        except ValueError:
            return "mismatched", round(float(fuzz.ratio(a, b)), 1), "Date values differ."

    if mode == "id":
        na, nb = _normalize_id(a), _normalize_id(b)
        if na == nb:
            return "matched", 100.0, "Normalized identifier matches exactly."
        sim = round(float(fuzz.ratio(na, nb)), 1)
        if sim >= 80.0:
            return "inconsistent", sim, "Identifiers are similar but not identical — check for OCR typos or alteration."
        return "mismatched", sim, "Identifiers do not match."

    # Fuzzy text compare using RapidFuzz
    na, nb = _normalize_text(a), _normalize_text(b)
    if na == nb:
        return "matched", 100.0, "Normalized text matches exactly."
    sim = round(float(fuzz.token_sort_ratio(na, nb)), 1)
    if sim >= 90.0:
        return "matched", sim, "High text similarity match."
    if sim >= 60.0:
        return "inconsistent", sim, "Partial text overlap — verify formatting or minor discrepancy."
    return "mismatched", sim, "Values differ substantially."


def compare_documents(
    path_a: Path,
    filename_a: str,
    path_b: Path,
    filename_b: str,
    ocr_confidence_threshold: float = 0.5,
) -> Dict[str, Any]:
    """Extract fields from two documents and compute a detailed consistency report."""
    t0 = time.time()

    ext_a = extract_document_text(path_a, ocr_confidence_threshold=ocr_confidence_threshold)
    ext_b = extract_document_text(path_b, ocr_confidence_threshold=ocr_confidence_threshold)

    fields_a = extract_comparison_fields(ext_a)
    fields_b = extract_comparison_fields(ext_b)

    comparisons: List[Dict[str, Any]] = []
    matched = inconsistent = mismatched = missing_both = missing_one = 0

    for key, label, mode in FIELD_META:
        va = fields_a.get(key)
        vb = fields_b.get(key)
        status, similarity, note = _compare_single_field(va, vb, mode)

        if status == "matched":
            matched += 1
        elif status == "inconsistent":
            inconsistent += 1
        elif status == "mismatched":
            mismatched += 1
        else:
            if va is None and vb is None:
                missing_both += 1
            else:
                missing_one += 1

        comparisons.append(
            {
                "field_key": key,
                "field_label": label,
                "doc_a_value": va,
                "doc_b_value": vb,
                "status": status,
                "similarity_score": similarity,
                "note": note,
            }
        )

    comparable_count = matched + inconsistent + mismatched
    match_pct: Optional[float] = (
        round((matched / comparable_count) * 100.0, 1) if comparable_count > 0 else None
    )

    if comparable_count == 0:
        overall_status = "INSUFFICIENT_DATA"
        summary_text = (
            "No overlapping fields could be extracted from both documents. "
            "Check that both files contain readable text or install OCR dependencies for scanned images."
        )
    elif mismatched > 0:
        overall_status = "DISCREPANCIES_FOUND"
        summary_text = (
            f"Found {mismatched} mismatched field(s) and {inconsistent} inconsistent field(s) "
            f"across {comparable_count} comparable field(s) ({match_pct:.1f}% exact/high match)."
        )
    elif inconsistent > 0:
        overall_status = "NEEDS_REVIEW"
        summary_text = (
            f"{matched} field(s) matched with {inconsistent} minor inconsistency(ies) requiring review "
            f"({match_pct:.1f}% match rate)."
        )
    else:
        overall_status = "CONSISTENT"
        summary_text = (
            f"All {matched} comparable field(s) matched consistently between both documents."
        )

    total_ms = round((time.time() - t0) * 1000, 2)

    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "overall_status": overall_status,
        "summary_text": summary_text,
        "document_a": {
            "filename": filename_a,
            "extraction_status": ext_a["status"],
            "extraction_source": ext_a["source"],
            "ocr_confidence": ext_a.get("ocr_confidence"),
            "reason": ext_a.get("reason"),
            "fields_extracted_count": sum(1 for v in fields_a.values() if v is not None),
        },
        "document_b": {
            "filename": filename_b,
            "extraction_status": ext_b["status"],
            "extraction_source": ext_b["source"],
            "ocr_confidence": ext_b.get("ocr_confidence"),
            "reason": ext_b.get("reason"),
            "fields_extracted_count": sum(1 for v in fields_b.values() if v is not None),
        },
        "summary": {
            "comparable_fields": comparable_count,
            "matched": matched,
            "inconsistent": inconsistent,
            "mismatched": mismatched,
            "missing": missing_one + missing_both,
            "missing_one_side": missing_one,
            "match_percentage": match_pct,
        },
        "field_comparisons": comparisons,
        "processing_time_ms": total_ms,
    }
