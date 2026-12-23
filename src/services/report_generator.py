"""DocuVerify — Explainable Verification Report PDF Generator.

Uses ReportLab (already installed in the environment) to render a clean,
audit-ready PDF verification report directly from actual pipeline outputs.
Clearly separates ML model predictions, ELA forensic signals, and
deterministic validation checks.
"""

from __future__ import annotations

import base64
import io
from typing import Any, Dict, List
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    HRFlowable,
    Image as RLImage,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

# Design palette matching DocuVerify SaaS UI
NAVY = colors.HexColor("#0F172A")
SLATE = colors.HexColor("#475569")
MUTED = colors.HexColor("#64748B")
BORDER = colors.HexColor("#CBD5E1")
BG_LIGHT = colors.HexColor("#F8FAFC")
BLUE = colors.HexColor("#2563EB")
GREEN = colors.HexColor("#059669")
GREEN_BG = colors.HexColor("#ECFDF5")
RED = colors.HexColor("#DC2626")
RED_BG = colors.HexColor("#FEF2F2")
AMBER = colors.HexColor("#D97706")
AMBER_BG = colors.HexColor("#FFFBEB")
GRAY_BG = colors.HexColor("#F1F5F9")


def _status_colors(status: str):
    key = (status or "").upper()
    if key in ("VERIFIED", "LOW", "PASS", "AUTHENTIC", "MATCHED", "CONSISTENT"):
        return GREEN, GREEN_BG
    if key in ("SUSPICIOUS", "CRITICAL", "HIGH", "FAIL", "TAMPERED", "MISMATCHED", "DISCREPANCIES_FOUND"):
        return RED, RED_BG
    if key in ("PENDING_REVIEW", "MEDIUM", "WARNING", "INCONSISTENT", "NEEDS_REVIEW"):
        return AMBER, AMBER_BG
    return SLATE, GRAY_BG


def _safe(value: Any, fallback: str = "Unavailable") -> str:
    if value is None or value == "":
        return fallback
    text = str(value).replace("₹", "INR ")
    return escape(text)


def _format_bytes(size: int) -> str:
    if size < 1024:
        return f"{size} B"
    if size < 1024 * 1024:
        return f"{size / 1024:.1f} KB"
    return f"{size / (1024 * 1024):.2f} MB"


def build_verification_pdf(
    report: Dict[str, Any],
    include_raw_text: bool = True,
) -> bytes:
    """Generate a downloadable PDF bytes buffer for an explainable verification report."""
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=16 * mm,
        rightMargin=16 * mm,
        topMargin=14 * mm,
        bottomMargin=14 * mm,
        title=f"DocuVerify Report - {report.get('filename', 'document')}",
        author="DocuVerify Platform",
    )

    styles = getSampleStyleSheet()
    s_brand = ParagraphStyle(
        "DVBrand",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=16,
        textColor=colors.white,
        spaceAfter=2,
    )
    s_brand_sub = ParagraphStyle(
        "DVBrandSub",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9,
        textColor=colors.HexColor("#CBD5E1"),
    )
    s_h2 = ParagraphStyle(
        "DVH2",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=11,
        textColor=NAVY,
        spaceBefore=12,
        spaceAfter=5,
    )
    s_body = ParagraphStyle(
        "DVBody",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8.5,
        leading=12,
        textColor=NAVY,
    )
    s_muted = ParagraphStyle(
        "DVMuted",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=7.5,
        leading=10.5,
        textColor=MUTED,
    )
    s_mono = ParagraphStyle(
        "DVMono",
        parent=styles["Normal"],
        fontName="Courier",
        fontSize=7,
        leading=9.5,
        textColor=SLATE,
    )

    elements: List[Any] = []
    page_width = A4[0] - 32 * mm

    # --- Header Banner ---
    report_id = _safe(report.get("id"), "unpersisted")
    timestamp = _safe(report.get("timestamp"), "")
    header_table = Table(
        [
            [
                Paragraph("DocuVerify", s_brand),
                Paragraph(
                    f"<b>EXPLAINABLE VERIFICATION REPORT</b><br/>"
                    f"ID: {report_id[:18]}<br/>{timestamp[:19].replace('T', ' ')} UTC",
                    ParagraphStyle(
                        "DVHeaderRight",
                        parent=s_body,
                        fontSize=8,
                        textColor=colors.HexColor("#E2E8F0"),
                        alignment=2,
                    ),
                ),
            ],
            [
                Paragraph(
                    "AI-powered document authenticity and verification platform",
                    s_brand_sub,
                ),
                Paragraph("", s_brand_sub),
            ],
        ],
        colWidths=[page_width * 0.55, page_width * 0.45],
    )
    header_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), NAVY),
                ("LEFTPADDING", (0, 0), (-1, -1), 12),
                ("RIGHTPADDING", (0, 0), (-1, -1), 12),
                ("TOPPADDING", (0, 0), (-1, 0), 12),
                ("BOTTOMPADDING", (0, 1), (-1, 1), 11),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ]
        )
    )
    elements.append(header_table)
    elements.append(Spacer(1, 8))

    # --- Outcome Summary Strip ---
    outcome = str(report.get("outcome", "INCONCLUSIVE"))
    risk_level = str(report.get("risk_level", "INCONCLUSIVE"))
    risk_score = report.get("risk_score")
    risk_score_label = f"{risk_score * 100:.1f}%" if isinstance(risk_score, (int, float)) else "Unavailable (no ML risk model ran)"
    fg_color, bg_color = _status_colors(outcome)

    outcome_table = Table(
        [
            [
                Paragraph(f"<b>OVERALL OUTCOME</b><br/><font size='12'>{escape(outcome.replace('_', ' '))}</font>", ParagraphStyle("Out", parent=s_body, textColor=fg_color)),
                Paragraph(f"<b>RISK LEVEL</b><br/><font size='11'>{escape(risk_level)}</font>", ParagraphStyle("Risk", parent=s_body, textColor=fg_color)),
                Paragraph(f"<b>ML RISK SCORE</b><br/>{escape(risk_score_label)}", s_body),
                Paragraph(f"<b>PROCESSING TIME</b><br/>{report.get('total_processing_time_ms', 0):.1f} ms", s_body),
            ]
        ],
        colWidths=[page_width * 0.28, page_width * 0.20, page_width * 0.32, page_width * 0.20],
    )
    outcome_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), bg_color),
                ("BOX", (0, 0), (-1, -1), 0.75, fg_color),
                ("INNERGRID", (0, 0), (-1, -1), 0.25, BORDER),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ]
        )
    )
    elements.append(outcome_table)

    # --- 1. Document Metadata ---
    elements.append(Paragraph("1. Document Metadata", s_h2))
    meta = report.get("document_metadata", {})
    dims = (
        f"{meta['image_width']} × {meta['image_height']} px ({meta.get('image_mode', '')})"
        if meta.get("image_width")
        else (f"{meta['page_count']} page(s)" if meta.get("page_count") else "N/A")
    )
    meta_rows = [
        ["Filename", _safe(meta.get("filename") or report.get("filename")), "File Format", _safe(meta.get("extension"))],
        ["File Size", _format_bytes(int(meta.get("size_bytes", 0))), "Dimensions / Pages", dims],
        ["SHA-256 Digest", Paragraph(_safe(meta.get("sha256")), s_mono), "Content Type", _safe(meta.get("content_type"), "N/A")],
    ]
    meta_table = Table(
        meta_rows,
        colWidths=[page_width * 0.16, page_width * 0.44, page_width * 0.18, page_width * 0.22],
    )
    meta_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), BG_LIGHT),
                ("BACKGROUND", (2, 0), (2, -1), BG_LIGHT),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("TEXTCOLOR", (0, 0), (-1, -1), NAVY),
                ("GRID", (0, 0), (-1, -1), 0.35, BORDER),
                ("PADDING", (0, 0), (-1, -1), 5),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ]
        )
    )
    elements.append(meta_table)

    # --- 2. ML Model Predictions (Explicitly separated from deterministic checks) ---
    elements.append(Paragraph("2. Machine Learning Model Predictions", s_h2))
    forgery = report.get("forgery_analysis", {})
    expense = report.get("expense_analysis", {})
    anomaly = report.get("anomaly_analysis", {})

    ml_rows = [
        [Paragraph("<b>Module</b>", s_body), Paragraph("<b>Status</b>", s_body), Paragraph("<b>Prediction / Output</b>", s_body), Paragraph("<b>Confidence / Score</b>", s_body)],
        [
            "Forgery Detection (ResNet50 + ELA CNN)",
            _safe(forgery.get("status", "unavailable")).upper(),
            _safe(forgery.get("prediction_label") if forgery.get("status") == "completed" else forgery.get("reason")),
            f"{forgery['confidence'] * 100:.1f}% (P(tampered)={forgery['forgery_probability'] * 100:.1f}%)"
            if forgery.get("confidence") is not None
            else "Unavailable",
        ],
        [
            "Expense Categorizer (TF-IDF + XGBoost)",
            _safe(expense.get("status", "unavailable")).upper(),
            _safe(expense.get("category") if expense.get("status") == "completed" else expense.get("reason")),
            f"{expense['confidence'] * 100:.1f}%" if expense.get("confidence") is not None else "Unavailable",
        ],
        [
            "Transaction Anomaly Detector (Isolation Forest)",
            _safe(anomaly.get("status", "unavailable")).upper(),
            ("Flagged Anomalous" if anomaly.get("is_anomaly") else "Normal")
            if anomaly.get("status") == "completed"
            else _safe(anomaly.get("reason")),
            f"Score: {anomaly['anomaly_score']:.4f}" if anomaly.get("anomaly_score") is not None else "Unavailable",
        ],
    ]
    ml_table = Table(
        ml_rows,
        colWidths=[page_width * 0.28, page_width * 0.14, page_width * 0.36, page_width * 0.22],
    )
    ml_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), BG_LIGHT),
                ("GRID", (0, 0), (-1, -1), 0.35, BORDER),
                ("FONTSIZE", (0, 1), (-1, -1), 7.5),
                ("PADDING", (0, 0), (-1, -1), 5),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ]
        )
    )
    elements.append(ml_table)
    elements.append(Spacer(1, 3))
    elements.append(
        Paragraph(
            "Note: Modules marked UNAVAILABLE did not execute in this environment and contribute no fabricated score or verdict.",
            s_muted,
        )
    )

    # --- 3. Forensic ELA Evidence ---
    elements.append(Paragraph("3. Forensic Error Level Analysis (ELA)", s_h2))
    ela = report.get("ela_forensics", {})
    if ela.get("status") == "completed":
        stats = ela.get("statistics", {}) or {}
        regions = ela.get("suspicious_regions") or []
        ela_text = (
            f"<b>Method:</b> {_safe(ela.get('method'))} (JPEG quality={ela.get('quality')}, scale={ela.get('scale')}x)<br/>"
            f"<b>Mean Error Intensity:</b> {stats.get('mean_error_intensity', 'N/A')} &nbsp;|&nbsp; "
            f"<b>Std Dev:</b> {stats.get('std_error_intensity', 'N/A')} &nbsp;|&nbsp; "
            f"<b>95th Pct:</b> {stats.get('p95_error_intensity', 'N/A')} &nbsp;|&nbsp; "
            f"<b>High-Variance Ratio:</b> {(stats.get('high_variance_pixel_ratio', 0) * 100):.2f}%<br/>"
            f"<b>Flagged Grid Regions:</b> "
            + (
                ", ".join(f"{r['region_label']} (z={r['z_score']})" for r in regions)
                if regions
                else "None exceeded outlier threshold"
            )
        )
        elements.append(Paragraph(ela_text, s_body))
        elements.append(Spacer(1, 4))

        ela_b64 = ela.get("ela_image_base64")
        if ela_b64:
            try:
                img_bytes = base64.b64decode(ela_b64)
                img_buf = io.BytesIO(img_bytes)
                rl_img = RLImage(img_buf)
                max_w = page_width * 0.52
                max_h = 62 * mm
                scale_ratio = min(max_w / rl_img.imageWidth, max_h / rl_img.imageHeight, 1.0)
                rl_img.drawWidth = rl_img.imageWidth * scale_ratio
                rl_img.drawHeight = rl_img.imageHeight * scale_ratio
                elements.append(rl_img)
                elements.append(Spacer(1, 3))
            except Exception:
                pass
        elements.append(Paragraph(_safe(ela.get("disclaimer")), s_muted))
    else:
        elements.append(Paragraph(_safe(ela.get("reason"), "ELA not applicable for this file type."), s_muted))

    # --- 4. Extracted Information ---
    elements.append(Paragraph("4. Extracted Document Information", s_h2))
    ext_meta = report.get("extraction_metadata", {})
    inv = report.get("extracted_data", {})
    source_label = _safe(ext_meta.get("source"), "unavailable")
    conf_label = (
        f"{ext_meta['ocr_confidence'] * 100:.1f}%"
        if ext_meta.get("ocr_confidence") is not None
        else ("Deterministic text (N/A)" if ext_meta.get("is_deterministic_text") else "Unavailable")
    )
    elements.append(
        Paragraph(
            f"<b>Extraction Source:</b> {source_label} &nbsp;|&nbsp; "
            f"<b>Status:</b> {_safe(ext_meta.get('status')).upper()} &nbsp;|&nbsp; "
            f"<b>OCR Confidence:</b> {conf_label}",
            s_muted,
        )
    )
    elements.append(Spacer(1, 3))
    inv_rows = [
        ["Vendor / Entity", _safe(inv.get("vendor_name"), "Not extracted"), "Date", _safe(inv.get("date"), "Not extracted")],
        ["Document / Invoice #", _safe(inv.get("invoice_number"), "Not extracted"), "Currency", _safe(inv.get("currency"), "N/A")],
        ["Subtotal", _safe(inv.get("subtotal"), "Not extracted"), "Tax", _safe(inv.get("tax"), "Not extracted")],
        ["Total Amount", _safe(inv.get("total_amount"), "Not extracted"), "Line Items", str(len(inv.get("line_items") or []))],
    ]
    inv_table = Table(inv_rows, colWidths=[page_width * 0.19, page_width * 0.35, page_width * 0.16, page_width * 0.30])
    inv_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), BG_LIGHT),
                ("BACKGROUND", (2, 0), (2, -1), BG_LIGHT),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("GRID", (0, 0), (-1, -1), 0.35, BORDER),
                ("PADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    elements.append(inv_table)

    # --- 5. Deterministic Validation Checks ---
    elements.append(Paragraph("5. Deterministic Validation Checks", s_h2))
    checks = report.get("deterministic_checks") or []
    check_rows = [
        [Paragraph("<b>Check</b>", s_body), Paragraph("<b>Type</b>", s_body), Paragraph("<b>Result</b>", s_body), Paragraph("<b>Evidence / Details</b>", s_body)]
    ]
    row_styles: List[Any] = [
        ("BACKGROUND", (0, 0), (-1, 0), BG_LIGHT),
        ("GRID", (0, 0), (-1, -1), 0.35, BORDER),
        ("FONTSIZE", (0, 1), (-1, -1), 7.5),
        ("PADDING", (0, 0), (-1, -1), 4.5),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]
    for idx, chk in enumerate(checks, start=1):
        status_txt = str(chk.get("status", "unknown")).upper()
        c_fg, c_bg = _status_colors(status_txt)
        row_styles.append(("TEXTCOLOR", (2, idx), (2, idx), c_fg))
        row_styles.append(("BACKGROUND", (2, idx), (2, idx), c_bg))
        row_styles.append(("FONTNAME", (2, idx), (2, idx), "Helvetica-Bold"))
        check_rows.append(
            [
                Paragraph(_safe(chk.get("label")), s_body),
                _safe(str(chk.get("category", "")).replace("_", " ").title()),
                status_txt,
                Paragraph(_safe(chk.get("detail")), s_muted),
            ]
        )
    check_table = Table(
        check_rows,
        colWidths=[page_width * 0.25, page_width * 0.16, page_width * 0.14, page_width * 0.45],
    )
    check_table.setStyle(TableStyle(row_styles))
    elements.append(check_table)

    # --- 6. Recommendations & Findings ---
    elements.append(Paragraph("6. Summary Recommendations", s_h2))
    recs = report.get("recommendations") or []
    if recs:
        for rec in recs:
            elements.append(Paragraph(f"• {_safe(rec)}", s_body))
    else:
        elements.append(Paragraph("No additional recommendations.", s_muted))

    # --- Optional raw extracted text excerpt ---
    raw_text = (inv.get("raw_text") or "").strip()
    if include_raw_text and raw_text:
        elements.append(Paragraph("7. Extracted Text Excerpt", s_h2))
        excerpt = raw_text[:2500]
        if len(raw_text) > 2500:
            excerpt += "\n... [truncated for report readability]"
        elements.append(Paragraph(_safe(excerpt).replace("\n", "<br/>"), s_mono))

    # --- Footer ---
    elements.append(Spacer(1, 10))
    elements.append(HRFlowable(width="100%", thickness=0.5, color=BORDER))
    elements.append(Spacer(1, 4))
    elements.append(
        Paragraph(
            "Generated by DocuVerify from actual backend pipeline outputs. "
            "Deterministic validation rules, forensic ELA signals, and ML model predictions "
            "are reported separately to support transparent human audit.",
            s_muted,
        )
    )

    doc.build(elements)
    return buffer.getvalue()
