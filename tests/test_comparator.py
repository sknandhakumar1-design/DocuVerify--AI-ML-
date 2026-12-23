"""Tests for Document Comparison & Consistency Check service."""

import io
from pathlib import Path

from reportlab.pdfgen import canvas

from src.services.document_comparator import compare_documents


def _write_pdf(path: Path, lines):
    buf = io.BytesIO()
    c = canvas.Canvas(buf)
    y = 780
    for line in lines:
        c.drawString(50, y, line)
        y -= 18
    c.save()
    path.write_bytes(buf.getvalue())


def test_consistent_documents(tmp_path):
    a = tmp_path / "po.pdf"
    b = tmp_path / "inv.pdf"
    lines = [
        "NORTHSTAR SYSTEMS",
        "Name: Alex Morgan",
        "ID Number: TAX-123456",
        "Invoice No: INV-2025-88",
        "Date: 2025-04-10",
        "Address: 221B Baker Street London",
        "Email: billing@northstar.example",
        "Total: $1,250.00",
    ]
    _write_pdf(a, lines)
    _write_pdf(b, lines)

    res = compare_documents(a, "po.pdf", b, "inv.pdf")
    assert res["overall_status"] == "CONSISTENT"
    assert res["summary"]["mismatched"] == 0
    assert res["summary"]["match_percentage"] == 100.0


def test_mismatched_documents(tmp_path):
    a = tmp_path / "id.pdf"
    b = tmp_path / "app.pdf"
    _write_pdf(a, [
        "NATIONAL REGISTRY",
        "Name: Sarah Connor",
        "ID Number: AB-100200",
        "Date: 2025-01-10",
        "Total: $100.00",
    ])
    _write_pdf(b, [
        "APPLICATION FORM",
        "Name: Sarah Connor",
        "ID Number: ZZ-999888",
        "Date: 2025-02-20",
        "Total: $100.00",
    ])

    res = compare_documents(a, "id.pdf", b, "app.pdf")
    assert res["overall_status"] == "DISCREPANCIES_FOUND"
    fields = {f["field_key"]: f for f in res["field_comparisons"]}
    assert fields["name"]["status"] == "matched"
    assert fields["id_number"]["status"] == "mismatched"
    assert fields["date"]["status"] == "mismatched"
