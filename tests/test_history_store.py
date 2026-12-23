"""Tests for HistoryStore SQLite persistence."""

from src.services.history_store import HistoryStore


def _sample_report(filename="inv.pdf", outcome="INCONCLUSIVE", risk_level="INCONCLUSIVE", vendor="ACME"):
    return {
        "filename": filename,
        "outcome": outcome,
        "risk_level": risk_level,
        "risk_score": None,
        "total_processing_time_ms": 42.5,
        "document_metadata": {
            "extension": ".pdf",
            "size_bytes": 1234,
            "sha256": "abc123def456",
            "content_type": "application/pdf",
        },
        "forgery_analysis": {"status": "unavailable"},
        "extraction_metadata": {"source": "pypdf"},
        "extracted_data": {"vendor_name": vendor, "total_amount": 100.0, "currency": "$"},
    }


def test_crud_and_dashboard_stats(tmp_path):
    store = HistoryStore(db_path=tmp_path / "dv.db")
    r1 = store.save_verification(_sample_report("a.pdf", "VERIFIED", "LOW", "Acme"))
    r2 = store.save_verification(_sample_report("b.pdf", "SUSPICIOUS", "HIGH", "Beta"))
    assert r1["id"] != r2["id"]

    assert store.get_verification(r1["id"])["filename"] == "a.pdf"
    listed = store.list_verifications(search="Beta")
    assert listed["total"] == 1
    assert listed["items"][0]["id"] == r2["id"]

    stats = store.get_dashboard_stats()
    assert stats["total_documents"] == 2
    assert stats["verified_documents"] == 1
    assert stats["suspicious_documents"] == 1

    assert store.delete_verification(r1["id"]) is True
    assert store.get_verification(r1["id"]) is None
    assert store.delete_verification("nonexistent") is False


def test_preferences_persistence(tmp_path):
    store = HistoryStore(db_path=tmp_path / "dv.db")
    defaults = store.get_preferences()
    assert defaults["ela_quality"] == 90

    updated = store.update_preferences({"ela_quality": 75, "unknown_key": "ignored"})
    assert updated["ela_quality"] == 75
    assert "unknown_key" not in updated
