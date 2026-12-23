"""DocuVerify (DocuGuard AI) — Core Verification API Routes.

Preserves all original ``/api/v1/*`` endpoints and Pydantic response
contracts while fixing the runtime integration bugs discovered in the audit:
- Enforces upload file-size limits from ``configs/api_config.yaml``.
- Passes ``model_path`` to ``ForgeryPredictor`` and matches lowercase labels.
- Properly converts ``InvoiceParser``'s ``InvoiceData`` dataclass.
- Uses shared ``extract_document_text`` (pypdf for digital PDFs + existing OCR).
- Properly wires ``FeatureEngineer`` + ``load_model()`` for expense/anomaly ML.
- Persists ``/api/v1/full-analysis`` results to SQLite for Dashboard & History.
"""

import base64
import io
import logging
import tempfile
import time
from pathlib import Path
from typing import Tuple

import numpy as np
from fastapi import APIRouter, File, HTTPException, UploadFile
from PIL import Image

from src.api.schemas import (
    AnomalyResult,
    ExpenseAnalysisResult,
    ExpenseCategory,
    ForgeryResult,
    FullAnalysisReport,
    InvoiceData,
    LineItem,
)
from src.config import get_config
from src.services.document_pipeline import (
    SUPPORTED_EXTENSIONS,
    calculate_risk_assessment,
    extract_document_text,
    get_cached_forgery_predictor,
    get_model_paths,
    run_full_verification,
)
from src.services.history_store import HistoryStore

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1", tags=["DocuVerify Core"])


# ============================================================
# Helper Functions (shared across routes)
# ============================================================

def _validate_file_content(content: bytes, suffix: str) -> None:
    """Verify uploaded bytes genuinely match their declared file format."""
    if suffix == ".pdf":
        head = content[:1024].lstrip()
        if not head.startswith(b"%PDF-"):
            raise HTTPException(
                status_code=400,
                detail="Invalid PDF file: missing PDF header signature.",
            )
        return
    # Image formats: verify decodability using Pillow
    try:
        with Image.open(io.BytesIO(content)) as img:
            img.verify()
    except Exception:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid or corrupted image file for extension '{suffix}'.",
        )


async def save_upload_to_temp(file: UploadFile) -> Tuple[str, bytes, str]:
    """Validate extension, size (streamed), and magic bytes, then save to temp.

    Returns:
        Tuple of ``(temp_path, file_bytes, original_filename)``.
    """
    config = get_config()
    api_cfg = config.get("api", {})
    allowed = {
        ext.lower()
        for ext in api_cfg.get("allowed_extensions", list(SUPPORTED_EXTENSIONS))
    }
    max_mb = int(api_cfg.get("max_upload_size_mb", 10))
    max_bytes = max_mb * 1024 * 1024

    original_name = Path(file.filename or "upload.jpg").name
    suffix = Path(original_name).suffix.lower()

    if suffix not in allowed:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: '{suffix or 'unknown'}'. Allowed: {sorted(allowed)}",
        )

    # Streamed bounded read prevents unbounded memory allocation on huge uploads
    chunks = []
    total_read = 0
    chunk_size = 64 * 1024
    while True:
        chunk = await file.read(chunk_size)
        if not chunk:
            break
        total_read += len(chunk)
        if total_read > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"File exceeds maximum allowed size of {max_mb} MB.",
            )
        chunks.append(chunk)

    content = b"".join(chunks)
    if len(content) == 0:
        raise HTTPException(status_code=400, detail="Empty file uploaded.")

    _validate_file_content(content, suffix)

    temp_file = tempfile.NamedTemporaryFile(
        delete=False, suffix=suffix, prefix="docuverify_"
    )
    temp_file.write(content)
    temp_file.close()

    logger.info("Saved upload to temp: %s (%d bytes)", temp_file.name, len(content))
    return temp_file.name, content, original_name


def _image_to_base64(image: np.ndarray) -> str:
    pil_img = Image.fromarray(image)
    buffer = io.BytesIO()
    pil_img.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def _calculate_risk(
    forgery_prob: float,
    is_anomaly: bool,
    anomaly_score: float,
) -> tuple:
    """Backward-compatible risk helper using the fixed IsolationForest logic."""
    _, risk_level, risk_score = calculate_risk_assessment(
        forgery_ran=True,
        forgery_is_forged=forgery_prob >= 0.5,
        forgery_prob=forgery_prob,
        anomaly_ran=True,
        is_anomaly=is_anomaly,
        anomaly_score=anomaly_score,
        deterministic_checks=[],
    )
    return risk_level, float(risk_score or 0.0)


def _to_invoice_schema(invoice_dict: dict) -> InvoiceData:
    line_items = [
        LineItem(
            description=item.get("description", ""),
            quantity=item.get("quantity"),
            unit_price=item.get("unit_price"),
            total_price=item.get("total_price"),
        )
        for item in (invoice_dict.get("line_items") or [])
    ]
    return InvoiceData(
        vendor_name=invoice_dict.get("vendor_name"),
        date=invoice_dict.get("date"),
        invoice_number=invoice_dict.get("invoice_number"),
        line_items=line_items,
        subtotal=invoice_dict.get("subtotal"),
        tax=invoice_dict.get("tax"),
        total_amount=invoice_dict.get("total_amount"),
        currency=invoice_dict.get("currency"),
        raw_text=invoice_dict.get("raw_text") or "",
        ocr_confidence=float(invoice_dict.get("ocr_confidence") or 0.0),
        processing_time_ms=float(invoice_dict.get("processing_time_ms") or 0.0),
    )


# ============================================================
# Endpoint 1: Forgery Detection
# ============================================================

@router.post(
    "/detect-forgery",
    response_model=ForgeryResult,
    summary="Detect document forgery",
    description=(
        "Upload a document image to check for signs of tampering or forgery. "
        "Uses Error Level Analysis (ELA) + ResNet50 CNN for detection. "
        "Returns a Grad-CAM heatmap showing WHERE tampering was detected."
    ),
)
async def detect_forgery(
    file: UploadFile = File(..., description="Document image to analyze"),
):
    start_time = time.time()
    temp_path, _, _ = await save_upload_to_temp(file)

    try:
        model_path = get_model_paths()["forgery_detector"]
        if model_path is None:
            raise HTTPException(
                status_code=503,
                detail=(
                    "Forgery detection model not loaded. "
                    "Place trained weights at models/forgery_detector_best.pth. "
                    "See models/README.md for instructions."
                ),
            )

        predictor = get_cached_forgery_predictor(model_path)
        result = predictor.predict_with_explanation(temp_path)
        processing_time = (time.time() - start_time) * 1000

        raw_label = str(result.get("label", "")).lower()
        is_forged = raw_label == "tampered"
        pred_prob = float(result.get("probability", 0.0))
        forgery_prob = float(
            result.get("forgery_probability", pred_prob if is_forged else round(1.0 - pred_prob, 4))
        )

        heatmap_b64 = None
        if result.get("heatmap") is not None:
            heatmap_b64 = _image_to_base64(result["heatmap"])

        return ForgeryResult(
            is_forged=is_forged,
            confidence=float(result.get("confidence", pred_prob)),
            forgery_probability=forgery_prob,
            prediction_label="Tampered" if is_forged else "Authentic",
            heatmap_base64=heatmap_b64,
            processing_time_ms=processing_time,
        )

    except HTTPException:
        raise
    except (ImportError, ModuleNotFoundError) as exc:
        logger.error("Forgery detection dependencies missing: %s", exc)
        raise HTTPException(
            status_code=503,
            detail=f"Optional forgery detection dependency missing: {exc}",
        )
    except FileNotFoundError as exc:
        logger.error("Model not found: %s", exc)
        raise HTTPException(status_code=503, detail=str(exc))
    except Exception as exc:
        logger.error("Forgery detection failed: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=str(exc))
    finally:
        Path(temp_path).unlink(missing_ok=True)


# ============================================================
# Endpoint 2: Invoice / Document Text Extraction
# ============================================================

@router.post(
    "/extract-invoice",
    response_model=InvoiceData,
    summary="Extract invoice data via OCR or PDF text layer",
    description=(
        "Upload an invoice, receipt, or PDF. Extracts structured fields: "
        "vendor name, date, line items, totals, tax, etc. Uses pypdf for "
        "digital PDFs and PaddleOCR/Tesseract for images and scanned PDFs."
    ),
)
async def extract_invoice(
    file: UploadFile = File(..., description="Invoice/receipt image or PDF"),
):
    temp_path, _, _ = await save_upload_to_temp(file)

    try:
        store = HistoryStore()
        prefs = store.get_preferences()
        extraction = extract_document_text(
            Path(temp_path),
            ocr_confidence_threshold=float(prefs.get("ocr_confidence_threshold", 0.5)),
        )
        if extraction["status"] == "unavailable":
            raise HTTPException(
                status_code=503,
                detail=extraction.get("reason")
                or "OCR engine unavailable in this environment.",
            )
        return _to_invoice_schema(extraction["invoice_dict"])
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Invoice extraction failed: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=str(exc))
    finally:
        Path(temp_path).unlink(missing_ok=True)


# ============================================================
# Endpoint 3: Expense Analysis
# ============================================================

@router.post(
    "/analyze-expense",
    response_model=ExpenseAnalysisResult,
    summary="Analyze expense from invoice",
    description=(
        "Upload an invoice image or PDF for expense analysis: "
        "text extraction -> expense categorization -> anomaly detection."
    ),
)
async def analyze_expense(
    file: UploadFile = File(..., description="Invoice/receipt image or PDF"),
):
    start_time = time.time()
    temp_path, _, _ = await save_upload_to_temp(file)

    try:
        store = HistoryStore()
        prefs = store.get_preferences()
        extraction = extract_document_text(
            Path(temp_path),
            ocr_confidence_threshold=float(prefs.get("ocr_confidence_threshold", 0.5)),
        )
        if extraction["status"] == "unavailable":
            raise HTTPException(
                status_code=503,
                detail=extraction.get("reason") or "OCR engine unavailable.",
            )

        invoice_dict = extraction["invoice_dict"]
        model_paths = get_model_paths()

        cat_label = "UNAVAILABLE"
        cat_conf = 0.0
        if model_paths["expense_categorizer"] is not None:
            from src.expense_analysis.categorizer import ExpenseCategorizer
            from src.expense_analysis.feature_engineer import FeatureEngineer

            fe = FeatureEngineer(tfidf_model_path=model_paths["tfidf_vectorizer"])
            if model_paths["tfidf_vectorizer"] is not None:
                fe.load_tfidf(model_paths["tfidf_vectorizer"])
            vec = fe.build_feature_vector(
                {
                    "description": invoice_dict.get("raw_text", ""),
                    "amount": invoice_dict.get("total_amount") or 0.0,
                    "date": invoice_dict.get("date") or "",
                    "vendor_name": invoice_dict.get("vendor_name") or "",
                }
            )
            categorizer = ExpenseCategorizer()
            categorizer.load_model(model_paths["expense_categorizer"])
            cat_label, cat_conf = categorizer.predict(vec)

        anomaly_result = {
            "is_anomaly": False,
            "anomaly_score": 0.0,
            "reasons": ["Anomaly detector model not loaded — no ML anomaly scoring performed."],
        }
        if (
            model_paths["anomaly_detector"] is not None
            and invoice_dict.get("total_amount") is not None
        ):
            from src.expense_analysis.anomaly_detector import AnomalyDetector

            detector = AnomalyDetector()
            detector.load_model(str(model_paths["anomaly_detector"].parent))
            anomaly_result = detector.predict(
                np.array([[float(invoice_dict["total_amount"])]])
            )

        processing_time = (time.time() - start_time) * 1000

        return ExpenseAnalysisResult(
            invoice_data=_to_invoice_schema(invoice_dict),
            category=ExpenseCategory(
                category=cat_label,
                confidence=float(cat_conf),
                all_probabilities={},
            ),
            anomaly=AnomalyResult(
                is_anomaly=bool(anomaly_result.get("is_anomaly", False)),
                anomaly_score=float(anomaly_result.get("anomaly_score", 0.0)),
                reasons=list(anomaly_result.get("reasons", [])),
            ),
            processing_time_ms=processing_time,
        )
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Expense analysis failed: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=str(exc))
    finally:
        Path(temp_path).unlink(missing_ok=True)


# ============================================================
# Endpoint 4: Full Analysis (All Modules Combined + Persisted)
# ============================================================

@router.post(
    "/full-analysis",
    response_model=FullAnalysisReport,
    summary="Complete document verification & explainable analysis",
    description=(
        "Runs the complete verification pipeline: ELA forensics, forgery CNN "
        "(when loaded), OCR/PDF text extraction, deterministic rule checks, and "
        "expense/anomaly ML (when loaded). Persists the real report to SQLite."
    ),
)
async def full_analysis(
    file: UploadFile = File(..., description="Document image or PDF to analyze"),
):
    temp_path, content, original_name = await save_upload_to_temp(file)

    try:
        store = HistoryStore()
        prefs = store.get_preferences()

        report = run_full_verification(
            file_path=Path(temp_path),
            original_filename=original_name,
            file_bytes=content,
            content_type=file.content_type,
            preferences=prefs,
        )

        if prefs.get("auto_save_history", True):
            report = store.save_verification(report)

        fa = report["forgery_analysis"]
        ea = report["expense_analysis"]
        aa = report["anomaly_analysis"]

        return FullAnalysisReport(
            id=report.get("id"),
            filename=report["filename"],
            timestamp=report["timestamp"],
            outcome=report["outcome"],
            risk_score_available=bool(report.get("risk_score_available")),
            forgery=ForgeryResult(
                is_forged=bool(fa["is_forged"]) if fa.get("is_forged") is not None else False,
                confidence=float(fa["confidence"]) if fa.get("confidence") is not None else 0.0,
                forgery_probability=(
                    float(fa["forgery_probability"])
                    if fa.get("forgery_probability") is not None
                    else 0.0
                ),
                prediction_label=str(fa.get("prediction_label", "Unavailable")),
                heatmap_base64=fa.get("heatmap_base64"),
                processing_time_ms=float(fa.get("processing_time_ms") or 0.0),
            ),
            invoice=_to_invoice_schema(report["extracted_data"]),
            expense=ExpenseCategory(
                category=str(ea.get("category") or "UNAVAILABLE"),
                confidence=float(ea["confidence"]) if ea.get("confidence") is not None else 0.0,
                all_probabilities=ea.get("all_probabilities") or {},
            ),
            anomaly=AnomalyResult(
                is_anomaly=bool(aa["is_anomaly"]) if aa.get("is_anomaly") is not None else False,
                anomaly_score=float(aa["anomaly_score"]) if aa.get("anomaly_score") is not None else 0.0,
                reasons=list(aa.get("reasons") or []),
            ),
            risk_level=report["risk_level"],
            risk_score=float(report["risk_score"]) if report.get("risk_score") is not None else 0.0,
            recommendations=report["recommendations"],
            total_processing_time_ms=float(report["total_processing_time_ms"]),
            explainable_report=report,
        )
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Full analysis failed: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=str(exc))
    finally:
        Path(temp_path).unlink(missing_ok=True)
