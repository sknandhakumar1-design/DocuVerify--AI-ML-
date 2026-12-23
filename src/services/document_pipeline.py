"""DocuVerify — Unified Document Verification Pipeline & Runtime Diagnostics.

Orchestrates the existing DocuGuard-AI ML/OCR/ELA modules cleanly:
- Preserves original module algorithms without rewriting them.
- Uses lazy imports so missing optional packages (cv2, torchvision,
  paddleocr, pytesseract, pdf2image) degrade gracefully.
- Clearly distinguishes ML model predictions, ELA forensic signals,
  and deterministic rule-based validation checks.
- Never invents confidence scores or fake verification outcomes.
"""

from __future__ import annotations

import base64
import hashlib
import importlib.util
import io
import json
import logging
import re
import shutil
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from src.config import MODELS_DIR, get_config
from src.forgery_detection.ela import generate_ela
from src.ocr.parser import InvoiceData, InvoiceParser
from src.services.pdf_utils import (
    INSTALL_HINT as PDF_RASTERIZER_INSTALL_HINT,
    detect_pdf_rasterizer,
    rasterize_pdf_pages,
)

logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".pdf"}


# ---------------------------------------------------------------------------
# Runtime capability detection
# ---------------------------------------------------------------------------

def _module_available(module_name: str) -> bool:
    return importlib.util.find_spec(module_name) is not None


def _resolve_model_file(*candidates: Path) -> Optional[Path]:
    for path in candidates:
        if path.exists():
            return path
    return None


def get_model_paths() -> Dict[str, Optional[Path]]:
    """Locate trained model artifacts across both legacy and subdirectory layouts."""
    return {
        "forgery_detector": _resolve_model_file(
            MODELS_DIR / "forgery_detector_best.pth",
            MODELS_DIR / "best_model.pth",
        ),
        "expense_categorizer": _resolve_model_file(
            MODELS_DIR / "expense_categorizer.joblib",
            MODELS_DIR / "categorizer" / "xgboost_categorizer.joblib",
            MODELS_DIR / "categorizer" / "random_forest_categorizer.joblib",
            MODELS_DIR / "categorizer" / "logistic_regression_categorizer.joblib",
            MODELS_DIR / "categorizer" / "expense_categorizer.joblib",
        ),
        "tfidf_vectorizer": _resolve_model_file(
            MODELS_DIR / "tfidf_vectorizer.joblib",
            MODELS_DIR / "categorizer" / "tfidf_vectorizer.joblib",
        ),
        "anomaly_detector": _resolve_model_file(
            MODELS_DIR / "anomaly_detector.joblib",
            MODELS_DIR / "anomaly_detector" / "anomaly_detector.joblib",
        ),
        "anomaly_scaler": _resolve_model_file(
            MODELS_DIR / "anomaly_scaler.joblib",
            MODELS_DIR / "anomaly_detector" / "anomaly_scaler.joblib",
        ),
    }


# ---------------------------------------------------------------------------
# Cached ForgeryPredictor singleton (keyed by resolved path + mtime)
# ---------------------------------------------------------------------------

_predictor_lock = threading.Lock()
_cached_predictor: Any = None
_cached_predictor_key: Optional[Tuple[str, float]] = None


def get_cached_forgery_predictor(model_path: Path) -> Any:
    """Return a thread-safe cached ``ForgeryPredictor`` reloaded only if the file changes."""
    global _cached_predictor, _cached_predictor_key
    resolved = model_path.resolve()
    mtime = resolved.stat().st_mtime
    key = (str(resolved), mtime)

    with _predictor_lock:
        if _cached_predictor is not None and _cached_predictor_key == key:
            return _cached_predictor

        if _cached_predictor is not None and hasattr(_cached_predictor, "close"):
            try:
                _cached_predictor.close()
            except Exception:
                pass

        from src.forgery_detection.predict import ForgeryPredictor

        _cached_predictor = ForgeryPredictor(model_path=resolved)
        _cached_predictor_key = key
        logger.info("Loaded & cached ForgeryPredictor from %s", resolved.name)
        return _cached_predictor


def clear_cached_forgery_predictor() -> None:
    """Release cached predictor and its Grad-CAM hooks."""
    global _cached_predictor, _cached_predictor_key
    with _predictor_lock:
        if _cached_predictor is not None and hasattr(_cached_predictor, "close"):
            try:
                _cached_predictor.close()
            except Exception:
                pass
        _cached_predictor = None
        _cached_predictor_key = None


def _load_evaluation_summary() -> Optional[Dict[str, Any]]:
    """Load real held-out evaluation metadata if models/evaluation_report.json exists."""
    report_path = MODELS_DIR / "evaluation_report.json"
    if not report_path.is_file():
        return None
    try:
        data = json.loads(report_path.read_text(encoding="utf-8"))
        # Never surface a synthetic smoke test report as real model metrics
        if data.get("synthetic_smoke_test"):
            return None
        return data
    except Exception as exc:
        logger.warning("Could not read evaluation_report.json: %s", exc)
        return None


def get_runtime_capabilities() -> Dict[str, Any]:
    """Return honest, live capability flags for this runtime environment."""
    config = get_config()
    api_cfg = config.get("api", {})
    model_paths = get_model_paths()

    has_cv2 = _module_available("cv2")
    has_torch = _module_available("torch")
    has_torchvision = _module_available("torchvision")
    has_paddle = _module_available("paddleocr")
    has_pytesseract = _module_available("pytesseract")
    has_tesseract_bin = shutil.which("tesseract") is not None
    has_pdf2image = _module_available("pdf2image")
    has_poppler = shutil.which("pdftoppm") is not None
    pdf_rasterizer = detect_pdf_rasterizer()
    has_pypdf = _module_available("pypdf")
    has_reportlab = _module_available("reportlab")
    has_rapidfuzz = _module_available("rapidfuzz")
    has_pillow = _module_available("PIL")
    has_sklearn = _module_available("sklearn")
    has_xgboost = _module_available("xgboost")

    forgery_ready = bool(
        model_paths["forgery_detector"] is not None
        and has_torch
        and has_torchvision
    )
    ocr_engine = (
        "paddleocr"
        if has_paddle and has_cv2
        else "tesseract"
        if has_pytesseract and has_tesseract_bin and has_cv2
        else None
    )
    expense_ready = bool(model_paths["expense_categorizer"] is not None and has_sklearn)
    anomaly_ready = bool(model_paths["anomaly_detector"] is not None and has_sklearn)

    return {
        "models_loaded": {
            "forgery_detector": model_paths["forgery_detector"] is not None,
            "expense_categorizer": model_paths["expense_categorizer"] is not None,
            "anomaly_detector": model_paths["anomaly_detector"] is not None,
        },
        "models_ready": {
            "forgery_detector": forgery_ready,
            "expense_categorizer": expense_ready,
            "anomaly_detector": anomaly_ready,
        },
        "engines": {
            "ela_forensics": has_pillow,
            "pdf_text_extraction": has_pypdf,
            "pdf_rasterizer": pdf_rasterizer,
            "image_ocr": ocr_engine,
            "scanned_pdf_ocr": bool(ocr_engine and pdf_rasterizer),
            "pdf_report_export": has_reportlab,
            "fuzzy_comparison": has_rapidfuzz,
        },
        "packages": {
            "torch": has_torch,
            "torchvision": has_torchvision,
            "opencv": has_cv2,
            "pypdfium2": _module_available("pypdfium2"),
            "pymupdf": _module_available("fitz"),
            "paddleocr": has_paddle,
            "pytesseract": has_pytesseract,
            "tesseract_binary": has_tesseract_bin,
            "pdf2image": has_pdf2image,
            "poppler": has_poppler,
            "pypdf": has_pypdf,
            "reportlab": has_reportlab,
            "rapidfuzz": has_rapidfuzz,
            "pillow": has_pillow,
            "scikit_learn": has_sklearn,
            "xgboost": has_xgboost,
        },
        "upload_limits": {
            "max_upload_size_mb": int(api_cfg.get("max_upload_size_mb", 10)),
            "allowed_extensions": list(
                api_cfg.get(
                    "allowed_extensions",
                    [".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".pdf"],
                )
            ),
        },
        "forgery_model_evaluation": _load_evaluation_summary(),
    }


# ---------------------------------------------------------------------------
# Serialization helpers
# ---------------------------------------------------------------------------

def invoice_dataclass_to_dict(
    invoice: InvoiceData,
    ocr_confidence: Optional[float] = None,
    processing_time_ms: float = 0.0,
) -> Dict[str, Any]:
    """Convert ``src.ocr.parser.InvoiceData`` dataclass to API-compatible dict."""
    date_str: Optional[str] = None
    if isinstance(invoice.date, datetime):
        date_str = invoice.date.strftime("%Y-%m-%d")
    elif isinstance(invoice.date, str):
        date_str = invoice.date

    line_items = [
        {
            "description": item.description,
            "quantity": item.quantity,
            "unit_price": item.unit_price,
            "total_price": item.amount,
        }
        for item in (invoice.line_items or [])
    ]

    return {
        "vendor_name": invoice.vendor_name,
        "date": date_str,
        "invoice_number": invoice.invoice_number,
        "line_items": line_items,
        "subtotal": invoice.subtotal,
        "tax": invoice.tax,
        "total_amount": invoice.total_amount,
        "currency": invoice.currency,
        "raw_text": invoice.raw_text or "",
        "ocr_confidence": round(float(ocr_confidence), 4) if ocr_confidence is not None else 0.0,
        "processing_time_ms": round(float(processing_time_ms), 2),
    }


def _array_to_base64_png(image_array: np.ndarray) -> str:
    pil_img = Image.fromarray(image_array)
    buffer = io.BytesIO()
    pil_img.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def _safe_filename(filename: Optional[str]) -> str:
    raw = Path(filename or "document.jpg").name
    cleaned = re.sub(r"[^A-Za-z0-9._ -]", "_", raw).strip()
    return cleaned or "document.jpg"


# ---------------------------------------------------------------------------
# Forensic ELA analysis (real Pillow/NumPy computation)
# ---------------------------------------------------------------------------

def compute_ela_forensics(
    file_path: Path,
    quality: int = 90,
    scale: int = 10,
    include_image: bool = True,
) -> Dict[str, Any]:
    """Compute genuine Error Level Analysis metrics and optional heatmap PNG.

    Explicitly reports forensic signal statistics — NOT a CNN forgery verdict.
    """
    ext = file_path.suffix.lower()
    if ext not in IMAGE_EXTENSIONS:
        return {
            "status": "not_applicable",
            "reason": "Error Level Analysis applies to raster image files (JPG, PNG, BMP, TIFF).",
            "quality": quality,
            "scale": scale,
            "statistics": None,
            "suspicious_regions": [],
            "ela_image_base64": None,
        }

    try:
        ela_array = generate_ela(file_path, quality=quality, scale=scale)
        # Compute grayscale intensity magnitude for error distribution
        gray = ela_array.mean(axis=2)
        mean_err = float(gray.mean())
        std_err = float(gray.std())
        max_err = float(gray.max())
        p95_err = float(np.percentile(gray, 95))
        high_ratio = float(np.mean(gray > max(mean_err + 2.5 * std_err, 40.0)))

        # Divide into a 4x4 grid to detect localized compression anomalies
        h, w = gray.shape
        cell_h = max(h // 4, 1)
        cell_w = max(w // 4, 1)
        cell_stats: List[Dict[str, Any]] = []
        cell_means: List[float] = []

        for row in range(4):
            for col in range(4):
                y0 = row * cell_h
                y1 = h if row == 3 else (row + 1) * cell_h
                x0 = col * cell_w
                x1 = w if col == 3 else (col + 1) * cell_w
                patch = gray[y0:y1, x0:x1]
                c_mean = float(patch.mean())
                c_std = float(patch.std())
                cell_means.append(c_mean)
                cell_stats.append(
                    {
                        "grid_row": row + 1,
                        "grid_col": col + 1,
                        "region_label": f"R{row + 1}C{col + 1}",
                        "bbox_normalized": [
                            round(x0 / w, 3),
                            round(y0 / h, 3),
                            round(x1 / w, 3),
                            round(y1 / h, 3),
                        ],
                        "mean_intensity": round(c_mean, 2),
                        "std_intensity": round(c_std, 2),
                    }
                )

        grid_mean = float(np.mean(cell_means))
        grid_std = float(np.std(cell_means))
        threshold = max(grid_mean + 1.8 * grid_std, grid_mean + 12.0)

        suspicious_regions = []
        for cell in cell_stats:
            if grid_std > 0 and cell["mean_intensity"] > threshold:
                z_score = (cell["mean_intensity"] - grid_mean) / grid_std
                suspicious_regions.append(
                    {
                        **cell,
                        "z_score": round(float(z_score), 2),
                        "note": (
                            f"Compression error intensity ({cell['mean_intensity']:.1f}) "
                            f"is elevated vs image grid average ({grid_mean:.1f})."
                        ),
                    }
                )
        suspicious_regions.sort(key=lambda r: r["z_score"], reverse=True)

        # Downscale preview image if huge so JSON/PDF payloads stay fast
        ela_b64: Optional[str] = None
        if include_image:
            preview = Image.fromarray(ela_array)
            if max(preview.size) > 960:
                preview.thumbnail((960, 960))
            buf = io.BytesIO()
            preview.save(buf, format="PNG")
            ela_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

        return {
            "status": "completed",
            "method": "JPEG Error Level Analysis (Pillow + NumPy)",
            "disclaimer": (
                "ELA measures JPEG re-compression variance. Elevated variance can "
                "indicate editing, high-contrast text, or resaving — it is a forensic "
                "indicator, not a standalone proof of forgery."
            ),
            "quality": quality,
            "scale": scale,
            "statistics": {
                "mean_error_intensity": round(mean_err, 2),
                "std_error_intensity": round(std_err, 2),
                "max_error_intensity": round(max_err, 2),
                "p95_error_intensity": round(p95_err, 2),
                "high_variance_pixel_ratio": round(high_ratio, 4),
                "grid_mean_intensity": round(grid_mean, 2),
                "grid_std_intensity": round(grid_std, 2),
            },
            "suspicious_regions": suspicious_regions[:6],
            "ela_image_base64": ela_b64,
        }
    except Exception as exc:
        logger.warning("ELA forensics failed for %s: %s", file_path.name, exc)
        return {
            "status": "error",
            "reason": str(exc),
            "quality": quality,
            "scale": scale,
            "statistics": None,
            "suspicious_regions": [],
            "ela_image_base64": None,
        }


# ---------------------------------------------------------------------------
# Text extraction (pypdf for digital PDFs + existing OCRExtractor for images)
# ---------------------------------------------------------------------------

def extract_document_text(
    file_path: Path,
    ocr_confidence_threshold: float = 0.5,
) -> Dict[str, Any]:
    """Extract text & structured invoice fields reusing existing OCR/Parser modules.

    Returns dict with:
        status: 'completed' | 'unavailable' | 'empty' | 'error'
        source: 'pypdf' | 'paddleocr' | 'tesseract' | 'unavailable'
        raw_text: str
        ocr_confidence: Optional[float] (None for deterministic pypdf extraction)
        invoice: InvoiceData (dataclass)
        invoice_dict: dict (API schema compatible)
        page_count: Optional[int]
        reason: Optional[str]
        processing_time_ms: float
    """
    t0 = time.time()
    ext = file_path.suffix.lower()
    parser = InvoiceParser()

    # Path A: PDF — try deterministic embedded text extraction via pypdf first
    if ext == ".pdf":
        if _module_available("pypdf"):
            try:
                from pypdf import PdfReader

                reader = PdfReader(str(file_path))
                page_texts = [(page.extract_text() or "").strip() for page in reader.pages]
                raw_text = "\n\n".join(t for t in page_texts if t)
                if raw_text.strip():
                    invoice = parser.parse_text(raw_text)
                    ms = (time.time() - t0) * 1000
                    return {
                        "status": "completed",
                        "source": "pypdf",
                        "is_deterministic_text": True,
                        "raw_text": raw_text,
                        "ocr_confidence": None,
                        "page_count": len(reader.pages),
                        "invoice": invoice,
                        "invoice_dict": invoice_dataclass_to_dict(
                            invoice, ocr_confidence=None, processing_time_ms=ms
                        ),
                        "reason": None,
                        "processing_time_ms": round(ms, 2),
                    }
                # Scanned PDF without embedded text — fall through to OCR if available
                pdf_empty_note = (
                    f"PDF contains {len(reader.pages)} page(s) with no embedded text layer."
                )
            except Exception as exc:
                logger.warning("pypdf extraction failed for %s: %s", file_path.name, exc)
                pdf_empty_note = f"PDF text extraction error: {exc}"
        else:
            pdf_empty_note = "pypdf is not installed."

        # Fallback: existing OCRExtractor.extract_from_pdf (requires cv2 + OCR + pdf2image + poppler)
        try:
            from src.ocr.extractor import OCRExtractor

            extractor = OCRExtractor(confidence_threshold=ocr_confidence_threshold)
            pages = extractor.extract_from_pdf(file_path)
            flat_results = [item for page in pages for item in page]
            if not flat_results:
                ms = (time.time() - t0) * 1000
                return {
                    "status": "empty",
                    "source": extractor.engine,
                    "is_deterministic_text": False,
                    "raw_text": "",
                    "ocr_confidence": None,
                    "page_count": len(pages),
                    "invoice": InvoiceData(),
                    "invoice_dict": invoice_dataclass_to_dict(
                        InvoiceData(), ocr_confidence=None, processing_time_ms=ms
                    ),
                    "reason": "No readable text found in scanned PDF.",
                    "processing_time_ms": round(ms, 2),
                }
            invoice = parser.parse(flat_results)
            avg_conf = float(np.mean([r.confidence for r in flat_results]))
            ms = (time.time() - t0) * 1000
            return {
                "status": "completed",
                "source": extractor.engine,
                "is_deterministic_text": False,
                "raw_text": invoice.raw_text,
                "ocr_confidence": round(avg_conf, 4),
                "page_count": len(pages),
                "invoice": invoice,
                "invoice_dict": invoice_dataclass_to_dict(
                    invoice, ocr_confidence=avg_conf, processing_time_ms=ms
                ),
                "reason": None,
                "processing_time_ms": round(ms, 2),
            }
        except Exception as exc:
            ms = (time.time() - t0) * 1000
            return {
                "status": "unavailable",
                "source": "unavailable",
                "is_deterministic_text": False,
                "raw_text": "",
                "ocr_confidence": None,
                "page_count": None,
                "invoice": InvoiceData(),
                "invoice_dict": invoice_dataclass_to_dict(
                    InvoiceData(), ocr_confidence=None, processing_time_ms=ms
                ),
                "reason": f"{pdf_empty_note} Scanned PDF OCR is unavailable ({exc}).",
                "processing_time_ms": round(ms, 2),
            }

    # Path B: Raster image — use existing ImagePreprocessor + OCRExtractor
    try:
        from src.ocr.extractor import OCRExtractor
        from src.ocr.preprocessor import ImagePreprocessor

        preprocessor = ImagePreprocessor()
        processed = preprocessor.preprocess(file_path)
        extractor = OCRExtractor(confidence_threshold=ocr_confidence_threshold)
        ocr_results = extractor.extract_from_array(processed)
        # If binarized preprocessing yielded nothing, retry on original image
        if not ocr_results:
            ocr_results = extractor.extract(file_path)

        if not ocr_results:
            ms = (time.time() - t0) * 1000
            return {
                "status": "empty",
                "source": extractor.engine,
                "is_deterministic_text": False,
                "raw_text": "",
                "ocr_confidence": None,
                "page_count": 1,
                "invoice": InvoiceData(),
                "invoice_dict": invoice_dataclass_to_dict(
                    InvoiceData(), ocr_confidence=None, processing_time_ms=ms
                ),
                "reason": "OCR completed but detected no text above confidence threshold.",
                "processing_time_ms": round(ms, 2),
            }

        invoice = parser.parse(ocr_results)
        avg_conf = float(np.mean([r.confidence for r in ocr_results]))
        ms = (time.time() - t0) * 1000
        return {
            "status": "completed",
            "source": extractor.engine,
            "is_deterministic_text": False,
            "raw_text": invoice.raw_text,
            "ocr_confidence": round(avg_conf, 4),
            "page_count": 1,
            "invoice": invoice,
            "invoice_dict": invoice_dataclass_to_dict(
                invoice, ocr_confidence=avg_conf, processing_time_ms=ms
            ),
            "reason": None,
            "processing_time_ms": round(ms, 2),
        }
    except (ImportError, ModuleNotFoundError, RuntimeError) as exc:
        ms = (time.time() - t0) * 1000
        return {
            "status": "unavailable",
            "source": "unavailable",
            "is_deterministic_text": False,
            "raw_text": "",
            "ocr_confidence": None,
            "page_count": 1,
            "invoice": InvoiceData(),
            "invoice_dict": invoice_dataclass_to_dict(
                InvoiceData(), ocr_confidence=None, processing_time_ms=ms
            ),
            "reason": (
                "Image OCR engine unavailable in this environment "
                f"({exc}). Install opencv-python plus PaddleOCR or Tesseract for image text extraction."
            ),
            "processing_time_ms": round(ms, 2),
        }
    except Exception as exc:
        ms = (time.time() - t0) * 1000
        logger.warning("Image OCR extraction failed for %s: %s", file_path.name, exc)
        return {
            "status": "error",
            "source": "unavailable",
            "is_deterministic_text": False,
            "raw_text": "",
            "ocr_confidence": None,
            "page_count": 1,
            "invoice": InvoiceData(),
            "invoice_dict": invoice_dataclass_to_dict(
                InvoiceData(), ocr_confidence=None, processing_time_ms=ms
            ),
            "reason": str(exc),
            "processing_time_ms": round(ms, 2),
        }


# ---------------------------------------------------------------------------
# Deterministic validation checks (explicitly separated from ML predictions)
# ---------------------------------------------------------------------------

def run_deterministic_checks(
    document_metadata: Dict[str, Any],
    extraction: Dict[str, Any],
    ela_forensics: Dict[str, Any],
    max_upload_size_mb: int = 10,
) -> List[Dict[str, Any]]:
    """Run honest, reproducible deterministic validation rules."""
    checks: List[Dict[str, Any]] = []
    invoice = extraction.get("invoice_dict", {})

    # 1. File integrity check
    size_bytes = document_metadata.get("size_bytes", 0)
    ext = document_metadata.get("extension", "").lower()
    size_ok = 0 < size_bytes <= max_upload_size_mb * 1024 * 1024
    ext_ok = ext in SUPPORTED_EXTENSIONS
    checks.append(
        {
            "id": "file_integrity",
            "category": "deterministic_rule",
            "label": "File Integrity & Format Policy",
            "status": "pass" if (size_ok and ext_ok) else "fail",
            "detail": (
                f"Format '{ext}' allowed, size {size_bytes / 1024:.1f} KB "
                f"(limit {max_upload_size_mb} MB), SHA-256 recorded."
            ),
        }
    )

    # 2. Image dimensions / readability check (if image)
    if document_metadata.get("image_width") and document_metadata.get("image_height"):
        w = document_metadata["image_width"]
        h = document_metadata["image_height"]
        res_ok = w >= 200 and h >= 200
        checks.append(
            {
                "id": "image_resolution",
                "category": "deterministic_rule",
                "label": "Image Resolution Adequacy",
                "status": "pass" if res_ok else "warning",
                "detail": (
                    f"Image resolution is {w} × {h} px."
                    if res_ok
                    else f"Low resolution ({w} × {h} px); OCR/forensic reliability may be reduced."
                ),
            }
        )

    # 3. Document text availability
    ext_status = extraction.get("status")
    if ext_status == "completed":
        word_count = len((extraction.get("raw_text") or "").split())
        checks.append(
            {
                "id": "text_extraction",
                "category": "deterministic_rule",
                "label": "Text Content Extracted",
                "status": "pass" if word_count >= 5 else "warning",
                "detail": (
                    f"Extracted {word_count} words via {extraction.get('source')}."
                ),
            }
        )
    else:
        checks.append(
            {
                "id": "text_extraction",
                "category": "deterministic_rule",
                "label": "Text Content Extracted",
                "status": "unavailable" if ext_status == "unavailable" else "warning",
                "detail": extraction.get("reason") or "No text extracted.",
            }
        )

    # 4. Arithmetic consistency check (subtotal + tax ≈ total)
    subtotal = invoice.get("subtotal")
    tax = invoice.get("tax")
    total = invoice.get("total_amount")
    if subtotal is not None and tax is not None and total is not None:
        expected = round(subtotal + tax, 2)
        diff = abs(expected - total)
        if diff <= 0.05:
            checks.append(
                {
                    "id": "arithmetic_consistency",
                    "category": "deterministic_rule",
                    "label": "Invoice Total Arithmetic",
                    "status": "pass",
                    "detail": (
                        f"Subtotal ({subtotal:.2f}) + Tax ({tax:.2f}) = {expected:.2f} "
                        f"matches Total ({total:.2f})."
                    ),
                }
            )
        else:
            checks.append(
                {
                    "id": "arithmetic_consistency",
                    "category": "deterministic_rule",
                    "label": "Invoice Total Arithmetic",
                    "status": "fail",
                    "detail": (
                        f"Mismatch: Subtotal ({subtotal:.2f}) + Tax ({tax:.2f}) = {expected:.2f}, "
                        f"but Total states {total:.2f} (difference {diff:.2f})."
                    ),
                }
            )
    else:
        checks.append(
            {
                "id": "arithmetic_consistency",
                "category": "deterministic_rule",
                "label": "Invoice Total Arithmetic",
                "status": "not_applicable",
                "detail": "Requires subtotal, tax, and total amount to all be extracted.",
            }
        )

    # 5. Date validity check
    date_val = invoice.get("date")
    if date_val:
        try:
            parsed_date = datetime.strptime(date_val, "%Y-%m-%d").date()
            today = datetime.now(timezone.utc).date()
            if parsed_date > today:
                checks.append(
                    {
                        "id": "date_validity",
                        "category": "deterministic_rule",
                        "label": "Document Date Sanity",
                        "status": "warning",
                        "detail": f"Document date ({date_val}) is in the future relative to today ({today}).",
                    }
                )
            else:
                checks.append(
                    {
                        "id": "date_validity",
                        "category": "deterministic_rule",
                        "label": "Document Date Sanity",
                        "status": "pass",
                        "detail": f"Valid historical/current date detected: {date_val}.",
                    }
                )
        except ValueError:
            checks.append(
                {
                    "id": "date_validity",
                    "category": "deterministic_rule",
                    "label": "Document Date Sanity",
                    "status": "warning",
                    "detail": f"Extracted date string '{date_val}' could not be parsed cleanly.",
                }
            )
    else:
        checks.append(
            {
                "id": "date_validity",
                "category": "deterministic_rule",
                "label": "Document Date Sanity",
                "status": "not_applicable",
                "detail": "No date field extracted from the document.",
            }
        )

    # 6. Key field completeness (only meaningful if text extracted)
    if ext_status == "completed":
        key_fields = {
            "Vendor": invoice.get("vendor_name"),
            "Date": invoice.get("date"),
            "Document #": invoice.get("invoice_number"),
            "Total": invoice.get("total_amount"),
        }
        present = [k for k, v in key_fields.items() if v is not None]
        missing = [k for k, v in key_fields.items() if v is None]
        if len(present) >= 3:
            f_status = "pass"
        elif len(present) >= 1:
            f_status = "warning"
        else:
            f_status = "warning"
        detail = f"Found {len(present)}/4 key fields ({', '.join(present) or 'none'})."
        if missing:
            detail += f" Missing: {', '.join(missing)}."
        checks.append(
            {
                "id": "key_fields_completeness",
                "category": "deterministic_rule",
                "label": "Key Document Fields Present",
                "status": f_status,
                "detail": detail,
            }
        )

    # 7. ELA forensic uniformity indicator
    if ela_forensics.get("status") == "completed":
        regions = ela_forensics.get("suspicious_regions") or []
        if regions:
            top = regions[0]
            checks.append(
                {
                    "id": "ela_uniformity",
                    "category": "forensic_heuristic",
                    "label": "ELA Compression Uniformity",
                    "status": "warning",
                    "detail": (
                        f"{len(regions)} region(s) show elevated compression variance "
                        f"(highest: {top['region_label']}, z={top['z_score']}). "
                        "Inspect ELA visualization or run trained forgery CNN."
                    ),
                }
            )
        else:
            checks.append(
                {
                    "id": "ela_uniformity",
                    "category": "forensic_heuristic",
                    "label": "ELA Compression Uniformity",
                    "status": "pass",
                    "detail": (
                        "No localized 4×4 grid regions exceeded the compression-variance "
                        "outlier threshold (not a substitute for trained CNN verification)."
                    ),
                }
            )

    return checks


# ---------------------------------------------------------------------------
# Risk calculation (fixed IsolationForest sign bug & honest availability)
# ---------------------------------------------------------------------------

def calculate_risk_assessment(
    forgery_ran: bool,
    forgery_is_forged: bool,
    forgery_prob: float,
    anomaly_ran: bool,
    is_anomaly: bool,
    anomaly_score: float,
    deterministic_checks: List[Dict[str, Any]],
) -> Tuple[str, str, Optional[float]]:
    """Return ``(outcome, risk_level, risk_score_or_none)``.

    - Never treats negative IsolationForest normal scores as high risk.
    - Returns ``risk_score = None`` when no ML risk model ran, avoiding
      fabricated confidence/risk numbers.
    """
    math_failed = any(
        c["id"] == "arithmetic_consistency" and c["status"] == "fail"
        for c in deterministic_checks
    )
    ela_warning = any(
        c["id"] == "ela_uniformity" and c["status"] == "warning"
        for c in deterministic_checks
    )
    date_warning = any(
        c["id"] == "date_validity" and c["status"] == "warning"
        for c in deterministic_checks
    )

    if forgery_ran or anomaly_ran:
        # Compute ML-grounded risk score in [0, 1]
        forgery_component = forgery_prob if forgery_ran else 0.0
        # IsolationForest score_samples(): more negative => more anomalous;
        # only contribute meaningful risk when flagged as anomaly (or clearly negative).
        if anomaly_ran and is_anomaly:
            anomaly_component = min(max((-anomaly_score - 0.3) / 0.5, 0.55), 1.0)
        elif anomaly_ran:
            anomaly_component = 0.0
        else:
            anomaly_component = 0.0

        if forgery_ran and anomaly_ran:
            risk_score = round(0.65 * forgery_component + 0.35 * anomaly_component, 4)
        elif forgery_ran:
            risk_score = round(forgery_component, 4)
        else:
            risk_score = round(anomaly_component, 4)

        if math_failed:
            risk_score = round(min(max(risk_score, 0.65), 1.0), 4)

        if risk_score >= 0.8 or (forgery_ran and forgery_is_forged and forgery_prob >= 0.8):
            return "SUSPICIOUS", "CRITICAL", risk_score
        if risk_score >= 0.6 or (forgery_ran and forgery_is_forged) or math_failed:
            return "SUSPICIOUS", "HIGH", risk_score
        if risk_score >= 0.3 or is_anomaly or ela_warning or date_warning:
            return "PENDING_REVIEW", "MEDIUM", risk_score
        return "VERIFIED", "LOW", risk_score

    # No ML models executed — never fabricate an ML risk score
    if math_failed:
        return "SUSPICIOUS", "HIGH", None
    if ela_warning or date_warning:
        return "PENDING_REVIEW", "MEDIUM", None
    return "INCONCLUSIVE", "INCONCLUSIVE", None


# ---------------------------------------------------------------------------
# Full verification pipeline (used by /api/v1/full-analysis & UI)
# ---------------------------------------------------------------------------

def run_full_verification(
    file_path: Path,
    original_filename: str,
    file_bytes: bytes,
    content_type: Optional[str] = None,
    preferences: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run the complete honest verification pipeline and build an explainable report."""
    t_start = time.time()
    prefs = preferences or {}
    config = get_config()
    max_upload_mb = int(config.get("api", {}).get("max_upload_size_mb", 10))
    ela_quality = int(prefs.get("ela_quality", 90))
    ela_scale = int(prefs.get("ela_scale", 10))
    ocr_thresh = float(prefs.get("ocr_confidence_threshold", 0.5))
    include_heatmap = bool(prefs.get("include_heatmap", True))

    safe_name = _safe_filename(original_filename)
    ext = Path(safe_name).suffix.lower() or file_path.suffix.lower()
    sha256_hash = hashlib.sha256(file_bytes).hexdigest()

    # Document metadata
    img_w: Optional[int] = None
    img_h: Optional[int] = None
    img_mode: Optional[str] = None
    if ext in IMAGE_EXTENSIONS:
        try:
            with Image.open(file_path) as im:
                img_w, img_h = im.size
                img_mode = im.mode
        except Exception:
            pass

    document_metadata: Dict[str, Any] = {
        "filename": safe_name,
        "extension": ext,
        "size_bytes": len(file_bytes),
        "content_type": content_type,
        "sha256": sha256_hash,
        "image_width": img_w,
        "image_height": img_h,
        "image_mode": img_mode,
    }

    model_paths = get_model_paths()

    # Optional safe PDF page-1 rasterization (only when a backend is installed)
    import tempfile

    raster_tmp_dir: Optional[tempfile.TemporaryDirectory] = None
    visual_image_path: Optional[Path] = file_path if ext in IMAGE_EXTENSIONS else None
    pdf_raster_info: Dict[str, Any] = {
        "status": "not_applicable" if ext != ".pdf" else "unavailable",
        "backend": None,
        "reason": None,
    }

    try:
        if ext == ".pdf":
            raster_backend = detect_pdf_rasterizer()
            if raster_backend is not None:
                raster_tmp_dir = tempfile.TemporaryDirectory(prefix="docuverify_pdf_")
                pdf_raster_info = rasterize_pdf_pages(
                    file_path,
                    max_pages=1,
                    dpi=150,
                    max_dimension_px=2000,
                    save_dir=Path(raster_tmp_dir.name),
                )
                if pdf_raster_info.get("status") == "completed" and pdf_raster_info.get("page_paths"):
                    visual_image_path = Path(pdf_raster_info["page_paths"][0])
                    document_metadata["pdf_rasterizer"] = pdf_raster_info.get("backend")
                    if pdf_raster_info.get("total_pages") is not None:
                        document_metadata["page_count"] = pdf_raster_info["total_pages"]
            else:
                pdf_raster_info = {
                    "status": "unavailable",
                    "backend": None,
                    "reason": PDF_RASTERIZER_INSTALL_HINT,
                }

        # 1. ELA forensic analysis (pure Pillow + NumPy — runs on images & rasterized PDF page 1)
        if visual_image_path is not None:
            ela_forensics = compute_ela_forensics(
                visual_image_path,
                quality=ela_quality,
                scale=ela_scale,
                include_image=include_heatmap,
            )
            if ext == ".pdf" and ela_forensics.get("status") == "completed":
                ela_forensics["source_note"] = (
                    f"Computed on rasterized PDF page 1 via {pdf_raster_info.get('backend')} (150 DPI)."
                )
        else:
            ela_forensics = {
                "status": "unavailable" if pdf_raster_info.get("status") == "unavailable" else "error",
                "reason": pdf_raster_info.get("reason")
                or "PDF page could not be rasterized for visual ELA analysis.",
                "quality": ela_quality,
                "scale": ela_scale,
                "statistics": None,
                "suspicious_regions": [],
                "ela_image_base64": None,
            }

        # 2. Forgery Detection ML model (existing ForgeryPredictor)
        forgery_ran = False
        forgery_analysis: Dict[str, Any] = {
            "status": "unavailable",
            "is_forged": None,
            "confidence": None,
            "forgery_probability": None,
            "prediction_label": "Unavailable",
            "heatmap_base64": None,
            "processing_time_ms": 0.0,
            "reason": None,
        }
        forgery_model_path = model_paths["forgery_detector"]
        missing_reasons: List[str] = []
        if forgery_model_path is None:
            missing_reasons.append(
                "Trained forgery CNN checkpoint (models/forgery_detector_best.pth) is missing."
            )
        if not (_module_available("torch") and _module_available("torchvision")):
            missing_reasons.append("Optional packages torch/torchvision are not installed.")
        if ext == ".pdf" and visual_image_path is None:
            if pdf_raster_info.get("status") == "unavailable":
                missing_reasons.append(
                    "PDF page rasterization is unavailable (install pypdfium2 or pdf2image+Poppler)."
                )
            else:
                missing_reasons.append(
                    f"PDF rasterization failed: {pdf_raster_info.get('reason') or 'unknown error'}"
                )

        if missing_reasons:
            forgery_analysis["status"] = (
                "error"
                if (ext == ".pdf" and visual_image_path is None and pdf_raster_info.get("status") == "error")
                else "unavailable"
            )
            forgery_analysis["reason"] = " ".join(missing_reasons)
        else:
            f_t0 = time.time()
            try:
                predictor = get_cached_forgery_predictor(forgery_model_path)  # type: ignore[arg-type]
                f_res = predictor.predict_with_explanation(visual_image_path)  # type: ignore[arg-type]
                raw_label = str(f_res.get("label", "")).lower()
                is_forged = raw_label == "tampered"
                prob_pred = float(f_res.get("probability", 0.0))
                forgery_prob = float(
                    f_res.get("forgery_probability", prob_pred if is_forged else 1.0 - prob_pred)
                )
                heatmap_b64 = (
                    _array_to_base64_png(f_res["heatmap"])
                    if include_heatmap and f_res.get("heatmap") is not None
                    else None
                )
                forgery_ran = True
                forgery_analysis = {
                    "status": "completed",
                    "is_forged": is_forged,
                    "confidence": round(float(f_res.get("confidence", prob_pred)), 4),
                    "forgery_probability": round(forgery_prob, 4),
                    "probabilities": f_res.get("probabilities"),
                    "prediction_label": "Tampered" if is_forged else "Authentic",
                    "heatmap_base64": heatmap_b64,
                    "gradcam_target_layer": f_res.get("gradcam_target_layer"),
                    "model_metadata": f_res.get("model_metadata") or {},
                    "processing_time_ms": round((time.time() - f_t0) * 1000, 2),
                    "reason": None,
                }
            except Exception as exc:
                logger.warning("Forgery CNN failed to load or execute: %s", exc)
                forgery_analysis["status"] = "error"
                forgery_analysis["reason"] = f"Checkpoint or inference error: {exc}"
    finally:
        if raster_tmp_dir is not None:
            raster_tmp_dir.cleanup()

    # 3. Text extraction & parsing (pypdf for digital PDFs + existing OCRExtractor/InvoiceParser)
    extraction = extract_document_text(file_path, ocr_confidence_threshold=ocr_thresh)
    invoice_dict = extraction["invoice_dict"]
    if extraction.get("page_count") is not None:
        document_metadata["page_count"] = extraction["page_count"]

    # 4. Expense categorization & anomaly detection (existing ML models only if trained artifacts exist)
    expense_analysis: Dict[str, Any] = {
        "status": "unavailable",
        "category": None,
        "confidence": None,
        "all_probabilities": {},
        "reason": None,
    }
    anomaly_ran = False
    anomaly_analysis: Dict[str, Any] = {
        "status": "unavailable",
        "is_anomaly": None,
        "anomaly_score": None,
        "reasons": [],
        "reason": None,
    }

    if model_paths["expense_categorizer"] is not None:
        if extraction["status"] != "completed":
            expense_analysis["status"] = "not_applicable"
            expense_analysis["reason"] = "Requires extracted document text before categorization."
        else:
            try:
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
                cat = ExpenseCategorizer()
                cat.load_model(model_paths["expense_categorizer"])
                label, conf = cat.predict(vec)
                expense_analysis = {
                    "status": "completed",
                    "category": label,
                    "confidence": round(float(conf), 4),
                    "all_probabilities": {},
                    "reason": None,
                }
            except Exception as exc:
                logger.warning("Expense categorizer failed: %s", exc)
                expense_analysis["status"] = "error"
                expense_analysis["reason"] = f"Model load/inference error: {exc}"
    else:
        expense_analysis["reason"] = (
            "Trained expense categorizer weights not found in models/ "
            "(expected models/expense_categorizer.joblib or models/categorizer/*_categorizer.joblib)."
        )

    if model_paths["anomaly_detector"] is not None:
        amount = invoice_dict.get("total_amount")
        if amount is None:
            anomaly_analysis["status"] = "not_applicable"
            anomaly_analysis["reason"] = "No monetary total extracted for transaction anomaly scoring."
        else:
            try:
                from src.expense_analysis.anomaly_detector import AnomalyDetector

                detector = AnomalyDetector()
                detector.load_model(str(model_paths["anomaly_detector"].parent))
                res = detector.predict(np.array([[float(amount)]]))
                anomaly_ran = True
                anomaly_analysis = {
                    "status": "completed",
                    "is_anomaly": bool(res.get("is_anomaly", False)),
                    "anomaly_score": round(float(res.get("anomaly_score", 0.0)), 4),
                    "reasons": list(res.get("reasons", [])),
                    "reason": None,
                }
            except Exception as exc:
                logger.warning("Anomaly detector failed: %s", exc)
                anomaly_analysis["status"] = "error"
                anomaly_analysis["reason"] = f"Model load/inference error: {exc}"
    else:
        anomaly_analysis["reason"] = (
            "Trained anomaly detector weights not found in models/ "
            "(expected models/anomaly_detector.joblib or models/anomaly_detector/anomaly_detector.joblib)."
        )

    # 5. Deterministic rule-based checks
    deterministic_checks = run_deterministic_checks(
        document_metadata=document_metadata,
        extraction=extraction,
        ela_forensics=ela_forensics,
        max_upload_size_mb=max_upload_mb,
    )

    # 6. Risk assessment (honest, no fake scores)
    outcome, risk_level, risk_score = calculate_risk_assessment(
        forgery_ran=forgery_ran,
        forgery_is_forged=bool(forgery_analysis.get("is_forged")),
        forgery_prob=float(forgery_analysis.get("forgery_probability") or 0.0),
        anomaly_ran=anomaly_ran,
        is_anomaly=bool(anomaly_analysis.get("is_anomaly")),
        anomaly_score=float(anomaly_analysis.get("anomaly_score") or 0.0),
        deterministic_checks=deterministic_checks,
    )

    # 7. Grounded 6-stage pipeline execution summary
    det_failed = sum(1 for c in deterministic_checks if c["status"] == "fail")
    det_passed = sum(1 for c in deterministic_checks if c["status"] == "pass")
    pipeline_summary = [
        {
            "id": "ml_forgery_prediction",
            "label": "ML Forgery Prediction",
            "status": forgery_analysis["status"],
            "requires_model": True,
            "summary": (
                f"{forgery_analysis['prediction_label']} ({forgery_analysis['confidence']*100:.1f}%)"
                if forgery_analysis["status"] == "completed" and forgery_analysis.get("confidence") is not None
                else forgery_analysis.get("reason") or "Did not execute."
            ),
        },
        {
            "id": "ela_forensic_signal",
            "label": "ELA Forensic Signal",
            "status": ela_forensics["status"],
            "requires_model": False,
            "summary": (
                f"Analyzed ({len(ela_forensics.get('suspicious_regions') or [])} elevated region(s)); indicator only, not proof of forgery."
                if ela_forensics["status"] == "completed"
                else ela_forensics.get("reason") or "Not applicable."
            ),
        },
        {
            "id": "ocr_extraction",
            "label": "Text / OCR Extraction",
            "status": extraction["status"],
            "requires_model": False,
            "summary": (
                f"Extracted via {extraction['source']} (does not prove document authenticity)."
                if extraction["status"] == "completed"
                else extraction.get("reason") or "No text extracted."
            ),
        },
        {
            "id": "deterministic_validation",
            "label": "Deterministic Validation",
            "status": "completed",
            "requires_model": False,
            "summary": f"{det_passed}/{len(deterministic_checks)} rule checks passed ({det_failed} failed).",
        },
        {
            "id": "expense_categorization",
            "label": "Expense Categorization",
            "status": expense_analysis["status"],
            "requires_model": True,
            "summary": (
                f"{expense_analysis['category']} ({expense_analysis['confidence']*100:.1f}%)"
                if expense_analysis["status"] == "completed" and expense_analysis.get("confidence") is not None
                else expense_analysis.get("reason") or "Did not execute."
            ),
        },
        {
            "id": "anomaly_detection",
            "label": "Anomaly Detection",
            "status": anomaly_analysis["status"],
            "requires_model": True,
            "summary": (
                f"{'Anomalous' if anomaly_analysis.get('is_anomaly') else 'Normal'} (score {anomaly_analysis.get('anomaly_score')})"
                if anomaly_analysis["status"] == "completed"
                else anomaly_analysis.get("reason") or "Did not execute."
            ),
        },
    ]

    inconclusive_reason: Optional[str] = None
    if outcome == "INCONCLUSIVE":
        inconclusive_reason = (
            "No trained ML verification models executed (forgery CNN, expense categorizer, "
            "or anomaly detector weights are missing or failed to load). Extracted text and "
            "ELA signals alone cannot establish whether a document is authentic or forged."
        )

    # 8. Grounded recommendations
    recommendations: List[str] = []
    if forgery_ran and forgery_analysis.get("is_forged"):
        recommendations.append(
            "Forgery detection model flagged potential tampering. Route for manual forensic review."
        )
    if anomaly_ran and anomaly_analysis.get("is_anomaly"):
        recommendations.append(
            "Transaction anomaly detector flagged this amount as unusual. Verify with the vendor."
        )
        recommendations.extend(anomaly_analysis.get("reasons", []))
    for check in deterministic_checks:
        if check["status"] == "fail":
            recommendations.append(f"Rule check failed — {check['label']}: {check['detail']}")
        elif check["id"] == "ela_uniformity" and check["status"] == "warning":
            recommendations.append(
                "ELA detected localized compression variance. Review the highlighted regions manually."
            )
    if inconclusive_reason:
        recommendations.append(inconclusive_reason)
    elif not forgery_ran:
        recommendations.append(
            "Forgery CNN did not run. Visual authenticity cannot be confirmed without a trained checkpoint."
        )
    if extraction["status"] == "unavailable":
        recommendations.append(
            "Text extraction engine unavailable for this file type. Install OCR dependencies to inspect fields."
        )
    if outcome == "VERIFIED" and not recommendations:
        recommendations.append(
            "Document passed available ML and deterministic checks with no suspicious indicators."
        )

    total_ms = round((time.time() - t_start) * 1000, 2)

    return {
        "filename": safe_name,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "outcome": outcome,
        "risk_level": risk_level,
        "risk_score": risk_score,
        "risk_score_available": risk_score is not None,
        "inconclusive_reason": inconclusive_reason,
        "pipeline_summary": pipeline_summary,
        "document_metadata": document_metadata,
        "forgery_analysis": forgery_analysis,
        "ela_forensics": ela_forensics,
        "extraction_metadata": {
            "status": extraction["status"],
            "source": extraction["source"],
            "is_deterministic_text": extraction.get("is_deterministic_text", False),
            "ocr_confidence": extraction.get("ocr_confidence"),
            "page_count": extraction.get("page_count"),
            "reason": extraction.get("reason"),
            "processing_time_ms": extraction.get("processing_time_ms", 0.0),
        },
        "extracted_data": invoice_dict,
        "expense_analysis": expense_analysis,
        "anomaly_analysis": anomaly_analysis,
        "deterministic_checks": deterministic_checks,
        "recommendations": recommendations,
        "total_processing_time_ms": total_ms,
    }
