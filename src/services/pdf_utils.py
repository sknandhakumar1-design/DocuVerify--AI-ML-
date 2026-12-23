"""DocuVerify — Safe, Resource-Bounded PDF Rasterization Utility.

Supports multiple optional PDF rendering backends in priority order:
  1. ``pypdfium2``  — Recommended (zero external binaries, tiny wheel, fast).
  2. ``pymupdf``    — ``fitz`` (zero external binaries).
  3. ``pdf2image``  — Requires system ``poppler`` (``pdftoppm`` on PATH).

Enforces strict resource limits (``max_pages``, ``max_dpi``, ``max_dimension_px``)
to guard against oversized/malicious PDFs (decompression bombs, excessive RAM).
"""

from __future__ import annotations

import importlib.util
import logging
import shutil
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

from PIL import Image

logger = logging.getLogger(__name__)

DEFAULT_MAX_PAGES = 5
DEFAULT_DPI = 150
MAX_DPI = 300
MAX_DIMENSION_PX = 2400

INSTALL_HINT = (
    "Install a PDF rasterizer for scanned-PDF OCR and PDF visual forgery analysis: "
    "python -m pip install pypdfium2 (recommended — no Poppler required), "
    "or install pdf2image + Poppler."
)


def detect_pdf_rasterizer() -> Optional[str]:
    """Return the name of the first usable PDF rasterizer backend, or None."""
    if importlib.util.find_spec("pypdfium2") is not None:
        return "pypdfium2"
    if importlib.util.find_spec("fitz") is not None:
        return "pymupdf"
    if importlib.util.find_spec("pdf2image") is not None and shutil.which("pdftoppm") is not None:
        return "pdf2image"
    return None


def _clamp_image_size(img: Image.Image, max_dim: int) -> Image.Image:
    rgb = img.convert("RGB")
    if max(rgb.size) > max_dim:
        rgb.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
    return rgb


def rasterize_pdf_pages(
    pdf_path: Path,
    max_pages: int = DEFAULT_MAX_PAGES,
    dpi: int = DEFAULT_DPI,
    max_dimension_px: int = MAX_DIMENSION_PX,
    save_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Safely render up to *max_pages* of a PDF into RGB PIL images or PNG files.

    Returns dict with:
        status: 'completed' | 'unavailable' | 'error'
        backend: 'pypdfium2' | 'pymupdf' | 'pdf2image' | None
        total_pages: int | None
        rendered_pages: int
        truncated: bool
        page_paths: List[Path]   (only when save_dir provided or temp dir created)
        images: List[Image.Image] (when save_dir is None)
        reason: Optional[str]
    """
    pdf_path = Path(pdf_path)
    if not pdf_path.is_file():
        return {
            "status": "error",
            "backend": None,
            "total_pages": None,
            "rendered_pages": 0,
            "truncated": False,
            "page_paths": [],
            "images": [],
            "reason": f"PDF file not found: {pdf_path}",
        }

    # Validate bounds strictly
    safe_max_pages = max(1, min(int(max_pages), 25))
    safe_dpi = max(72, min(int(dpi), MAX_DPI))
    safe_max_dim = max(256, min(int(max_dimension_px), 4096))

    backend = detect_pdf_rasterizer()
    if backend is None:
        return {
            "status": "unavailable",
            "backend": None,
            "total_pages": None,
            "rendered_pages": 0,
            "truncated": False,
            "page_paths": [],
            "images": [],
            "reason": f"No PDF rasterization backend installed. {INSTALL_HINT}",
        }

    images: List[Image.Image] = []
    total_pages: Optional[int] = None

    try:
        if backend == "pypdfium2":
            import pypdfium2 as pdfium  # type: ignore[import-not-found]

            doc = pdfium.PdfDocument(str(pdf_path))
            try:
                total_pages = len(doc)
                limit = min(total_pages, safe_max_pages)
                scale = safe_dpi / 72.0
                for idx in range(limit):
                    page = doc[idx]
                    bitmap = page.render(scale=scale)
                    pil_img = bitmap.to_pil()
                    images.append(_clamp_image_size(pil_img, safe_max_dim))
            finally:
                doc.close()

        elif backend == "pymupdf":
            import fitz  # type: ignore[import-not-found]

            doc = fitz.open(str(pdf_path))
            try:
                total_pages = len(doc)
                limit = min(total_pages, safe_max_pages)
                zoom = safe_dpi / 72.0
                matrix = fitz.Matrix(zoom, zoom)
                for idx in range(limit):
                    pix = doc[idx].get_pixmap(matrix=matrix, alpha=False)
                    pil_img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
                    images.append(_clamp_image_size(pil_img, safe_max_dim))
            finally:
                doc.close()

        elif backend == "pdf2image":
            from pdf2image import convert_from_path  # type: ignore[import-not-found]

            # Probe page count via pypdf if installed so we avoid rendering huge docs
            try:
                from pypdf import PdfReader

                total_pages = len(PdfReader(str(pdf_path)).pages)
            except Exception:
                total_pages = None

            rendered = convert_from_path(
                str(pdf_path),
                dpi=safe_dpi,
                first_page=1,
                last_page=min(total_pages, safe_max_pages) if total_pages else safe_max_pages,
            )
            images = [_clamp_image_size(im, safe_max_dim) for im in rendered]
            if total_pages is None:
                total_pages = len(images)

        page_paths: List[Path] = []
        if save_dir is not None:
            save_dir = Path(save_dir)
            save_dir.mkdir(parents=True, exist_ok=True)
            for idx, im in enumerate(images, start=1):
                out_path = save_dir / f"page_{idx}.png"
                im.save(out_path, format="PNG")
                page_paths.append(out_path)
            images_out: List[Image.Image] = []
        else:
            images_out = images

        truncated = bool(total_pages is not None and total_pages > len(page_paths or images_out))
        return {
            "status": "completed",
            "backend": backend,
            "total_pages": total_pages,
            "rendered_pages": len(page_paths or images_out),
            "truncated": truncated,
            "page_paths": page_paths,
            "images": images_out,
            "reason": None,
        }
    except Exception as exc:
        logger.warning("PDF rasterization failed (%s) on %s: %s", backend, pdf_path.name, exc)
        return {
            "status": "error",
            "backend": backend,
            "total_pages": total_pages,
            "rendered_pages": 0,
            "truncated": False,
            "page_paths": [],
            "images": [],
            "reason": f"PDF rasterization failed using {backend}: {exc}",
        }
