"""DocuGuard AI — Invoice Field Parser.

Extracts structured data (vendor name, date, total amount, line items,
tax, invoice number, etc.) from raw OCR output using **rule-based**
heuristics and regular expressions.

Usage::

    from src.ocr.parser import InvoiceParser
    from src.ocr.extractor import OCRExtractor

    results = OCRExtractor().extract("receipt.jpg")
    invoice = InvoiceParser().parse(results)
    print(invoice.total_amount, invoice.currency, invoice.vendor_name)
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

from src.configs import CONFIG
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.ocr.extractor import OCRResult

# ---------------------------------------------------------------------------
# Logger
# ---------------------------------------------------------------------------
logger = logging.getLogger(__name__)

# Pull invoice-parser knobs from the central config
_PARSER_CFG: dict = CONFIG["invoice_parser"]


# ---------------------------------------------------------------------------
# Data class for parsed invoice
# ---------------------------------------------------------------------------
@dataclass
class LineItem:
    """A single item row on an invoice.

    Attributes:
        description: Textual description of the item.
        quantity: Number of units (if detected).
        unit_price: Price per unit (if detected).
        amount: Total for this line.
    """

    description: str
    quantity: Optional[float] = None
    unit_price: Optional[float] = None
    amount: Optional[float] = None


@dataclass
class InvoiceData:
    """Structured representation of an invoice.

    All fields are *optional* — the parser fills in whatever it can
    confidently extract from the OCR output and leaves the rest as
    ``None`` (or empty list).

    Attributes:
        vendor_name: Name of the business / seller.
        date: Invoice date as a Python ``datetime`` object.
        invoice_number: Unique invoice / receipt identifier.
        line_items: Extracted line items.
        subtotal: Pre-tax subtotal.
        tax: Tax / GST / VAT amount.
        total_amount: Final payable amount.
        currency: Detected currency symbol (e.g. ``'$'``, ``'₹'``).
        raw_text: The concatenated OCR text for debugging.
    """

    vendor_name: Optional[str] = None
    date: Optional[datetime] = None
    invoice_number: Optional[str] = None
    line_items: List[LineItem] = field(default_factory=list)
    subtotal: Optional[float] = None
    tax: Optional[float] = None
    total_amount: Optional[float] = None
    currency: Optional[str] = None
    raw_text: str = ""


# ---------------------------------------------------------------------------
# Parser class
# ---------------------------------------------------------------------------
class InvoiceParser:
    """Rule-based parser that converts a list of :class:`OCRResult` into
    a structured :class:`InvoiceData` object.

    Each ``extract_*`` method is independent and handles its own
    exceptions — a failure in one field never blocks the others.

    Args:
        config: Override the default ``CONFIG["invoice_parser"]`` dict.
    """

    def __init__(self, config: Optional[dict] = None) -> None:
        self.cfg: dict = config or _PARSER_CFG
        logger.info("InvoiceParser initialised.")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def parse(self, ocr_results: List[OCRResult]) -> InvoiceData:
        """Extract all known invoice fields from raw OCR results.

        Args:
            ocr_results: Output of :meth:`OCRExtractor.extract`.

        Returns:
            Populated :class:`InvoiceData` instance.
        """
        if not ocr_results:
            logger.warning("parse() received empty OCR results.")
            return InvoiceData()

        # Concatenate all recognised text lines (preserving order)
        texts: List[str] = [r.text for r in ocr_results]
        raw_text = "\n".join(texts)

        invoice = InvoiceData(raw_text=raw_text)

        # Each extraction step is wrapped individually so that a failure
        # in one field does not prevent others from being extracted.
        invoice.vendor_name = self._safe(
            self.extract_vendor_name, ocr_results, label="vendor_name"
        )
        invoice.date = self._safe(
            self.extract_date, texts, label="date"
        )
        invoice.invoice_number = self._safe(
            self.extract_invoice_number, texts, label="invoice_number"
        )
        invoice.line_items = self._safe(
            self.extract_line_items, ocr_results, label="line_items"
        ) or []
        invoice.subtotal = self._safe(
            self.extract_subtotal, texts, label="subtotal"
        )
        invoice.tax = self._safe(
            self.extract_tax, texts, label="tax"
        )

        # total_amount and currency are extracted together
        total_result = self._safe(
            self.extract_total_amount, texts, label="total_amount"
        )
        if total_result is not None:
            invoice.total_amount, invoice.currency = total_result
        else:
            # Attempt to detect currency from any monetary value in the text
            invoice.currency = self._detect_currency(raw_text)

        logger.info(
            "Invoice parsed — vendor=%s  date=%s  total=%s %s  items=%d",
            invoice.vendor_name,
            invoice.date,
            invoice.total_amount,
            invoice.currency,
            len(invoice.line_items),
        )
        return invoice

    def parse_text(self, raw_text: str) -> InvoiceData:
        """Parse structured invoice fields directly from plain text lines.

        Reuses the same field extractors as :meth:`parse` so deterministic
        PDF text extraction (e.g. via ``pypdf``) flows through the identical
        parsing pipeline without requiring ``cv2`` or OCR bounding boxes.
        """
        lines = [line.strip() for line in (raw_text or "").splitlines() if line.strip()]
        if not lines:
            return InvoiceData()

        class _TextLine:
            def __init__(self, text: str, idx: int) -> None:
                self.text = text
                self.confidence = 1.0
                y = float(idx * 20)
                self.bbox = [[0.0, y], [100.0, y], [100.0, y + 14.0], [0.0, y + 14.0]]

            @property
            def height(self) -> float:
                return 14.0

        pseudo_results = [_TextLine(line, i) for i, line in enumerate(lines)]
        return self.parse(pseudo_results)  # type: ignore[arg-type]

    # ------------------------------------------------------------------
    # Field extractors
    # ------------------------------------------------------------------

    def extract_total_amount(
        self, texts: List[str]
    ) -> Optional[Tuple[float, Optional[str]]]:
        """Find the total / grand-total / amount-due on the invoice.

        Strategy:
            1. Scan every line for keywords like *Total*, *Grand Total*,
               *Amount Due*, *Balance Due*.
            2. In the matching line, look for a monetary value
               (optionally preceded by a currency symbol).
            3. Return the **last** match — totals typically appear at the
               bottom of receipts.

        Args:
            texts: List of OCR-recognised text lines.

        Returns:
            ``(amount, currency_symbol)`` or ``None``.
        """
        # ── Regex breakdown ──
        # (?:Total|Grand\s*Total|Amount\s*Due|Balance\s*Due|Net\s*Amount)
        #     Non-capturing group matching common total-label keywords.
        # [\s:]*
        #     Allow optional whitespace or colon between label and value.
        # ([€$£₹¥])?
        #     Optional currency symbol (captured in group 1).
        # \s*
        #     Optional whitespace.
        # ([\d,]+\.?\d*)
        #     The numeric amount — digits with optional commas and
        #     a decimal point (captured in group 2).
        total_pattern = re.compile(
            r"(?:Total|Grand\s*Total|Amount\s*Due|Balance\s*Due|Net\s*Amount)"
            r"[\s:]*"
            r"([€$£₹¥])?\s*([\d,]+\.?\d*)",
            re.IGNORECASE,
        )

        best_match: Optional[Tuple[float, Optional[str]]] = None

        for text in texts:
            match = total_pattern.search(text)
            if match:
                currency = match.group(1)           # may be None
                amount_str = match.group(2).replace(",", "")
                try:
                    amount = float(amount_str)
                    best_match = (amount, currency)
                    logger.debug("Total candidate: %s %s", currency, amount)
                except ValueError:
                    continue

        if best_match:
            logger.info("Extracted total: %s %s", best_match[1], best_match[0])
        else:
            logger.debug("No total amount found.")
        return best_match

    def extract_date(self, texts: List[str]) -> Optional[datetime]:
        """Parse an invoice / receipt date from OCR text.

        Tries a series of regex patterns and ``strptime`` format strings
        from config.  Returns the **first** successfully parsed date.

        Args:
            texts: OCR text lines.

        Returns:
            ``datetime`` object or ``None``.
        """
        # ── Date regex patterns ──
        # Each tuple: (compiled regex, list of strptime formats to try)
        date_patterns: List[Tuple[re.Pattern, List[str]]] = [
            # ISO 8601: 2024-12-31
            (re.compile(r"\b(\d{4}-\d{1,2}-\d{1,2})\b"), ["%Y-%m-%d"]),
            # US style: 12/31/2024 or 12-31-2024
            (
                re.compile(r"\b(\d{1,2}[/-]\d{1,2}[/-]\d{4})\b"),
                ["%m/%d/%Y", "%d/%m/%Y", "%m-%d-%Y", "%d-%m-%Y"],
            ),
            # European dot: 31.12.2024
            (re.compile(r"\b(\d{1,2}\.\d{1,2}\.\d{4})\b"), ["%d.%m.%Y"]),
            # Verbose: 31 Dec 2024, Dec 31, 2024, 31-Dec-2024
            (
                re.compile(
                    r"\b(\d{1,2}[\s-][A-Za-z]{3,9}[\s,-]+\d{4})\b"
                ),
                ["%d-%b-%Y", "%d %b %Y", "%d %B %Y"],
            ),
            (
                re.compile(
                    r"\b([A-Za-z]{3,9}\s+\d{1,2},?\s+\d{4})\b"
                ),
                ["%B %d, %Y", "%b %d, %Y", "%B %d %Y", "%b %d %Y"],
            ),
        ]

        # Also try any custom formats from config (extra safety net)
        extra_formats: List[str] = list(self.cfg.get("date_formats", []))

        for text in texts:
            for pattern, fmt_list in date_patterns:
                matches = pattern.findall(text)
                for raw_date in matches:
                    # Try dedicated formats first, then fallback to extras
                    for fmt in fmt_list + extra_formats:
                        try:
                            parsed = datetime.strptime(raw_date.strip(" ,"), fmt)
                            logger.info("Extracted date: %s (fmt=%s)", parsed, fmt)
                            return parsed
                        except ValueError:
                            continue

        logger.debug("No date found in OCR text.")
        return None

    def extract_vendor_name(
        self, ocr_results: List[OCRResult]
    ) -> Optional[str]:
        """Guess the vendor / business name.

        Heuristic (applied in order):
            1. Look at the top *N* OCR lines (vendor name is usually
               at the very top of the receipt).
            2. Among those, pick the line with the **tallest bounding
               box** — larger font typically indicates the business name.
            3. Filter out common non-name strings (dates, numbers, etc.).

        Args:
            ocr_results: Sorted OCR results.

        Returns:
            Vendor name string or ``None``.
        """
        max_lines: int = self.cfg.get("vendor_max_lines", 5)

        # Take the topmost N results (already sorted top-to-bottom)
        candidates = ocr_results[:max_lines]

        if not candidates:
            logger.debug("No candidates for vendor name.")
            return None

        # ── Filter out non-name strings ──
        # We skip lines that are purely numeric, very short, or look
        # like dates / totals / common receipt boilerplate.
        skip_pattern = re.compile(
            r"^[\d\s.,$€£₹/:-]+$"            # purely numbers / punctuation
            r"|^(date|invoice|receipt|total|tax|subtotal|tel|phone|fax)[\s:]",
            re.IGNORECASE,
        )

        filtered: List[OCRResult] = [
            r for r in candidates
            if len(r.text.strip()) > 2 and not skip_pattern.match(r.text.strip())
        ]

        if not filtered:
            # Fall back to just picking the first non-empty line
            for r in candidates:
                if len(r.text.strip()) > 2:
                    logger.info("Vendor name (fallback): %s", r.text.strip())
                    return r.text.strip()
            return None

        # Pick the line with the tallest bounding box (= largest font)
        best = max(filtered, key=lambda r: r.height)
        vendor = best.text.strip()
        logger.info("Extracted vendor name: '%s'  (bbox height=%.0f)", vendor, best.height)
        return vendor

    def extract_line_items(
        self, ocr_results: List[OCRResult]
    ) -> List[LineItem]:
        """Detect tabular line-item rows (description + amount).

        Strategy:
            1. For each OCR line, check whether it ends with a monetary
               value (digits, optional decimal).
            2. Everything before the monetary value is the description.
            3. Optionally detect a quantity prefix (e.g. ``2 x``).

        This is a *best-effort* heuristic — real-world invoices vary
        enormously in layout.

        Args:
            ocr_results: Sorted OCR results.

        Returns:
            List of :class:`LineItem` objects.
        """
        items: List[LineItem] = []

        # ── Pattern breakdown ──
        # ^(.+?)\s+            — description (non-greedy, captured)
        # (\d+)\s*[xX×]\s*    — optional quantity prefix like "2 x " or "3×"
        # ([€$£₹¥])?\s*       — optional currency symbol
        # ([\d,]+\.\d{2})$    — price with exactly 2 decimal places
        line_item_re = re.compile(
            r"^(.+?)\s+"                      # description
            r"(?:(\d+)\s*[xX×]\s*)?"          # optional qty
            r"[€$£₹¥]?\s*"                   # optional currency
            r"([\d,]+\.\d{2})\s*$"            # amount (e.g. 12.99)
        )

        # Also try a looser pattern: description then amount separated
        # by multiple spaces / tabs
        loose_re = re.compile(
            r"^(.{3,}?)"                      # description (≥3 chars)
            r"\s{2,}"                         # ≥2 spaces (tabular gap)
            r"[€$£₹¥]?\s*"                   # optional currency
            r"([\d,]+\.\d{1,2})\s*$"          # amount
        )

        min_conf: float = self.cfg.get("line_item_confidence", 0.4)

        for r in ocr_results:
            if r.confidence < min_conf:
                continue

            text = r.text.strip()

            # Try the stricter pattern first
            m = line_item_re.match(text)
            if m:
                desc = m.group(1).strip()
                qty_str = m.group(2)
                amount_str = m.group(3).replace(",", "")
                qty = float(qty_str) if qty_str else None
                try:
                    amount = float(amount_str)
                except ValueError:
                    continue
                unit_price = (amount / qty) if qty and qty > 0 else None
                items.append(
                    LineItem(
                        description=desc,
                        quantity=qty,
                        unit_price=unit_price,
                        amount=amount,
                    )
                )
                logger.debug("Line item (strict): '%s' → %.2f", desc, amount)
                continue

            # Fallback to loose pattern
            m = loose_re.match(text)
            if m:
                desc = m.group(1).strip()
                amount_str = m.group(2).replace(",", "")
                try:
                    amount = float(amount_str)
                except ValueError:
                    continue
                items.append(LineItem(description=desc, amount=amount))
                logger.debug("Line item (loose): '%s' → %.2f", desc, amount)

        logger.info("Extracted %d line items.", len(items))
        return items

    def extract_tax(self, texts: List[str]) -> Optional[float]:
        """Find tax / GST / VAT amount.

        Args:
            texts: OCR text lines.

        Returns:
            Tax amount as float, or ``None``.
        """
        # ── Pattern breakdown ──
        # (?:Tax|GST|VAT|Sales\s*Tax|Service\s*Tax|CGST|SGST|IGST)
        #     Common tax label keywords.
        # [\s:%]*
        #     Optional separator characters.
        # [€$£₹¥]?
        #     Optional currency symbol.
        # \s*
        #     Optional whitespace.
        # ([\d,]+\.?\d*)
        #     The numeric amount.
        tax_pattern = re.compile(
            r"(?:Tax|GST|VAT|Sales\s*Tax|Service\s*Tax|CGST|SGST|IGST)"
            r"[\s:%]*"
            r"[€$£₹¥]?\s*"
            r"([\d,]+\.?\d*)",
            re.IGNORECASE,
        )

        last_tax: Optional[float] = None

        for text in texts:
            match = tax_pattern.search(text)
            if match:
                amount_str = match.group(1).replace(",", "")
                try:
                    last_tax = float(amount_str)
                    logger.debug("Tax candidate: %.2f", last_tax)
                except ValueError:
                    continue

        if last_tax is not None:
            logger.info("Extracted tax: %.2f", last_tax)
        else:
            logger.debug("No tax amount found.")
        return last_tax

    def extract_subtotal(self, texts: List[str]) -> Optional[float]:
        """Find the pre-tax subtotal.

        Args:
            texts: OCR text lines.

        Returns:
            Subtotal as float, or ``None``.
        """
        # ── Pattern: "Subtotal" or "Sub Total" followed by a number ──
        subtotal_pattern = re.compile(
            r"(?:Sub\s*Total)"
            r"[\s:]*"
            r"[€$£₹¥]?\s*"
            r"([\d,]+\.?\d*)",
            re.IGNORECASE,
        )

        for text in texts:
            match = subtotal_pattern.search(text)
            if match:
                amount_str = match.group(1).replace(",", "")
                try:
                    subtotal = float(amount_str)
                    logger.info("Extracted subtotal: %.2f", subtotal)
                    return subtotal
                except ValueError:
                    continue

        logger.debug("No subtotal found.")
        return None

    def extract_invoice_number(self, texts: List[str]) -> Optional[str]:
        """Find the invoice / receipt number.

        Common formats:
            * ``Invoice #12345``
            * ``Inv No: ABC-2024-001``
            * ``Receipt No. 78901``
            * ``Bill No 456``

        Args:
            texts: OCR text lines.

        Returns:
            Invoice number string, or ``None``.
        """
        # ── Pattern breakdown ──
        # (?:Invoice|Inv|Receipt|Bill|Order|Ref)
        #     Label keywords.
        # [\s.]*
        #     Optional dots / spaces (e.g. "Inv." or "Invoice ")
        # (?:No|Number|#|Num)?
        #     Optional "No" / "Number" / "#" suffix.
        # [\s.:# -]*
        #     Separators between label and value.
        # ([A-Za-z0-9][A-Za-z0-9\-/]{2,20})
        #     The actual identifier — alphanumeric with dashes/slashes,
        #     between 3 and 21 characters long.
        inv_pattern = re.compile(
            r"(?:Invoice|Inv|Receipt|Bill|Order|Ref)"
            r"[\s.]*"
            r"(?:No|Number|#|Num)?"
            r"[\s.:# -]*"
            r"([A-Za-z0-9][A-Za-z0-9\-/]{2,20})",
            re.IGNORECASE,
        )

        for text in texts:
            match = inv_pattern.search(text)
            if match:
                inv_num = match.group(1).strip()
                logger.info("Extracted invoice number: '%s'", inv_num)
                return inv_num

        logger.debug("No invoice number found.")
        return None

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _safe(func, *args, label: str = "unknown", **kwargs):
        """Call *func* and return its result; on any exception return ``None``.

        This ensures that a failure in one field extraction never
        prevents the remaining fields from being attempted.

        Args:
            func: Callable to invoke.
            *args: Positional arguments forwarded to *func*.
            label: Human-readable name for logging.
            **kwargs: Keyword arguments forwarded to *func*.

        Returns:
            The return value of *func*, or ``None`` on error.
        """
        try:
            return func(*args, **kwargs)
        except Exception as exc:
            logger.warning("Field '%s' extraction failed: %s", label, exc)
            return None

    @staticmethod
    def _detect_currency(text: str) -> Optional[str]:
        """Scan raw text for the first recognised currency symbol.

        Args:
            text: Full OCR text blob.

        Returns:
            Single-character currency symbol, or ``None``.
        """
        symbols = _PARSER_CFG.get("currency_symbols", "$€£₹¥")
        for char in text:
            if char in symbols:
                return char
        return None
