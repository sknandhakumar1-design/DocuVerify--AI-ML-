"""
DocuGuard AI - Pydantic Schemas (Request/Response Models)
=========================================================

These schemas define the exact shape of data going INTO and
coming OUT OF our API endpoints. FastAPI uses these for:
- Automatic request validation
- Auto-generated API documentation (Swagger/OpenAPI)
- Response serialization

Think of schemas as "contracts" — they guarantee that the
client and server agree on the data format.
"""

from datetime import datetime
from typing import Dict, List, Optional, Union
from pydantic import BaseModel, Field


# ============================================================
# Forgery Detection Schemas
# ============================================================

class ForgeryResult(BaseModel):
    """Response from the forgery detection endpoint."""
    
    is_forged: bool = Field(
        ...,
        description="Whether the document is predicted to be forged/tampered",
    )
    confidence: float = Field(
        ...,
        ge=0.0, le=1.0,
        description="Model confidence in the prediction (0.0 to 1.0)",
    )
    forgery_probability: float = Field(
        ...,
        ge=0.0, le=1.0,
        description="Probability that the document is forged",
    )
    prediction_label: str = Field(
        ...,
        description="Human-readable label: 'Authentic' or 'Tampered'",
    )
    heatmap_base64: Optional[str] = Field(
        None,
        description="Grad-CAM heatmap as base64-encoded PNG (shows WHERE tampering was detected)",
    )
    processing_time_ms: float = Field(
        ...,
        description="Time taken for inference in milliseconds",
    )


# ============================================================
# OCR / Invoice Schemas
# ============================================================

class LineItem(BaseModel):
    """A single line item extracted from an invoice."""
    
    description: str = Field(..., description="Item description")
    quantity: Optional[float] = Field(None, description="Item quantity")
    unit_price: Optional[float] = Field(None, description="Price per unit")
    total_price: Optional[float] = Field(None, description="Total price for this item")


class InvoiceData(BaseModel):
    """Structured data extracted from an invoice/receipt image."""
    
    vendor_name: Optional[str] = Field(None, description="Business/vendor name")
    date: Optional[str] = Field(None, description="Invoice/receipt date")
    invoice_number: Optional[str] = Field(None, description="Invoice or receipt number")
    line_items: List[LineItem] = Field(
        default_factory=list,
        description="Extracted line items",
    )
    subtotal: Optional[float] = Field(None, description="Subtotal amount")
    tax: Optional[float] = Field(None, description="Tax amount (GST/VAT)")
    total_amount: Optional[float] = Field(None, description="Total amount")
    currency: Optional[str] = Field(default=None, description="Detected currency symbol (None if not found)")
    raw_text: str = Field(default="", description="Full raw OCR text")
    ocr_confidence: float = Field(
        default=0.0,
        ge=0.0, le=1.0,
        description="Average OCR confidence score",
    )
    processing_time_ms: float = Field(
        default=0.0,
        description="Time taken for OCR processing in milliseconds",
    )


# ============================================================
# Expense Analysis Schemas
# ============================================================

class ExpenseCategory(BaseModel):
    """Expense categorization result."""
    
    category: str = Field(..., description="Predicted expense category")
    confidence: float = Field(
        ...,
        ge=0.0, le=1.0,
        description="Classification confidence",
    )
    all_probabilities: Dict[str, float] = Field(
        default_factory=dict,
        description="Probabilities for all categories",
    )


class AnomalyResult(BaseModel):
    """Anomaly detection result for a transaction."""
    
    is_anomaly: bool = Field(
        ...,
        description="Whether the transaction is flagged as anomalous",
    )
    anomaly_score: float = Field(
        ...,
        description="Anomaly score (higher = more anomalous)",
    )
    reasons: List[str] = Field(
        default_factory=list,
        description="Human-readable reasons for the anomaly flag",
    )


class ExpenseAnalysisResult(BaseModel):
    """Combined expense analysis result (categorization + anomaly detection)."""
    
    invoice_data: InvoiceData = Field(
        ..., description="Extracted invoice data from OCR",
    )
    category: ExpenseCategory = Field(
        ..., description="Expense categorization result",
    )
    anomaly: AnomalyResult = Field(
        ..., description="Anomaly detection result",
    )
    processing_time_ms: float = Field(
        default=0.0,
        description="Total processing time in milliseconds",
    )


# ============================================================
# Full Pipeline Schema
# ============================================================

class FullAnalysisReport(BaseModel):
    """
    Complete analysis report combining ALL modules.
    
    This is the response from the /api/v1/full-analysis endpoint,
    which runs forgery detection + OCR + expense analysis on a
    single document image.
    """
    
    # Document info
    filename: str = Field(..., description="Uploaded filename")
    timestamp: str = Field(
        default_factory=lambda: datetime.now().isoformat(),
        description="Analysis timestamp",
    )
    
    # Module results
    forgery: ForgeryResult = Field(
        ..., description="Document forgery detection result",
    )
    invoice: InvoiceData = Field(
        ..., description="Extracted invoice/receipt data",
    )
    expense: ExpenseCategory = Field(
        ..., description="Expense categorization",
    )
    anomaly: AnomalyResult = Field(
        ..., description="Transaction anomaly detection",
    )
    
    # Summary
    risk_level: str = Field(
        ...,
        description="Overall risk level: LOW, MEDIUM, HIGH, CRITICAL, INCONCLUSIVE",
    )
    risk_score: float = Field(
        ...,
        ge=0.0, le=1.0,
        description="Combined risk score (0=safe, 1=high risk)",
    )
    recommendations: List[str] = Field(
        default_factory=list,
        description="Actionable recommendations based on analysis",
    )
    total_processing_time_ms: float = Field(
        default=0.0,
        description="Total end-to-end processing time in milliseconds",
    )
    # Extended DocuVerify fields (optional for backward compatibility)
    id: Optional[str] = Field(None, description="Persisted verification record ID")
    outcome: Optional[str] = Field(
        None,
        description="VERIFIED, SUSPICIOUS, PENDING_REVIEW, or INCONCLUSIVE",
    )
    risk_score_available: bool = Field(
        default=False,
        description="True only when an ML model produced the risk score",
    )
    explainable_report: Optional[Dict[str, Union[str, int, float, bool, list, dict, None]]] = Field(
        None,
        description="Structured explainable verification payload with ELA forensics and deterministic rules",
    )


# ============================================================
# Health Check
# ============================================================

class HealthResponse(BaseModel):
    """API health check response."""
    
    status: str = Field(default="healthy", description="API status")
    version: str = Field(default="1.0.0", description="API version")
    models_loaded: Dict[str, bool] = Field(
        default_factory=dict,
        description="Status of each loaded model",
    )
    runtime: Optional[Dict[str, object]] = Field(
        default=None,
        description="Live runtime engine & dependency diagnostics",
    )


# ============================================================
# Preferences Schema
# ============================================================

class PreferencesUpdate(BaseModel):
    """Validated user-configurable application preferences."""

    ela_quality: Optional[int] = Field(None, ge=1, le=95)
    ela_scale: Optional[int] = Field(None, ge=1, le=40)
    ocr_confidence_threshold: Optional[float] = Field(None, ge=0.0, le=1.0)
    include_heatmap: Optional[bool] = None
    report_include_raw_text: Optional[bool] = None
    auto_save_history: Optional[bool] = None
