export type { PageKey } from '../constants/navigation';
export type VerificationOutcome = 'VERIFIED' | 'SUSPICIOUS' | 'PENDING_REVIEW' | 'INCONCLUSIVE';
export type RiskLevel = 'LOW' | 'MEDIUM' | 'HIGH' | 'CRITICAL' | 'INCONCLUSIVE';

export interface RuntimeCapabilities {
  models_loaded: {
    forgery_detector: boolean;
    expense_categorizer: boolean;
    anomaly_detector: boolean;
  };
  models_ready: {
    forgery_detector: boolean;
    expense_categorizer: boolean;
    anomaly_detector: boolean;
  };
  engines: {
    ela_forensics: boolean;
    pdf_text_extraction: boolean;
    image_ocr: string | null;
    scanned_pdf_ocr: boolean;
    pdf_report_export: boolean;
    fuzzy_comparison: boolean;
  };
  packages: Record<string, boolean>;
  upload_limits: {
    max_upload_size_mb: number;
    allowed_extensions: string[];
  };
}

export interface Preferences {
  ela_quality: number;
  ela_scale: number;
  ocr_confidence_threshold: number;
  include_heatmap: boolean;
  report_include_raw_text: boolean;
  auto_save_history: boolean;
}

export interface ElaRegion {
  grid_row: number;
  grid_col: number;
  region_label: string;
  bbox_normalized: [number, number, number, number];
  mean_intensity: number;
  std_intensity: number;
  z_score: number;
  note: string;
}

export interface ElaForensics {
  status: 'completed' | 'not_applicable' | 'error';
  method?: string;
  disclaimer?: string;
  reason?: string;
  quality: number;
  scale: number;
  statistics: {
    mean_error_intensity: number;
    std_error_intensity: number;
    max_error_intensity: number;
    p95_error_intensity: number;
    high_variance_pixel_ratio: number;
    grid_mean_intensity: number;
    grid_std_intensity: number;
  } | null;
  suspicious_regions: ElaRegion[];
  ela_image_base64: string | null;
}

export interface DeterministicCheck {
  id: string;
  category: string;
  label: string;
  status: 'pass' | 'fail' | 'warning' | 'unavailable' | 'not_applicable';
  detail: string;
}

export interface LineItem {
  description: string;
  quantity: number | null;
  unit_price: number | null;
  total_price: number | null;
}

export interface ExtractedInvoiceData {
  vendor_name: string | null;
  date: string | null;
  invoice_number: string | null;
  line_items: LineItem[];
  subtotal: number | null;
  tax: number | null;
  total_amount: number | null;
  currency: string | null;
  raw_text: string;
  ocr_confidence: number;
  processing_time_ms: number;
}

export interface PipelineStageSummary {
  id: string;
  label: string;
  status: 'completed' | 'unavailable' | 'not_applicable' | 'error' | 'empty';
  requires_model: boolean;
  summary: string;
}

export interface ExplainableReport {
  id?: string;
  filename: string;
  timestamp: string;
  outcome: VerificationOutcome;
  risk_level: RiskLevel;
  risk_score: number | null;
  risk_score_available: boolean;
  inconclusive_reason?: string | null;
  pipeline_summary?: PipelineStageSummary[];
  document_metadata: {
    filename: string;
    extension: string;
    size_bytes: number;
    content_type: string | null;
    sha256: string;
    image_width: number | null;
    image_height: number | null;
    image_mode: string | null;
    page_count?: number;
  };
  forgery_analysis: {
    status: 'completed' | 'unavailable' | 'not_applicable' | 'error';
    is_forged: boolean | null;
    confidence: number | null;
    forgery_probability: number | null;
    prediction_label: string;
    heatmap_base64: string | null;
    processing_time_ms: number;
    reason: string | null;
  };
  ela_forensics: ElaForensics;
  extraction_metadata: {
    status: 'completed' | 'unavailable' | 'empty' | 'error';
    source: string;
    is_deterministic_text: boolean;
    ocr_confidence: number | null;
    page_count: number | null;
    reason: string | null;
    processing_time_ms: number;
  };
  extracted_data: ExtractedInvoiceData;
  expense_analysis: {
    status: 'completed' | 'unavailable';
    category: string | null;
    confidence: number | null;
    all_probabilities: Record<string, number>;
    reason: string | null;
  };
  anomaly_analysis: {
    status: 'completed' | 'unavailable';
    is_anomaly: boolean | null;
    anomaly_score: number | null;
    reasons: string[];
    reason: string | null;
  };
  deterministic_checks: DeterministicCheck[];
  recommendations: string[];
  total_processing_time_ms: number;
}

export interface FullAnalysisApiResponse {
  id?: string;
  filename: string;
  timestamp: string;
  outcome?: VerificationOutcome;
  risk_level: RiskLevel;
  risk_score: number;
  risk_score_available: boolean;
  explainable_report?: ExplainableReport;
}

export interface HistoryItem {
  id: string;
  filename: string;
  file_extension: string;
  file_size_bytes: number;
  sha256_hash: string;
  outcome: VerificationOutcome;
  risk_level: RiskLevel;
  risk_score: number | null;
  processing_time_ms: number;
  forgery_status: string;
  extraction_source: string;
  vendor_name: string | null;
  total_amount: number | null;
  currency: string | null;
  created_at: string;
}

export interface HistoryResponse {
  total: number;
  limit: number;
  offset: number;
  items: HistoryItem[];
}

export interface DashboardStats {
  total_documents: number;
  verified_documents: number;
  suspicious_documents: number;
  pending_reviews: number;
  comparisons_run: number;
  avg_processing_time_ms: number | null;
  risk_distribution: Record<string, number>;
  daily_activity: Array<{
    date: string;
    count: number;
    verified: number;
    suspicious: number;
    review: number;
  }>;
  recent_activity: HistoryItem[];
  runtime: RuntimeCapabilities;
}

export interface FieldComparison {
  field_key: string;
  field_label: string;
  doc_a_value: string | null;
  doc_b_value: string | null;
  status: 'matched' | 'inconsistent' | 'mismatched' | 'missing';
  similarity_score: number | null;
  note: string;
}

export interface ComparisonResult {
  id?: string;
  timestamp: string;
  overall_status: 'CONSISTENT' | 'NEEDS_REVIEW' | 'DISCREPANCIES_FOUND' | 'INSUFFICIENT_DATA';
  summary_text: string;
  document_a: {
    filename: string;
    extraction_status: string;
    extraction_source: string;
    ocr_confidence: number | null;
    reason: string | null;
    fields_extracted_count: number;
  };
  document_b: {
    filename: string;
    extraction_status: string;
    extraction_source: string;
    ocr_confidence: number | null;
    reason: string | null;
    fields_extracted_count: number;
  };
  summary: {
    comparable_fields: number;
    matched: number;
    inconsistent: number;
    mismatched: number;
    missing: number;
    missing_one_side: number;
    match_percentage: number | null;
  };
  field_comparisons: FieldComparison[];
  processing_time_ms: number;
}

export interface ComparisonSummaryItem {
  id: string;
  doc_a_filename: string;
  doc_b_filename: string;
  overall_status: string;
  match_percentage: number | null;
  matched_count: number;
  inconsistent_count: number;
  mismatched_count: number;
  missing_count: number;
  created_at: string;
}
