import { useState } from 'react';
import {
  AlertTriangle,
  ArrowLeft,
  Check,
  Copy,
  Download,
  FileText,
  Loader2,
} from 'lucide-react';
import { downloadReportPdf } from '../api/client';
import { ChecksPanel } from '../components/reports/ChecksPanel';
import { ElaForensicsPanel } from '../components/reports/ElaForensicsPanel';
import { ExtractedFieldsPanel } from '../components/reports/ExtractedFieldsPanel';
import { MlPredictionsPanel } from '../components/reports/MlPredictionsPanel';
import { Badge } from '../components/ui/Badge';
import { EmptyState } from '../components/ui/EmptyState';
import { ErrorBanner } from '../components/ui/ErrorBanner';
import { PageHeader } from '../components/ui/PageHeader';
import type { ExplainableReport } from '../types/api';
import { formatBytes, formatTimestamp } from '../utils/format';

interface Props {
  report: ExplainableReport | null;
  onBackToVerify: () => void;
}

export function ResultsPage({ report, onBackToVerify }: Props) {
  const [downloading, setDownloading] = useState(false);
  const [pdfError, setPdfError] = useState<string | null>(null);
  const [copiedHash, setCopiedHash] = useState(false);

  if (!report) {
    return (
      <div className="dv-panel">
        <EmptyState
          icon={FileText}
          title="No active verification report"
          description="Verify a document or select a saved record from History or PDF Reports to inspect its explainable forensic breakdown."
          action={
            <button type="button" onClick={onBackToVerify} className="dv-btn-primary">
              Verify a Document
            </button>
          }
        />
      </div>
    );
  }

  const handleDownloadPdf = async () => {
    if (!report.id) return;
    setDownloading(true);
    setPdfError(null);
    try {
      await downloadReportPdf(report.id, report.filename);
    } catch (err) {
      setPdfError(err instanceof Error ? err.message : 'PDF download failed.');
    } finally {
      setDownloading(false);
    }
  };

  const handleCopyHash = async () => {
    try {
      await navigator.clipboard.writeText(report.document_metadata.sha256);
      setCopiedHash(true);
      setTimeout(() => setCopiedHash(false), 1800);
    } catch {
      // Clipboard API unavailable
    }
  };

  const bannerTone =
    report.outcome === 'VERIFIED'
      ? 'border-emerald-200 bg-emerald-50/70'
      : report.outcome === 'SUSPICIOUS'
      ? 'border-rose-200 bg-rose-50/70'
      : report.outcome === 'PENDING_REVIEW'
      ? 'border-amber-200 bg-amber-50/70'
      : 'border-slate-200 bg-slate-100/70';

  const {
    document_metadata: meta,
    forgery_analysis: forgery,
    ela_forensics: ela,
    extraction_metadata: extMeta,
    extracted_data: inv,
    expense_analysis: expense,
    anomaly_analysis: anomaly,
    deterministic_checks: checks,
  } = report;

  return (
    <div className="space-y-6">
      <div>
        <button
          type="button"
          onClick={onBackToVerify}
          className="mb-2 inline-flex items-center gap-1 text-xs font-medium text-slate-500 transition hover:text-brand-700"
        >
          <ArrowLeft className="h-3.5 w-3.5" /> Verify another document
        </button>
        <PageHeader
          eyebrow="Explainable Verification Report"
          title={report.filename}
          description={`Processed ${formatTimestamp(report.timestamp)} · ${report.total_processing_time_ms.toFixed(1)} ms end-to-end`}
          actions={
            <div className="flex flex-col items-end gap-1">
              <button
                type="button"
                onClick={handleDownloadPdf}
                disabled={!report.id || downloading}
                title={
                  !report.id
                    ? 'Enable history saving in Settings to export PDF reports'
                    : undefined
                }
                className="dv-btn-primary"
              >
                {downloading ? (
                  <>
                    <Loader2 className="h-4 w-4 animate-spin" /> Exporting PDF...
                  </>
                ) : (
                  <>
                    <Download className="h-4 w-4" /> Export PDF Report
                  </>
                )}
              </button>
              {!report.id && (
                <span className="text-[11px] text-amber-800">
                  Enable history saving in Settings to export PDF.
                </span>
              )}
            </div>
          }
        />
      </div>

      {pdfError && <ErrorBanner message={pdfError} onDismiss={() => setPdfError(null)} />}

      {/* Outcome Verdict Strip */}
      <section className={`rounded-[10px] border p-5 ${bannerTone}`}>
        <div className="flex flex-col justify-between gap-4 md:flex-row md:items-center">
          <div className="space-y-2">
            <div className="flex flex-wrap items-center gap-2">
              <Badge status={report.outcome} size="md" />
              <Badge status={report.risk_level} size="md" />
            </div>
            <p className="text-sm font-medium text-slate-800">
              {report.inconclusive_reason ||
                report.recommendations[0] ||
                'Verification completed.'}
            </p>
          </div>

          <div className="flex gap-6 border-t border-slate-300/50 pt-3 md:border-l md:border-t-0 md:pl-6 md:pt-0">
            <div>
              <div className="dv-eyebrow">ML Risk Score</div>
              <div className="mt-1 font-mono text-xl font-semibold tabular-nums text-slate-900">
                {report.risk_score_available && report.risk_score !== null
                  ? `${(report.risk_score * 100).toFixed(1)}%`
                  : 'N/A'}
              </div>
              {!report.risk_score_available && (
                <div className="text-[10px] text-slate-500">No ML model executed</div>
              )}
            </div>
            <div>
              <div className="dv-eyebrow">Rule Checks</div>
              <div className="mt-1 font-mono text-xl font-semibold tabular-nums text-slate-900">
                {checks.filter((c) => c.status === 'pass').length}/{checks.length}
              </div>
              <div className="text-[10px] text-slate-500">passed</div>
            </div>
          </div>
        </div>
      </section>

      {/* 6-Stage Execution Breakdown */}
      {report.pipeline_summary && report.pipeline_summary.length > 0 && (
        <section className="dv-panel p-5">
          <div className="mb-3.5 flex flex-wrap items-center justify-between gap-2">
            <h2 className="text-sm font-semibold text-slate-900">
              Verification Execution Breakdown
            </h2>
            <span className="font-mono text-[10px] text-slate-500">
              {report.pipeline_summary.filter((s) => s.status === 'completed').length}/
              {report.pipeline_summary.length} STAGES EXECUTED
            </span>
          </div>
          <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2 lg:grid-cols-3">
            {report.pipeline_summary.map((stage) => (
              <div
                key={stage.id}
                className="rounded-lg border border-slate-200/80 bg-slate-50/50 p-3"
              >
                <div className="flex items-start justify-between gap-2">
                  <div>
                    <div className="text-xs font-semibold text-slate-900">{stage.label}</div>
                    {stage.requires_model && stage.status !== 'completed' && (
                      <div className="mt-0.5 font-mono text-[10px] text-amber-700">
                        REQUIRES TRAINED WEIGHTS
                      </div>
                    )}
                  </div>
                  <Badge status={stage.status} />
                </div>
                <p className="mt-1.5 text-[11px] leading-relaxed text-slate-600">
                  {stage.summary}
                </p>
              </div>
            ))}
          </div>
        </section>
      )}

      {/* Metadata Bar */}
      <section className="dv-panel p-5">
        <div className="mb-3 dv-eyebrow">Document Integrity Metadata</div>
        <dl className="grid grid-cols-1 gap-4 text-xs sm:grid-cols-2 lg:grid-cols-4">
          <div>
            <dt className="text-slate-500">Format & Size</dt>
            <dd className="mt-0.5 font-mono font-medium text-slate-900">
              {meta.extension.toUpperCase()} · {formatBytes(meta.size_bytes)}
            </dd>
          </div>
          <div>
            <dt className="text-slate-500">Dimensions / Pages</dt>
            <dd className="mt-0.5 font-mono font-medium text-slate-900">
              {meta.image_width && meta.image_height
                ? `${meta.image_width} × ${meta.image_height} px`
                : meta.page_count
                ? `${meta.page_count} page(s)`
                : 'N/A'}
            </dd>
          </div>
          <div>
            <dt className="text-slate-500">Extraction Source</dt>
            <dd className="mt-0.5 font-mono font-medium text-slate-900">{extMeta.source}</dd>
          </div>
          <div className="sm:col-span-2 lg:col-span-1">
            <dt className="text-slate-500">SHA-256 Digest</dt>
            <dd className="mt-0.5 flex items-center gap-1.5 font-mono text-[11px] text-slate-700">
              <span className="truncate">{meta.sha256.slice(0, 18)}…</span>
              <button
                type="button"
                onClick={handleCopyHash}
                className="shrink-0 rounded p-0.5 text-slate-400 hover:bg-slate-100 hover:text-slate-700"
                title="Copy full SHA-256 digest"
                aria-label="Copy SHA-256 digest"
              >
                {copiedHash ? (
                  <Check className="h-3.5 w-3.5 text-emerald-600" />
                ) : (
                  <Copy className="h-3.5 w-3.5" />
                )}
              </button>
            </dd>
          </div>
        </dl>
      </section>

      {/* Modular Evidence Panels */}
      <MlPredictionsPanel forgery={forgery} expense={expense} anomaly={anomaly} />
      <ElaForensicsPanel ela={ela} />

      <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
        <ExtractedFieldsPanel meta={extMeta} invoice={inv} />
        <ChecksPanel checks={checks} />
      </div>

      {/* Audit Recommendations */}
      <section className="dv-panel p-5">
        <h2 className="mb-3 flex items-center gap-2 text-sm font-semibold text-slate-900">
          <AlertTriangle className="h-4 w-4 text-amber-600" />
          Audit Recommendations
        </h2>
        <ul className="space-y-2 text-xs leading-relaxed text-slate-700">
          {report.recommendations.map((rec, i) => (
            <li key={i} className="flex items-start gap-2.5">
              <span className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full bg-brand-600" />
              <span>{rec}</span>
            </li>
          ))}
        </ul>
      </section>
    </div>
  );
}
