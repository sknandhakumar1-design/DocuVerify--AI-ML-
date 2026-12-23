import { useEffect, useState } from 'react';
import { GitCompareArrows, Loader2 } from 'lucide-react';
import {
  compareTwoDocuments,
  fetchComparisonById,
  fetchComparisons,
} from '../api/client';
import { ComparisonTable } from '../components/comparison/ComparisonTable';
import { Badge } from '../components/ui/Badge';
import { ErrorBanner } from '../components/ui/ErrorBanner';
import { PageHeader } from '../components/ui/PageHeader';
import { DocumentPreview } from '../components/verification/DocumentPreview';
import { FileDropzone } from '../components/verification/FileDropzone';
import type { ComparisonResult, ComparisonSummaryItem } from '../types/api';
import { formatTimestamp } from '../utils/format';

interface Props {
  maxUploadSizeMb: number;
}

export function ComparePage({ maxUploadSizeMb }: Props) {
  const [fileA, setFileA] = useState<File | null>(null);
  const [fileB, setFileB] = useState<File | null>(null);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<ComparisonResult | null>(null);
  const [filter, setFilter] = useState<'all' | 'issues' | 'matched' | 'missing'>('all');
  const [history, setHistory] = useState<ComparisonSummaryItem[]>([]);

  const loadHistory = async () => {
    try {
      const data = await fetchComparisons();
      setHistory(data.items);
    } catch {
      // Non-blocking
    }
  };

  useEffect(() => {
    void loadHistory();
  }, []);

  const handleCompare = async () => {
    if (!fileA || !fileB) return;
    setRunning(true);
    setError(null);
    try {
      const res = await compareTwoDocuments(fileA, fileB);
      setResult(res);
      setFilter('all');
      void loadHistory();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Comparison failed.');
    } finally {
      setRunning(false);
    }
  };

  const openSaved = async (id: string) => {
    setError(null);
    try {
      setResult(await fetchComparisonById(id));
      setFilter('all');
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load comparison.');
    }
  };

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="Cross-Document Audit"
        title="Compare Documents"
        description="Compare two related documents (e.g. purchase order vs. invoice, ID vs. application form) using the shared extraction pipeline and RapidFuzz matching."
      />

      {/* Side-by-side upload desk */}
      <section className="dv-panel space-y-5 p-6">
        <div className="grid grid-cols-1 gap-5 md:grid-cols-2">
          <div className="space-y-3">
            <label className="dv-eyebrow block text-slate-600">Document A · Reference</label>
            <FileDropzone
              compact
              label="Drop reference document"
              file={fileA}
              onFileSelect={setFileA}
              maxSizeMb={maxUploadSizeMb}
              disabled={running}
            />
            {fileA && <DocumentPreview file={fileA} title="Reference Preview" compact />}
          </div>
          <div className="space-y-3">
            <label className="dv-eyebrow block text-slate-600">Document B · Submitted</label>
            <FileDropzone
              compact
              label="Drop submitted document"
              file={fileB}
              onFileSelect={setFileB}
              maxSizeMb={maxUploadSizeMb}
              disabled={running}
            />
            {fileB && <DocumentPreview file={fileB} title="Submitted Preview" compact />}
          </div>
        </div>

        {error && <ErrorBanner message={error} onDismiss={() => setError(null)} />}

        <div className="flex justify-end border-t border-slate-100 pt-4">
          <button
            type="button"
            onClick={handleCompare}
            disabled={!fileA || !fileB || running}
            className="dv-btn-primary"
          >
            {running ? (
              <>
                <Loader2 className="h-4 w-4 animate-spin" /> Comparing...
              </>
            ) : (
              <>
                <GitCompareArrows className="h-4 w-4" /> Run Consistency Check
              </>
            )}
          </button>
        </div>
      </section>

      {/* Comparison Results */}
      {result && (
        <div className="space-y-5">
          <section className="dv-panel p-5">
            <div className="flex flex-col justify-between gap-4 md:flex-row md:items-center">
              <div className="space-y-1.5">
                <div className="flex flex-wrap items-center gap-2.5">
                  <Badge status={result.overall_status} size="md" />
                  <span className="font-mono text-[11px] text-slate-500">
                    {result.processing_time_ms.toFixed(1)} ms
                  </span>
                </div>
                <p className="text-sm font-medium text-slate-800">{result.summary_text}</p>
                <p className="font-mono text-[11px] text-slate-500">
                  A: {result.document_a.filename} ({result.document_a.extraction_source}) · B:{' '}
                  {result.document_b.filename} ({result.document_b.extraction_source})
                </p>
              </div>
              <div className="grid grid-cols-4 gap-4 border-t border-slate-200 pt-3 text-center md:border-l md:border-t-0 md:pl-6 md:pt-0">
                <div>
                  <div className="font-mono text-xl font-semibold tabular-nums text-emerald-700">
                    {result.summary.matched}
                  </div>
                  <div className="text-[10px] font-medium uppercase tracking-wider text-slate-500">
                    Matched
                  </div>
                </div>
                <div>
                  <div className="font-mono text-xl font-semibold tabular-nums text-amber-700">
                    {result.summary.inconsistent}
                  </div>
                  <div className="text-[10px] font-medium uppercase tracking-wider text-slate-500">
                    Review
                  </div>
                </div>
                <div>
                  <div className="font-mono text-xl font-semibold tabular-nums text-rose-700">
                    {result.summary.mismatched}
                  </div>
                  <div className="text-[10px] font-medium uppercase tracking-wider text-slate-500">
                    Mismatch
                  </div>
                </div>
                <div>
                  <div className="font-mono text-xl font-semibold tabular-nums text-slate-900">
                    {result.summary.match_percentage !== null
                      ? `${result.summary.match_percentage}%`
                      : 'N/A'}
                  </div>
                  <div className="text-[10px] font-medium uppercase tracking-wider text-slate-500">
                    Match
                  </div>
                </div>
              </div>
            </div>
          </section>

          <ComparisonTable
            fields={result.field_comparisons}
            filter={filter}
            onFilterChange={setFilter}
          />
        </div>
      )}

      {/* Saved comparison runs */}
      {history.length > 0 && (
        <section className="dv-panel overflow-hidden">
          <div className="border-b border-slate-200/80 px-5 py-3.5">
            <h2 className="text-sm font-semibold text-slate-900">Recent Comparisons</h2>
          </div>
          <div className="divide-y divide-slate-100">
            {history.slice(0, 6).map((item) => (
              <button
                key={item.id}
                type="button"
                onClick={() => openSaved(item.id)}
                className="flex w-full items-center justify-between gap-4 px-5 py-3 text-left text-xs transition hover:bg-slate-50"
              >
                <div className="min-w-0 flex-1">
                  <div className="truncate font-medium text-slate-900">
                    {item.doc_a_filename} <span className="text-slate-400">vs.</span>{' '}
                    {item.doc_b_filename}
                  </div>
                  <div className="mt-0.5 text-[11px] text-slate-500">
                    {formatTimestamp(item.created_at)}
                  </div>
                </div>
                <div className="flex items-center gap-3">
                  <span className="font-mono tabular-nums text-slate-600">
                    {item.match_percentage !== null ? `${item.match_percentage}%` : 'N/A'}
                  </span>
                  <Badge status={item.overall_status} />
                </div>
              </button>
            ))}
          </div>
        </section>
      )}
    </div>
  );
}
