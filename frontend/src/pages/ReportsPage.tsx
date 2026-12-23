import { useEffect, useState } from 'react';
import { Download, ExternalLink, FileDown, Loader2, ScanLine } from 'lucide-react';
import { downloadReportPdf, fetchHistory } from '../api/client';
import { Badge } from '../components/ui/Badge';
import { EmptyState } from '../components/ui/EmptyState';
import { ErrorBanner } from '../components/ui/ErrorBanner';
import { LoadingState } from '../components/ui/LoadingState';
import { PageHeader } from '../components/ui/PageHeader';
import type { PageKey } from '../constants/navigation';
import type { HistoryItem } from '../types/api';
import { formatBytes, formatTimestamp } from '../utils/format';

interface Props {
  onOpenReport: (id: string) => void;
  onNavigate: (page: PageKey) => void;
}

export function ReportsPage({ onOpenReport, onNavigate }: Props) {
  const [items, setItems] = useState<HistoryItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [busyId, setBusyId] = useState<string | null>(null);

  useEffect(() => {
    const load = async () => {
      setLoading(true);
      setError(null);
      try {
        const res = await fetchHistory({ limit: 50 });
        setItems(res.items);
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Failed to load reports.');
      } finally {
        setLoading(false);
      }
    };
    void load();
  }, []);

  const handleExport = async (item: HistoryItem) => {
    setBusyId(item.id);
    setError(null);
    try {
      await downloadReportPdf(item.id, item.filename);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'PDF export failed.');
    } finally {
      setBusyId(null);
    }
  };

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="Export Center"
        title="PDF Reports"
        description="Generate audit-ready explainable verification PDFs directly from persisted analysis records via ReportLab."
      />

      {error && <ErrorBanner message={error} onDismiss={() => setError(null)} />}

      <section className="dv-panel overflow-hidden">
        {loading ? (
          <LoadingState label="Loading exportable reports..." />
        ) : items.length === 0 ? (
          <EmptyState
            icon={FileDown}
            title="No verification reports available"
            description="Complete a document verification with history saving enabled to generate downloadable PDF reports."
            action={
              <button type="button" onClick={() => onNavigate('verify')} className="dv-btn-primary">
                <ScanLine className="h-4 w-4" /> Verify Document
              </button>
            }
          />
        ) : (
          <div className="divide-y divide-slate-100">
            {items.map((item) => {
              const isBusy = busyId === item.id;
              return (
                <div
                  key={item.id}
                  className="flex flex-col justify-between gap-4 px-5 py-4 transition hover:bg-slate-50/70 sm:flex-row sm:items-center"
                >
                  <div className="min-w-0 flex-1">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="truncate text-sm font-semibold text-slate-900">
                        {item.filename}
                      </span>
                      <Badge status={item.outcome} />
                      <Badge status={item.risk_level} />
                    </div>
                    <p className="mt-1 font-mono text-[11px] text-slate-500">
                      {formatTimestamp(item.created_at)} · {formatBytes(item.file_size_bytes)} ·{' '}
                      {item.extraction_source} · {item.sha256_hash.slice(0, 14)}…
                    </p>
                  </div>

                  <div className="flex shrink-0 items-center gap-2">
                    <button
                      type="button"
                      onClick={() => onOpenReport(item.id)}
                      className="dv-btn-secondary px-3 py-1.5 text-xs"
                    >
                      <ExternalLink className="h-3.5 w-3.5" /> Inspect
                    </button>
                    <button
                      type="button"
                      onClick={() => handleExport(item)}
                      disabled={isBusy}
                      className="dv-btn-primary px-3 py-1.5 text-xs"
                    >
                      {isBusy ? (
                        <>
                          <Loader2 className="h-3.5 w-3.5 animate-spin" /> Exporting…
                        </>
                      ) : (
                        <>
                          <Download className="h-3.5 w-3.5" /> Download PDF
                        </>
                      )}
                    </button>
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </section>
    </div>
  );
}
