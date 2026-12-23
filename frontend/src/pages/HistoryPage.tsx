import { useCallback, useEffect, useMemo, useState } from 'react';
import {
  ArrowDown,
  ArrowUp,
  ArrowUpDown,
  Download,
  History,
  Loader2,
  Search,
  Trash2,
} from 'lucide-react';
import { deleteVerification, downloadReportPdf, fetchHistory } from '../api/client';
import { Badge } from '../components/ui/Badge';
import { EmptyState } from '../components/ui/EmptyState';
import { ErrorBanner } from '../components/ui/ErrorBanner';
import { LoadingState } from '../components/ui/LoadingState';
import { PageHeader } from '../components/ui/PageHeader';
import type { HistoryItem } from '../types/api';
import { formatBytes, formatTimestamp } from '../utils/format';

interface Props {
  onOpenReport: (id: string) => void;
}

type SortKey = 'created_at' | 'filename' | 'outcome' | 'risk_level' | 'file_size_bytes';

export function HistoryPage({ onOpenReport }: Props) {
  const [items, setItems] = useState<HistoryItem[]>([]);
  const [total, setTotal] = useState(0);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [search, setSearch] = useState('');
  const [outcome, setOutcome] = useState('ALL');
  const [riskLevel, setRiskLevel] = useState('ALL');
  const [sortKey, setSortKey] = useState<SortKey>('created_at');
  const [sortDir, setSortDir] = useState<'asc' | 'desc'>('desc');
  const [busyId, setBusyId] = useState<string | null>(null);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await fetchHistory({
        search: search.trim() || undefined,
        outcome,
        risk_level: riskLevel,
        limit: 100,
      });
      setItems(data.items);
      setTotal(data.total);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load history.');
    } finally {
      setLoading(false);
    }
  }, [search, outcome, riskLevel]);

  useEffect(() => {
    const timer = setTimeout(() => {
      void load();
    }, 180);
    return () => clearTimeout(timer);
  }, [load]);

  const sortedItems = useMemo(() => {
    const copy = [...items];
    copy.sort((a, b) => {
      let cmp = 0;
      if (sortKey === 'file_size_bytes') {
        cmp = a.file_size_bytes - b.file_size_bytes;
      } else {
        cmp = String(a[sortKey] || '').localeCompare(String(b[sortKey] || ''));
      }
      return sortDir === 'asc' ? cmp : -cmp;
    });
    return copy;
  }, [items, sortKey, sortDir]);

  const toggleSort = (key: SortKey) => {
    if (sortKey === key) {
      setSortDir((d) => (d === 'asc' ? 'desc' : 'asc'));
    } else {
      setSortKey(key);
      setSortDir(key === 'created_at' ? 'desc' : 'asc');
    }
  };

  const renderSortIcon = (key: SortKey) => {
    if (sortKey !== key) return <ArrowUpDown className="h-3 w-3 text-slate-400" />;
    return sortDir === 'asc' ? (
      <ArrowUp className="h-3 w-3 text-brand-700" />
    ) : (
      <ArrowDown className="h-3 w-3 text-brand-700" />
    );
  };

  const handleDelete = async (id: string) => {
    setBusyId(id);
    setError(null);
    try {
      await deleteVerification(id);
      await load();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Delete failed.');
    } finally {
      setBusyId(null);
    }
  };

  const handlePdf = async (item: HistoryItem) => {
    setBusyId(item.id);
    setError(null);
    try {
      await downloadReportPdf(item.id, item.filename);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'PDF download failed.');
    } finally {
      setBusyId(null);
    }
  };

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="Audit Trail"
        title="Verification History"
        description={`Search, sort, filter, export, or remove persisted verification records (${total} total).`}
      />

      {/* Filter Bar */}
      <section className="dv-panel flex flex-col gap-3 p-4 md:flex-row md:items-center">
        <div className="relative flex-1">
          <Search className="pointer-events-none absolute left-3 top-2.5 h-4 w-4 text-slate-400" />
          <input
            type="search"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="Search filename, vendor, or SHA-256..."
            aria-label="Search verification history"
            className="dv-input pl-9"
          />
        </div>
        <select
          value={outcome}
          onChange={(e) => setOutcome(e.target.value)}
          aria-label="Filter by outcome"
          className="dv-input md:w-48"
        >
          <option value="ALL">All Outcomes</option>
          <option value="VERIFIED">Verified</option>
          <option value="SUSPICIOUS">Suspicious</option>
          <option value="PENDING_REVIEW">Pending Review</option>
          <option value="INCONCLUSIVE">Inconclusive</option>
        </select>
        <select
          value={riskLevel}
          onChange={(e) => setRiskLevel(e.target.value)}
          aria-label="Filter by risk level"
          className="dv-input md:w-44"
        >
          <option value="ALL">All Risk Levels</option>
          <option value="LOW">Low</option>
          <option value="MEDIUM">Medium</option>
          <option value="HIGH">High</option>
          <option value="CRITICAL">Critical</option>
          <option value="INCONCLUSIVE">Inconclusive</option>
        </select>
      </section>

      {error && <ErrorBanner message={error} onDismiss={() => setError(null)} />}

      <section className="dv-panel overflow-hidden">
        {loading && items.length === 0 ? (
          <LoadingState label="Loading verification records..." />
        ) : sortedItems.length === 0 ? (
          <EmptyState
            icon={History}
            title="No matching verification records"
            description="Adjust your search query or filters, or verify a new document to populate the audit trail."
          />
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full min-w-[760px] text-left text-xs">
              <thead className="dv-table-head">
                <tr>
                  <th className="px-5 py-3">
                    <button
                      type="button"
                      onClick={() => toggleSort('filename')}
                      className="inline-flex items-center gap-1 hover:text-slate-900"
                    >
                      Document {renderSortIcon('filename')}
                    </button>
                  </th>
                  <th className="px-4 py-3">
                    <button
                      type="button"
                      onClick={() => toggleSort('outcome')}
                      className="inline-flex items-center gap-1 hover:text-slate-900"
                    >
                      Outcome {renderSortIcon('outcome')}
                    </button>
                  </th>
                  <th className="px-4 py-3">
                    <button
                      type="button"
                      onClick={() => toggleSort('risk_level')}
                      className="inline-flex items-center gap-1 hover:text-slate-900"
                    >
                      Risk {renderSortIcon('risk_level')}
                    </button>
                  </th>
                  <th className="px-4 py-3">Source</th>
                  <th className="px-4 py-3">
                    <button
                      type="button"
                      onClick={() => toggleSort('file_size_bytes')}
                      className="inline-flex items-center gap-1 hover:text-slate-900"
                    >
                      Size {renderSortIcon('file_size_bytes')}
                    </button>
                  </th>
                  <th className="px-4 py-3">
                    <button
                      type="button"
                      onClick={() => toggleSort('created_at')}
                      className="inline-flex items-center gap-1 hover:text-slate-900"
                    >
                      Processed {renderSortIcon('created_at')}
                    </button>
                  </th>
                  <th className="px-5 py-3 text-right">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {sortedItems.map((item) => {
                  const isBusy = busyId === item.id;
                  return (
                    <tr key={item.id} className="transition hover:bg-slate-50/80">
                      <td className="px-5 py-3.5">
                        <button
                          type="button"
                          onClick={() => onOpenReport(item.id)}
                          className="text-left font-medium text-slate-900 transition hover:text-brand-700"
                        >
                          {item.filename}
                        </button>
                        <div className="mt-0.5 text-[11px] text-slate-500">
                          {item.vendor_name || 'No vendor'} ·{' '}
                          <span className="font-mono">{item.sha256_hash.slice(0, 12)}…</span>
                        </div>
                      </td>
                      <td className="px-4 py-3.5">
                        <Badge status={item.outcome} />
                      </td>
                      <td className="px-4 py-3.5">
                        <Badge status={item.risk_level} />
                      </td>
                      <td className="px-4 py-3.5 font-mono text-[11px] text-slate-600">
                        {item.extraction_source}
                      </td>
                      <td className="px-4 py-3.5 font-mono tabular-nums text-slate-600">
                        {formatBytes(item.file_size_bytes)}
                      </td>
                      <td className="px-4 py-3.5 text-slate-500">
                        {formatTimestamp(item.created_at)}
                      </td>
                      <td className="px-5 py-3.5">
                        <div className="flex items-center justify-end gap-1">
                          <button
                            type="button"
                            onClick={() => handlePdf(item)}
                            disabled={isBusy}
                            className="rounded-md p-1.5 text-slate-500 transition hover:bg-brand-50 hover:text-brand-700 disabled:opacity-40"
                            title="Export PDF report"
                            aria-label={`Export PDF report for ${item.filename}`}
                          >
                            {isBusy ? (
                              <Loader2 className="h-4 w-4 animate-spin" />
                            ) : (
                              <Download className="h-4 w-4" />
                            )}
                          </button>
                          <button
                            type="button"
                            onClick={() => handleDelete(item.id)}
                            disabled={isBusy}
                            className="rounded-md p-1.5 text-slate-500 transition hover:bg-rose-50 hover:text-rose-700 disabled:opacity-40"
                            title="Delete record"
                            aria-label={`Delete ${item.filename}`}
                          >
                            <Trash2 className="h-4 w-4" />
                          </button>
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}
