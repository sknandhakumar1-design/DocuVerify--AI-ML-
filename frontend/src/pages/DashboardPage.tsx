import { useEffect, useState } from 'react';
import {
  AlertTriangle,
  ArrowRight,
  CheckCircle2,
  Clock,
  FileSearch,
  GitCompareArrows,
  RefreshCw,
  ScanLine,
  ShieldCheck,
} from 'lucide-react';
import { fetchDashboardStats } from '../api/client';
import { Badge } from '../components/ui/Badge';
import { EmptyState } from '../components/ui/EmptyState';
import { ErrorBanner } from '../components/ui/ErrorBanner';
import { LoadingState } from '../components/ui/LoadingState';
import { PageHeader } from '../components/ui/PageHeader';
import type { PageKey } from '../constants/navigation';
import type { DashboardStats } from '../types/api';
import { formatMoney, formatTimestamp } from '../utils/format';

interface Props {
  onNavigate: (page: PageKey) => void;
  onOpenReport: (id: string) => void;
}

export function DashboardPage({ onNavigate, onOpenReport }: Props) {
  const [stats, setStats] = useState<DashboardStats | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const load = async () => {
    setLoading(true);
    setError(null);
    try {
      setStats(await fetchDashboardStats());
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load dashboard data.');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void load();
  }, []);

  if (loading && !stats) return <LoadingState label="Loading intelligence overview..." />;

  if (error) {
    return (
      <div className="space-y-4">
        <ErrorBanner message={error} />
        <button type="button" onClick={load} className="dv-btn-secondary">
          <RefreshCw className="h-3.5 w-3.5" /> Retry
        </button>
      </div>
    );
  }

  const s = stats!;
  const rt = s.runtime;

  const riskLevels = ['LOW', 'MEDIUM', 'HIGH', 'CRITICAL', 'INCONCLUSIVE'] as const;
  const maxRisk = Math.max(...riskLevels.map((lvl) => s.risk_distribution[lvl] || 0), 1);
  const barColor: Record<string, string> = {
    LOW: 'bg-emerald-600',
    MEDIUM: 'bg-amber-500',
    HIGH: 'bg-orange-600',
    CRITICAL: 'bg-rose-600',
    INCONCLUSIVE: 'bg-slate-400',
  };
  const maxDaily = Math.max(...s.daily_activity.map((d) => d.count), 1);

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="Document Intelligence"
        title="Overview"
        description="Real-time authenticity telemetry computed strictly from processed SQLite records."
        actions={
          <>
            <button type="button" onClick={() => onNavigate('compare')} className="dv-btn-secondary">
              <GitCompareArrows className="h-4 w-4" />
              Compare Docs
            </button>
            <button type="button" onClick={() => onNavigate('verify')} className="dv-btn-primary">
              <ScanLine className="h-4 w-4" />
              Verify Document
            </button>
          </>
        }
      />

      {/* Unified hairline KPI strip (distinct from generic puffy 4-card grid) */}
      <section className="dv-panel grid grid-cols-1 divide-y divide-slate-200 sm:grid-cols-2 sm:divide-x sm:divide-y-0 lg:grid-cols-4">
        {[
          {
            label: 'Total Processed',
            value: s.total_documents,
            sub: `${s.comparisons_run} comparison${s.comparisons_run === 1 ? '' : 's'} recorded`,
            icon: FileSearch,
            accent: 'text-brand-700',
          },
          {
            label: 'Verified',
            value: s.verified_documents,
            sub: 'Passed available checks',
            icon: CheckCircle2,
            accent: 'text-emerald-700',
          },
          {
            label: 'Suspicious',
            value: s.suspicious_documents,
            sub: 'High / critical risk flags',
            icon: AlertTriangle,
            accent: 'text-rose-700',
          },
          {
            label: 'Review / Inconclusive',
            value: s.pending_reviews,
            sub:
              s.avg_processing_time_ms !== null
                ? `Avg ${s.avg_processing_time_ms.toFixed(0)} ms latency`
                : 'No runs recorded yet',
            icon: Clock,
            accent: 'text-amber-700',
          },
        ].map(({ label, value, sub, icon: Icon, accent }) => (
          <div key={label} className="flex flex-col justify-between p-5">
            <div className="flex items-center justify-between gap-2">
              <span className="dv-eyebrow">{label}</span>
              <Icon className={`h-4 w-4 shrink-0 ${accent}`} />
            </div>
            <div className="mt-3 font-mono text-3xl font-semibold tabular-nums tracking-tight text-slate-900">
              {value}
            </div>
            <p className="mt-1.5 text-xs text-slate-500">{sub}</p>
          </div>
        ))}
      </section>

      {/* Engine Readiness Bar */}
      <section className="dv-panel flex flex-wrap items-center gap-x-5 gap-y-2.5 px-5 py-3 text-xs">
        <span className="flex items-center gap-1.5 font-semibold text-slate-800">
          <ShieldCheck className="h-4 w-4 text-brand-700" />
          Runtime Readiness
        </span>
        {[
          { label: 'ELA Forensics', ok: rt.engines.ela_forensics },
          { label: 'PDF Text (pypdf)', ok: rt.engines.pdf_text_extraction },
          { label: 'PDF Export', ok: rt.engines.pdf_report_export },
          { label: 'Fuzzy Compare', ok: rt.engines.fuzzy_comparison },
          {
            label: `Image OCR${rt.engines.image_ocr ? ` (${rt.engines.image_ocr})` : ''}`,
            ok: Boolean(rt.engines.image_ocr),
          },
          { label: 'Forgery CNN', ok: rt.models_ready.forgery_detector },
          { label: 'Expense ML', ok: rt.models_ready.expense_categorizer },
          { label: 'Anomaly ML', ok: rt.models_ready.anomaly_detector },
        ].map((item) => (
          <span key={item.label} className="inline-flex items-center gap-1.5 text-slate-600">
            <span
              className={`h-1.5 w-1.5 rounded-full ${item.ok ? 'bg-brand-600' : 'bg-slate-300'}`}
            />
            {item.label}
          </span>
        ))}
        <button
          type="button"
          onClick={() => onNavigate('settings')}
          className="ml-auto font-medium text-brand-700 hover:text-brand-800"
        >
          Diagnostics →
        </button>
      </section>

      {/* Analytics Row */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-5">
        <section className="dv-panel p-5 lg:col-span-3">
          <div className="mb-4 flex items-center justify-between">
            <h2 className="text-sm font-semibold text-slate-900">Processing Volume</h2>
            <span className="font-mono text-[11px] text-slate-400">LAST 14 ACTIVE DAYS</span>
          </div>
          {s.daily_activity.length === 0 ? (
            <div className="flex h-44 flex-col items-center justify-center rounded-lg border border-dashed border-slate-200 bg-slate-50/50 text-center">
              <p className="text-sm font-medium text-slate-600">No throughput data yet</p>
              <p className="mt-1 text-xs text-slate-400">
                Process a document to record daily verification volume.
              </p>
            </div>
          ) : (
            <div className="flex h-44 items-end gap-2.5 pt-4">
              {s.daily_activity.map((day) => {
                const heightPct = Math.max((day.count / maxDaily) * 100, 10);
                return (
                  <div key={day.date} className="flex flex-1 flex-col items-center gap-1.5">
                    <span className="font-mono text-[11px] font-medium tabular-nums text-slate-700">
                      {day.count}
                    </span>
                    <div
                      className="w-full max-w-[36px] rounded-t bg-brand-700/90 transition hover:bg-brand-600"
                      style={{ height: `${heightPct}%` }}
                      title={`${day.date}: ${day.count} processed`}
                    />
                    <span className="font-mono text-[10px] text-slate-400">
                      {day.date.slice(5)}
                    </span>
                  </div>
                );
              })}
            </div>
          )}
        </section>

        <section className="dv-panel p-5 lg:col-span-2">
          <h2 className="mb-4 text-sm font-semibold text-slate-900">Risk Distribution</h2>
          {s.total_documents === 0 ? (
            <div className="flex h-44 items-center justify-center rounded-lg border border-dashed border-slate-200 bg-slate-50/50 text-xs text-slate-400">
              No categorized records yet
            </div>
          ) : (
            <div className="space-y-3.5">
              {riskLevels.map((lvl) => {
                const count = s.risk_distribution[lvl] || 0;
                return (
                  <div key={lvl}>
                    <div className="mb-1 flex items-center justify-between text-xs">
                      <span className="font-mono text-[11px] font-medium text-slate-700">
                        {lvl}
                      </span>
                      <span className="font-mono tabular-nums text-slate-500">{count}</span>
                    </div>
                    <div className="h-2 w-full overflow-hidden rounded-sm bg-slate-100">
                      <div
                        className={`h-full transition-all duration-300 ${barColor[lvl]}`}
                        style={{ width: `${(count / maxRisk) * 100}%` }}
                      />
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </section>
      </div>

      {/* Recent Activity */}
      <section className="dv-panel overflow-hidden">
        <div className="flex items-center justify-between border-b border-slate-200/80 px-5 py-4">
          <h2 className="text-sm font-semibold text-slate-900">Recent Verification Activity</h2>
          <button
            type="button"
            onClick={() => onNavigate('history')}
            className="inline-flex items-center gap-1 text-xs font-medium text-brand-700 hover:text-brand-800"
          >
            View history <ArrowRight className="h-3.5 w-3.5" />
          </button>
        </div>

        {s.recent_activity.length === 0 ? (
          <EmptyState
            icon={FileSearch}
            title="No documents processed yet"
            description="DocuVerify never renders synthetic metrics. Upload an invoice, receipt, PDF, or image to generate real verification records."
            action={
              <button type="button" onClick={() => onNavigate('verify')} className="dv-btn-primary">
                <ScanLine className="h-4 w-4" /> Verify First Document
              </button>
            }
          />
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full min-w-[680px] text-left text-xs">
              <thead className="dv-table-head">
                <tr>
                  <th className="px-5 py-3">Document</th>
                  <th className="px-4 py-3">Outcome</th>
                  <th className="px-4 py-3">Risk</th>
                  <th className="px-4 py-3">Source</th>
                  <th className="px-4 py-3">Processed</th>
                  <th className="px-5 py-3 text-right">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {s.recent_activity.map((item) => (
                  <tr
                    key={item.id}
                    onClick={() => onOpenReport(item.id)}
                    className="cursor-pointer transition hover:bg-slate-50"
                  >
                    <td className="px-5 py-3">
                      <div className="font-medium text-slate-900">{item.filename}</div>
                      <div className="text-[11px] text-slate-500">
                        {item.vendor_name || 'No vendor extracted'}
                        {item.total_amount !== null
                          ? ` · ${formatMoney(item.total_amount, item.currency)}`
                          : ''}
                      </div>
                    </td>
                    <td className="px-4 py-3">
                      <Badge status={item.outcome} />
                    </td>
                    <td className="px-4 py-3">
                      <Badge status={item.risk_level} />
                    </td>
                    <td className="px-4 py-3 font-mono text-[11px] text-slate-600">
                      {item.extraction_source}
                    </td>
                    <td className="px-4 py-3 text-slate-500">
                      {formatTimestamp(item.created_at)}
                    </td>
                    <td className="px-5 py-3 text-right font-medium text-brand-700">
                      Open →
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}
