import { Badge } from '../ui/Badge';
import type { FieldComparison } from '../../types/api';

interface ComparisonTableProps {
  fields: FieldComparison[];
  filter: 'all' | 'issues' | 'matched' | 'missing';
  onFilterChange: (next: 'all' | 'issues' | 'matched' | 'missing') => void;
}

export function ComparisonTable({ fields, filter, onFilterChange }: ComparisonTableProps) {
  const filtered = fields.filter((f) => {
    if (filter === 'all') return true;
    if (filter === 'issues') return f.status === 'mismatched' || f.status === 'inconsistent';
    if (filter === 'matched') return f.status === 'matched';
    return f.status === 'missing';
  });

  return (
    <section className="dv-panel overflow-hidden">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-200/80 px-5 py-3.5">
        <h2 className="text-sm font-semibold text-slate-900">Field-by-Field Comparison</h2>
        <div
          role="tablist"
          aria-label="Filter comparison fields"
          className="flex items-center gap-1 rounded-lg bg-slate-100 p-1 text-xs"
        >
          {(
            [
              { key: 'all', label: 'All' },
              { key: 'issues', label: 'Issues' },
              { key: 'matched', label: 'Matched' },
              { key: 'missing', label: 'Missing' },
            ] as const
          ).map((tab) => (
            <button
              key={tab.key}
              type="button"
              role="tab"
              aria-selected={filter === tab.key}
              onClick={() => onFilterChange(tab.key)}
              className={`rounded-md px-2.5 py-1 font-medium transition ${
                filter === tab.key
                  ? 'bg-white text-slate-900 shadow-sm'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              {tab.label}
            </button>
          ))}
        </div>
      </div>

      <div className="overflow-x-auto">
        <table className="w-full min-w-[680px] text-left text-xs">
          <thead className="dv-table-head">
            <tr>
              <th className="px-5 py-3">Field</th>
              <th className="px-4 py-3">Document A</th>
              <th className="px-4 py-3">Document B</th>
              <th className="px-4 py-3">Similarity</th>
              <th className="px-4 py-3">Status</th>
              <th className="px-5 py-3">Notes</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-100">
            {filtered.map((f) => (
              <tr
                key={f.field_key}
                className={
                  f.status === 'mismatched'
                    ? 'bg-rose-50/40'
                    : f.status === 'inconsistent'
                    ? 'bg-amber-50/40'
                    : 'hover:bg-slate-50/60'
                }
              >
                <td className="px-5 py-3 font-medium text-slate-900">{f.field_label}</td>
                <td className="px-4 py-3 font-mono text-[11px] text-slate-700">
                  {f.doc_a_value || (
                    <span className="font-sans italic text-slate-400">Missing</span>
                  )}
                </td>
                <td className="px-4 py-3 font-mono text-[11px] text-slate-700">
                  {f.doc_b_value || (
                    <span className="font-sans italic text-slate-400">Missing</span>
                  )}
                </td>
                <td className="px-4 py-3 tabular-nums">
                  {f.similarity_score !== null ? (
                    <div className="flex items-center gap-2">
                      <div className="h-1.5 w-14 overflow-hidden rounded-full bg-slate-200">
                        <div
                          className={`h-full rounded-full ${
                            f.similarity_score >= 90
                              ? 'bg-emerald-600'
                              : f.similarity_score >= 60
                              ? 'bg-amber-500'
                              : 'bg-rose-600'
                          }`}
                          style={{ width: `${f.similarity_score}%` }}
                        />
                      </div>
                      <span className="font-mono text-[11px] text-slate-600">
                        {f.similarity_score.toFixed(0)}%
                      </span>
                    </div>
                  ) : (
                    <span className="text-slate-400">—</span>
                  )}
                </td>
                <td className="px-4 py-3">
                  <Badge status={f.status} />
                </td>
                <td className="px-5 py-3 text-slate-500">{f.note}</td>
              </tr>
            ))}
            {filtered.length === 0 && (
              <tr>
                <td colSpan={6} className="px-5 py-8 text-center text-slate-400">
                  No fields match the selected filter.
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
    </section>
  );
}
