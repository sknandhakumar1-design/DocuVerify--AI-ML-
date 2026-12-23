import { ShieldCheck } from 'lucide-react';
import { Badge } from '../ui/Badge';
import type { DeterministicCheck } from '../../types/api';

export function ChecksPanel({ checks }: { checks: DeterministicCheck[] }) {
  return (
    <section className="dv-panel p-5">
      <div className="mb-4 flex items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <ShieldCheck className="h-4 w-4 text-brand-700" />
          <h2 className="text-sm font-semibold text-slate-900">Deterministic Validation Checks</h2>
        </div>
        <span className="rounded bg-slate-100 px-2 py-0.5 font-mono text-[10px] font-medium text-slate-600">
          RULE-BASED
        </span>
      </div>

      <div className="space-y-2.5">
        {checks.map((chk) => (
          <div
            key={chk.id}
            className="rounded-lg border border-slate-200/80 px-3.5 py-2.5"
          >
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="text-xs font-semibold text-slate-900">{chk.label}</span>
              <Badge status={chk.status} />
            </div>
            <p className="mt-1 text-xs leading-relaxed text-slate-600">{chk.detail}</p>
          </div>
        ))}
      </div>
    </section>
  );
}
