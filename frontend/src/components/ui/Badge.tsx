import {
  AlertTriangle,
  CheckCircle2,
  HelpCircle,
  MinusCircle,
  ShieldAlert,
} from 'lucide-react';
import { humanizeLabel } from '../../utils/format';

interface BadgeProps {
  status: string;
  size?: 'sm' | 'md';
}

export function Badge({ status, size = 'sm' }: BadgeProps) {
  const key = (status || 'UNAVAILABLE').toUpperCase();
  const base =
    size === 'md'
      ? 'inline-flex items-center gap-1.5 rounded-md px-2.5 py-1 text-xs font-semibold ring-1 ring-inset'
      : 'inline-flex items-center gap-1 rounded-md px-2 py-0.5 text-[11px] font-medium ring-1 ring-inset';

  if (['VERIFIED', 'LOW', 'PASS', 'AUTHENTIC', 'MATCHED', 'CONSISTENT', 'COMPLETED', 'READY'].includes(key)) {
    return (
      <span className={`${base} bg-emerald-50 text-emerald-800 ring-emerald-700/20`}>
        <CheckCircle2 className="h-3 w-3 shrink-0" />
        {humanizeLabel(key)}
      </span>
    );
  }
  if (['SUSPICIOUS', 'CRITICAL', 'HIGH', 'FAIL', 'TAMPERED', 'MISMATCHED', 'DISCREPANCIES_FOUND', 'ERROR'].includes(key)) {
    return (
      <span className={`${base} bg-rose-50 text-rose-800 ring-rose-700/20`}>
        <ShieldAlert className="h-3 w-3 shrink-0" />
        {humanizeLabel(key)}
      </span>
    );
  }
  if (['PENDING_REVIEW', 'MEDIUM', 'WARNING', 'INCONSISTENT', 'NEEDS_REVIEW'].includes(key)) {
    return (
      <span className={`${base} bg-amber-50 text-amber-800 ring-amber-700/20`}>
        <AlertTriangle className="h-3 w-3 shrink-0" />
        {humanizeLabel(key)}
      </span>
    );
  }
  if (['MISSING', 'NOT_APPLICABLE', 'EMPTY'].includes(key)) {
    return (
      <span className={`${base} bg-slate-100 text-slate-600 ring-slate-500/15`}>
        <MinusCircle className="h-3 w-3 shrink-0" />
        {humanizeLabel(key)}
      </span>
    );
  }
  return (
    <span className={`${base} bg-slate-100 text-slate-700 ring-slate-500/20`}>
      <HelpCircle className="h-3 w-3 shrink-0" />
      {humanizeLabel(key)}
    </span>
  );
}
