import { Loader2 } from 'lucide-react';

export function LoadingState({ label = 'Loading...' }: { label?: string }) {
  return (
    <div className="flex h-56 items-center justify-center text-sm text-slate-500">
      <Loader2 className="mr-2.5 h-4 w-4 animate-spin text-brand-700" />
      <span>{label}</span>
    </div>
  );
}
