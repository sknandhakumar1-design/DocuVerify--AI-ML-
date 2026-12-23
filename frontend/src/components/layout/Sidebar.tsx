import {
  FileCheck2,
  FileDown,
  GitCompareArrows,
  History,
  LayoutDashboard,
  ScanLine,
  Settings,
  ShieldCheck,
  X,
} from 'lucide-react';
import type { PageKey } from '../../constants/navigation';

interface SidebarProps {
  activePage: PageKey;
  onNavigate: (page: PageKey) => void;
  apiOnline: boolean | null;
  hasActiveReport: boolean;
  mobileOpen: boolean;
  onCloseMobile: () => void;
}

const GROUPS: Array<{
  label: string;
  items: Array<{
    key: PageKey;
    label: string;
    icon: typeof LayoutDashboard;
    indicator?: boolean;
  }>;
}> = [
  {
    label: 'Workspace',
    items: [
      { key: 'dashboard', label: 'Overview', icon: LayoutDashboard },
      { key: 'verify', label: 'Verify Document', icon: ScanLine },
      { key: 'compare', label: 'Compare Documents', icon: GitCompareArrows },
    ],
  },
  {
    label: 'Forensics & Audit',
    items: [
      { key: 'results', label: 'Active Report', icon: FileCheck2, indicator: true },
      { key: 'history', label: 'History', icon: History },
      { key: 'reports', label: 'PDF Reports', icon: FileDown },
    ],
  },
  {
    label: 'System',
    items: [{ key: 'settings', label: 'Settings & Diagnostics', icon: Settings }],
  },
];

export function Sidebar({
  activePage,
  onNavigate,
  apiOnline,
  hasActiveReport,
  mobileOpen,
  onCloseMobile,
}: SidebarProps) {
  const rail = (
    <div className="flex h-full w-64 flex-col border-r border-navy-800 bg-navy-900 text-slate-300">
      {/* Brand mark */}
      <div className="flex items-center justify-between border-b border-navy-800 px-5 py-5">
        <button
          type="button"
          onClick={() => {
            onNavigate('dashboard');
            onCloseMobile();
          }}
          className="flex items-center gap-3 text-left focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-brand-500/60"
        >
          <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-brand-700 text-white ring-1 ring-brand-500/40">
            <ShieldCheck className="h-4 w-4" />
          </div>
          <div>
            <div className="text-[14px] font-semibold tracking-tight text-white">DocuVerify</div>
            <div className="font-mono text-[10px] tracking-wide text-slate-400">
              FORENSICS SUITE
            </div>
          </div>
        </button>
        <button
          type="button"
          onClick={onCloseMobile}
          className="rounded-md p-1 text-slate-400 transition hover:bg-navy-800 hover:text-white lg:hidden"
          aria-label="Close navigation"
        >
          <X className="h-4 w-4" />
        </button>
      </div>

      {/* Grouped nav */}
      <nav aria-label="Primary navigation" className="flex-1 space-y-5 overflow-y-auto px-3 py-5">
        {GROUPS.map((group) => (
          <div key={group.label}>
            <div className="mb-1.5 px-3 text-[10px] font-semibold uppercase tracking-[0.1em] text-slate-500">
              {group.label}
            </div>
            <div className="space-y-0.5">
              {group.items.map(({ key, label, icon: Icon, indicator }) => {
                const isActive = activePage === key;
                return (
                  <button
                    key={key}
                    type="button"
                    onClick={() => {
                      onNavigate(key);
                      onCloseMobile();
                    }}
                    aria-current={isActive ? 'page' : undefined}
                    className={`group relative flex w-full items-center gap-2.5 rounded-lg px-3 py-2 text-[13px] font-medium transition-colors duration-150 ${
                      isActive
                        ? 'bg-navy-800 text-white ring-1 ring-inset ring-navy-700'
                        : 'text-slate-400 hover:bg-navy-850 hover:text-slate-100'
                    }`}
                  >
                    {isActive && (
                      <span className="absolute left-0 top-1.5 bottom-1.5 w-[3px] rounded-r bg-brand-500" />
                    )}
                    <Icon
                      className={`h-4 w-4 shrink-0 transition-colors ${
                        isActive ? 'text-brand-500' : 'text-slate-500 group-hover:text-slate-300'
                      }`}
                    />
                    <span className="truncate">{label}</span>
                    {indicator && hasActiveReport && !isActive && (
                      <span
                        className="ml-auto h-1.5 w-1.5 rounded-full bg-brand-500"
                        title="Active report loaded"
                      />
                    )}
                  </button>
                );
              })}
            </div>
          </div>
        ))}
      </nav>

      {/* Runtime status footer */}
      <div className="border-t border-navy-800 px-4 py-4">
        <div className="flex items-center gap-2.5 rounded-lg border border-navy-800 bg-navy-950/70 px-3 py-2.5">
          <span
            className={`h-2 w-2 shrink-0 rounded-full ${
              apiOnline === true
                ? 'bg-emerald-400'
                : apiOnline === false
                ? 'bg-rose-400'
                : 'bg-slate-500'
            }`}
          />
          <div className="min-w-0 flex-1">
            <div className="truncate text-xs font-medium text-slate-200">
              {apiOnline === true
                ? 'Backend Online'
                : apiOnline === false
                ? 'Backend Unreachable'
                : 'Connecting...'}
            </div>
            <div className="truncate font-mono text-[10px] text-slate-500">
              API v2.0 · DocuGuard Core
            </div>
          </div>
        </div>
      </div>
    </div>
  );

  return (
    <>
      <aside className="hidden lg:fixed lg:inset-y-0 lg:left-0 lg:z-30 lg:block">{rail}</aside>
      {mobileOpen && (
        <div className="fixed inset-0 z-50 flex lg:hidden">
          <div
            className="fixed inset-0 bg-navy-950/60 backdrop-blur-[1px]"
            onClick={onCloseMobile}
          />
          <div className="relative z-10 h-full">{rail}</div>
        </div>
      )}
    </>
  );
}
