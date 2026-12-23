import { useCallback, useEffect, useState } from 'react';
import { Menu, ShieldCheck } from 'lucide-react';
import { checkHealth, fetchRuntimeSettings, fetchVerificationReport } from './api/client';
import { Sidebar } from './components/layout/Sidebar';
import { ErrorBanner } from './components/ui/ErrorBanner';
import { useHashRoute } from './hooks/useHashRoute';
import { ComparePage } from './pages/ComparePage';
import { DashboardPage } from './pages/DashboardPage';
import { HistoryPage } from './pages/HistoryPage';
import { ReportsPage } from './pages/ReportsPage';
import { ResultsPage } from './pages/ResultsPage';
import { SettingsPage } from './pages/SettingsPage';
import { VerifyPage } from './pages/VerifyPage';
import type { ExplainableReport } from './types/api';

export default function App() {
  const { route, navigate } = useHashRoute();
  const [apiOnline, setApiOnline] = useState<boolean | null>(null);
  const [maxUploadSizeMb, setMaxUploadSizeMb] = useState(10);
  const [activeReport, setActiveReport] = useState<ExplainableReport | null>(null);
  const [mobileOpen, setMobileOpen] = useState(false);
  const [globalError, setGlobalError] = useState<string | null>(null);

  const handleOpenReport = useCallback(
    async (id: string) => {
      setGlobalError(null);
      try {
        const report = await fetchVerificationReport(id);
        setActiveReport(report);
        navigate('results', report.id || id);
      } catch (err) {
        setGlobalError(
          err instanceof Error
            ? `Could not open report: ${err.message}`
            : 'Could not load the requested verification report.',
        );
        navigate('history');
      }
    },
    [navigate],
  );

  // Initial API health & upload-limit fetch
  useEffect(() => {
    const init = async () => {
      try {
        await checkHealth();
        setApiOnline(true);
        const rt = await fetchRuntimeSettings();
        setMaxUploadSizeMb(rt.runtime.upload_limits.max_upload_size_mb || 10);
      } catch {
        setApiOnline(false);
      }
    };
    void init();
  }, []);

  // Load deep-linked report on refresh or browser back/forward
  useEffect(() => {
    if (route.page === 'results' && route.reportId && activeReport?.id !== route.reportId) {
      void handleOpenReport(route.reportId);
    }
  }, [route.page, route.reportId, activeReport?.id, handleOpenReport]);

  return (
    <div className="min-h-screen bg-canvas">
      <Sidebar
        activePage={route.page}
        onNavigate={(p) => {
          setGlobalError(null);
          navigate(p, p === 'results' ? activeReport?.id : undefined);
        }}
        apiOnline={apiOnline}
        hasActiveReport={activeReport !== null}
        mobileOpen={mobileOpen}
        onCloseMobile={() => setMobileOpen(false)}
      />

      {/* Mobile navigation bar */}
      <header className="sticky top-0 z-20 flex items-center justify-between border-b border-navy-800 bg-navy-900 px-4 py-3 text-white lg:hidden">
        <div className="flex items-center gap-2.5">
          <div className="flex h-7 w-7 items-center justify-center rounded-md bg-brand-700 text-white">
            <ShieldCheck className="h-4 w-4" />
          </div>
          <span className="text-sm font-semibold tracking-tight">DocuVerify</span>
        </div>
        <button
          type="button"
          onClick={() => setMobileOpen(true)}
          className="rounded-md p-1.5 text-slate-300 transition hover:bg-navy-800 hover:text-white"
          aria-label="Open navigation"
        >
          <Menu className="h-5 w-5" />
        </button>
      </header>

      <main className="lg:pl-64">
        <div className="mx-auto max-w-7xl px-4 py-6 sm:px-6 lg:px-8 lg:py-8">
          {globalError && (
            <div className="mb-5">
              <ErrorBanner message={globalError} onDismiss={() => setGlobalError(null)} />
            </div>
          )}

          {route.page === 'dashboard' && (
            <DashboardPage
              onNavigate={(p) => navigate(p)}
              onOpenReport={handleOpenReport}
            />
          )}
          {route.page === 'verify' && (
            <VerifyPage
              maxUploadSizeMb={maxUploadSizeMb}
              onAnalysisComplete={(report) => {
                setActiveReport(report);
                navigate('results', report.id);
              }}
            />
          )}
          {route.page === 'results' && (
            <ResultsPage report={activeReport} onBackToVerify={() => navigate('verify')} />
          )}
          {route.page === 'compare' && <ComparePage maxUploadSizeMb={maxUploadSizeMb} />}
          {route.page === 'history' && <HistoryPage onOpenReport={handleOpenReport} />}
          {route.page === 'reports' && (
            <ReportsPage onOpenReport={handleOpenReport} onNavigate={(p) => navigate(p)} />
          )}
          {route.page === 'settings' && <SettingsPage />}
        </div>
      </main>
    </div>
  );
}
