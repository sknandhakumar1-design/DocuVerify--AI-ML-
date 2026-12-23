import { useEffect, useState } from 'react';
import { Check, CheckCircle2, Loader2, Save, XCircle } from 'lucide-react';
import { fetchRuntimeSettings, updatePreferences } from '../api/client';
import { ErrorBanner } from '../components/ui/ErrorBanner';
import { LoadingState } from '../components/ui/LoadingState';
import { PageHeader } from '../components/ui/PageHeader';
import type { Preferences, RuntimeCapabilities } from '../types/api';

interface Props {
  onPreferencesSaved?: (prefs: Preferences) => void;
}

export function SettingsPage({ onPreferencesSaved }: Props) {
  const [runtime, setRuntime] = useState<RuntimeCapabilities | null>(null);
  const [prefs, setPrefs] = useState<Preferences | null>(null);
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [savedBanner, setSavedBanner] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const load = async () => {
      setLoading(true);
      try {
        const data = await fetchRuntimeSettings();
        setRuntime(data.runtime);
        setPrefs(data.preferences);
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Failed to load settings.');
      } finally {
        setLoading(false);
      }
    };
    void load();
  }, []);

  const handleSave = async () => {
    if (!prefs) return;
    setSaving(true);
    setError(null);
    setSavedBanner(false);
    try {
      const updated = await updatePreferences(prefs);
      setPrefs(updated);
      onPreferencesSaved?.(updated);
      setSavedBanner(true);
      setTimeout(() => setSavedBanner(false), 2500);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to save preferences.');
    } finally {
      setSaving(false);
    }
  };

  if (loading || !runtime || !prefs) return <LoadingState label="Loading settings & runtime probe..." />;

  return (
    <div className="mx-auto max-w-4xl space-y-6">
      <PageHeader
        eyebrow="Configuration"
        title="Settings & Runtime Diagnostics"
        description="Manage persisted verification preferences and inspect live backend engine availability."
      />

      {error && <ErrorBanner message={error} onDismiss={() => setError(null)} />}

      {/* Preferences Panel */}
      <section className="dv-panel space-y-5 p-6">
        <div>
          <h2 className="text-sm font-semibold text-slate-900">Verification Preferences</h2>
          <p className="mt-0.5 text-xs text-slate-500">
            Persisted to SQLite and applied to subsequent verification and PDF export runs.
          </p>
        </div>

        <div className="grid grid-cols-1 gap-5 sm:grid-cols-3">
          <div>
            <label
              htmlFor="ela-quality"
              className="mb-1.5 flex items-center justify-between text-xs font-medium text-slate-700"
            >
              <span>ELA JPEG Quality</span>
              <span className="font-mono text-brand-700">{prefs.ela_quality}</span>
            </label>
            <input
              id="ela-quality"
              type="range"
              min={50}
              max={95}
              value={prefs.ela_quality}
              onChange={(e) => setPrefs({ ...prefs, ela_quality: Number(e.target.value) })}
              className="w-full accent-brand-700"
            />
            <p className="mt-1 text-[11px] text-slate-400">Default: 90</p>
          </div>
          <div>
            <label
              htmlFor="ela-scale"
              className="mb-1.5 flex items-center justify-between text-xs font-medium text-slate-700"
            >
              <span>ELA Scale Multiplier</span>
              <span className="font-mono text-brand-700">{prefs.ela_scale}×</span>
            </label>
            <input
              id="ela-scale"
              type="range"
              min={1}
              max={30}
              value={prefs.ela_scale}
              onChange={(e) => setPrefs({ ...prefs, ela_scale: Number(e.target.value) })}
              className="w-full accent-brand-700"
            />
            <p className="mt-1 text-[11px] text-slate-400">Default: 10×</p>
          </div>
          <div>
            <label
              htmlFor="ocr-thresh"
              className="mb-1.5 flex items-center justify-between text-xs font-medium text-slate-700"
            >
              <span>OCR Confidence Floor</span>
              <span className="font-mono text-brand-700">
                {Math.round(prefs.ocr_confidence_threshold * 100)}%
              </span>
            </label>
            <input
              id="ocr-thresh"
              type="range"
              min={10}
              max={95}
              step={5}
              value={Math.round(prefs.ocr_confidence_threshold * 100)}
              onChange={(e) =>
                setPrefs({ ...prefs, ocr_confidence_threshold: Number(e.target.value) / 100 })
              }
              className="w-full accent-brand-700"
            />
            <p className="mt-1 text-[11px] text-slate-400">Minimum score retained</p>
          </div>
        </div>

        <div className="space-y-2.5 border-t border-slate-100 pt-4">
          {[
            {
              key: 'include_heatmap' as const,
              title: 'Include ELA / Grad-CAM visual maps',
              desc: 'Attach base64 forensic visualizations to API responses and exported PDFs.',
            },
            {
              key: 'report_include_raw_text' as const,
              title: 'Include extracted text excerpt in PDF reports',
              desc: 'Append raw extracted text to downloadable verification PDFs.',
            },
            {
              key: 'auto_save_history' as const,
              title: 'Persist verification & comparison history',
              desc: 'Save processed runs in local SQLite (data/docuverify.db) for Overview, History, and PDF export.',
            },
          ].map((opt) => (
            <label
              key={opt.key}
              className="flex cursor-pointer items-start justify-between gap-4 rounded-lg border border-slate-200/80 p-3.5 transition hover:bg-slate-50"
            >
              <div>
                <div className="text-xs font-medium text-slate-900">{opt.title}</div>
                <div className="mt-0.5 text-[11px] text-slate-500">{opt.desc}</div>
              </div>
              <input
                type="checkbox"
                checked={prefs[opt.key]}
                onChange={(e) => setPrefs({ ...prefs, [opt.key]: e.target.checked })}
                className="mt-1 h-4 w-4 rounded border-slate-300 text-brand-700 focus:ring-brand-500"
              />
            </label>
          ))}
        </div>

        <div className="flex items-center justify-between border-t border-slate-100 pt-4">
          <div className="text-xs text-emerald-700">
            {savedBanner && (
              <span className="inline-flex items-center gap-1.5 font-medium">
                <Check className="h-4 w-4" /> Preferences saved
              </span>
            )}
          </div>
          <button type="button" onClick={handleSave} disabled={saving} className="dv-btn-primary">
            {saving ? (
              <>
                <Loader2 className="h-4 w-4 animate-spin" /> Saving...
              </>
            ) : (
              <>
                <Save className="h-4 w-4" /> Save Preferences
              </>
            )}
          </button>
        </div>
      </section>

      {/* Diagnostics Panel */}
      <section className="dv-panel space-y-5 p-6">
        <div>
          <h2 className="text-sm font-semibold text-slate-900">Live Runtime Diagnostics</h2>
          <p className="mt-0.5 font-mono text-[11px] text-slate-500">
            MAX_UPLOAD={runtime.upload_limits.max_upload_size_mb}MB · EXT=
            {runtime.upload_limits.allowed_extensions.join(', ')}
          </p>
        </div>

        <div>
          <h3 className="dv-eyebrow mb-2.5">Trained ML Models</h3>
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
            {[
              {
                name: 'Forgery Detector CNN',
                loaded: runtime.models_loaded.forgery_detector,
                ready: runtime.models_ready.forgery_detector,
              },
              {
                name: 'Expense Categorizer',
                loaded: runtime.models_loaded.expense_categorizer,
                ready: runtime.models_ready.expense_categorizer,
              },
              {
                name: 'Anomaly Detector',
                loaded: runtime.models_loaded.anomaly_detector,
                ready: runtime.models_ready.anomaly_detector,
              },
            ].map((m) => (
              <div key={m.name} className="rounded-lg border border-slate-200/80 p-3.5 text-xs">
                <div className="flex items-center justify-between gap-2">
                  <span className="font-semibold text-slate-900">{m.name}</span>
                  {m.ready ? (
                    <CheckCircle2 className="h-4 w-4 shrink-0 text-brand-700" />
                  ) : (
                    <XCircle className="h-4 w-4 shrink-0 text-slate-300" />
                  )}
                </div>
                <p className="mt-1.5 text-[11px] text-slate-500">
                  Weights: {m.loaded ? 'Present' : 'Not found'} · Runtime:{' '}
                  {m.ready ? 'Ready' : 'Unavailable'}
                </p>
              </div>
            ))}
          </div>
        </div>

        <div>
          <h3 className="dv-eyebrow mb-2.5">Detected Libraries & Engines</h3>
          <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
            {Object.entries(runtime.packages).map(([pkg, installed]) => (
              <div
                key={pkg}
                className="flex items-center justify-between rounded-md border border-slate-200/60 bg-slate-50 px-3 py-2"
              >
                <span className="font-mono text-[11px] text-slate-700">{pkg}</span>
                <span
                  className={`h-2 w-2 rounded-full ${
                    installed ? 'bg-brand-600' : 'bg-slate-300'
                  }`}
                  title={installed ? 'Installed' : 'Not installed'}
                />
              </div>
            ))}
          </div>
        </div>
      </section>
    </div>
  );
}
