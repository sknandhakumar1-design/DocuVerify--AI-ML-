import { ScanEye } from 'lucide-react';
import type { ElaForensics } from '../../types/api';

export function ElaForensicsPanel({ ela }: { ela: ElaForensics }) {
  return (
    <section className="dv-panel p-5">
      <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <ScanEye className="h-4 w-4 text-brand-700" />
          <h2 className="text-sm font-semibold text-slate-900">
            Forensic Error Level Analysis (ELA)
          </h2>
        </div>
        <span className="rounded bg-brand-50 px-2 py-0.5 font-mono text-[10px] font-medium text-brand-800 ring-1 ring-inset ring-brand-200">
          SIGNAL ONLY · NOT GRAD-CAM
        </span>
      </div>

      {ela.status === 'completed' ? (
        <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
          <div className="flex flex-col items-center justify-center rounded-lg border border-slate-200 bg-navy-950 p-3">
            {ela.ela_image_base64 ? (
              <img
                src={`data:image/png;base64,${ela.ela_image_base64}`}
                alt="JPEG Error Level Analysis map"
                className="max-h-72 w-auto rounded object-contain"
              />
            ) : (
              <p className="py-12 text-xs text-slate-400">
                Heatmap preview is disabled in Settings.
              </p>
            )}
            <p className="mt-2 font-mono text-[10px] text-slate-400">
              JPEG Q={ela.quality} · SCALE={ela.scale}×
            </p>
          </div>

          <div className="space-y-4">
            {ela.statistics && (
              <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-3">
                {[
                  { label: 'Mean Intensity', val: ela.statistics.mean_error_intensity.toFixed(2) },
                  { label: 'Std Deviation', val: ela.statistics.std_error_intensity.toFixed(2) },
                  { label: '95th Percentile', val: ela.statistics.p95_error_intensity.toFixed(2) },
                  { label: 'Max Error', val: ela.statistics.max_error_intensity.toFixed(2) },
                  {
                    label: 'High-Variance',
                    val: `${(ela.statistics.high_variance_pixel_ratio * 100).toFixed(2)}%`,
                  },
                  { label: 'Flagged Regions', val: String(ela.suspicious_regions.length) },
                ].map((stat) => (
                  <div
                    key={stat.label}
                    className="rounded-lg border border-slate-200/80 bg-slate-50 px-3 py-2"
                  >
                    <div className="text-[10px] font-medium uppercase tracking-wider text-slate-500">
                      {stat.label}
                    </div>
                    <div className="mt-0.5 font-mono text-sm font-semibold tabular-nums text-slate-900">
                      {stat.val}
                    </div>
                  </div>
                ))}
              </div>
            )}

            <div>
              <h3 className="mb-2 text-xs font-semibold text-slate-700">
                Elevated Compression-Variance Regions (4×4 grid)
              </h3>
              {ela.suspicious_regions.length === 0 ? (
                <p className="rounded-lg border border-emerald-200/70 bg-emerald-50/60 px-3 py-2 text-xs text-emerald-800">
                  No grid cells exceeded the compression-variance outlier threshold.
                </p>
              ) : (
                <div className="space-y-1.5">
                  {ela.suspicious_regions.map((r) => (
                    <div
                      key={r.region_label}
                      className="flex items-start justify-between gap-2 rounded-lg border border-amber-200/80 bg-amber-50/60 px-3 py-2 text-xs"
                    >
                      <div>
                        <span className="font-mono font-semibold text-amber-900">
                          {r.region_label}
                        </span>
                        <span className="ml-2 text-amber-800">{r.note}</span>
                      </div>
                      <span className="shrink-0 font-mono text-[11px] font-semibold text-amber-700">
                        z={r.z_score}
                      </span>
                    </div>
                  ))}
                </div>
              )}
            </div>

            {ela.disclaimer && (
              <p className="text-[11px] leading-relaxed text-slate-500">{ela.disclaimer}</p>
            )}
          </div>
        </div>
      ) : (
        <p className="rounded-lg border border-slate-200/70 bg-slate-50 px-4 py-3 text-xs text-slate-600">
          {ela.reason || 'ELA forensic analysis is not applicable for this document format.'}
        </p>
      )}
    </section>
  );
}
