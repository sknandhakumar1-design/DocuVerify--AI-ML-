import { BrainCircuit } from 'lucide-react';
import { Badge } from '../ui/Badge';
import type { ExplainableReport } from '../../types/api';

interface MlPredictionsPanelProps {
  forgery: ExplainableReport['forgery_analysis'];
  expense: ExplainableReport['expense_analysis'];
  anomaly: ExplainableReport['anomaly_analysis'];
}

export function MlPredictionsPanel({ forgery, expense, anomaly }: MlPredictionsPanelProps) {
  const models = [
    {
      name: 'Forgery Detection CNN',
      arch: 'ResNet50 + ELA dual-stream',
      status: forgery.status,
      detail:
        forgery.status === 'completed'
          ? `${forgery.prediction_label} · ${((forgery.confidence ?? 0) * 100).toFixed(1)}% confidence`
          : forgery.reason || 'Not executed in this environment.',
    },
    {
      name: 'Expense Categorizer',
      arch: 'TF-IDF + XGBoost',
      status: expense.status,
      detail:
        expense.status === 'completed'
          ? `${expense.category} · ${((expense.confidence ?? 0) * 100).toFixed(1)}% confidence`
          : expense.reason || 'Not executed in this environment.',
    },
    {
      name: 'Anomaly Detector',
      arch: 'Isolation Forest + RobustScaler',
      status: anomaly.status,
      detail:
        anomaly.status === 'completed'
          ? `${anomaly.is_anomaly ? 'Flagged anomalous' : 'Normal pattern'} · score ${anomaly.anomaly_score?.toFixed(4)}`
          : anomaly.reason || 'Not executed in this environment.',
    },
  ];

  return (
    <section className="dv-panel p-5">
      <div className="mb-4 flex items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <BrainCircuit className="h-4 w-4 text-brand-700" />
          <h2 className="text-sm font-semibold text-slate-900">ML Model Predictions</h2>
        </div>
        <span className="rounded bg-slate-100 px-2 py-0.5 font-mono text-[10px] font-medium text-slate-600">
          LEARNED MODELS
        </span>
      </div>

      <div className="space-y-2.5">
        {models.map((m) => (
          <div
            key={m.name}
            className="rounded-lg border border-slate-200/80 bg-slate-50/50 px-3.5 py-2.5"
          >
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <span className="text-xs font-semibold text-slate-900">{m.name}</span>
                <span className="ml-2 font-mono text-[10px] text-slate-400">{m.arch}</span>
              </div>
              <Badge status={m.status} />
            </div>
            <p className="mt-1 text-xs leading-relaxed text-slate-600">{m.detail}</p>
          </div>
        ))}

        {forgery.status === 'completed' && forgery.heatmap_base64 && (
          <div className="rounded-lg border border-brand-200 bg-brand-50/30 p-3">
            <div className="mb-2 flex flex-wrap items-center justify-between gap-2 text-[11px]">
              <span className="font-semibold text-slate-900">
                Grad-CAM Attention Overlay (ResNet50 layer4)
              </span>
              <span className="rounded bg-brand-100 px-1.5 py-0.5 font-mono text-[10px] font-medium text-brand-800">
                MODEL EXPLAINABILITY
              </span>
            </div>
            <div className="flex justify-center rounded bg-navy-950 p-2">
              <img
                src={`data:image/png;base64,${forgery.heatmap_base64}`}
                alt="Grad-CAM model attention overlay"
                className="max-h-56 w-auto rounded object-contain"
              />
            </div>
            <p className="mt-2 text-[11px] text-slate-500">
              Highlights spatial regions influencing the neural network decision. Reported separately from JPEG Error Level Analysis.
            </p>
          </div>
        )}
      </div>
    </section>
  );
}
