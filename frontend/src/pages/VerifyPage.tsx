import { useState } from 'react';
import { CheckCircle2, Info, Loader2, ShieldCheck } from 'lucide-react';
import { uploadForFullAnalysis } from '../api/client';
import { ErrorBanner } from '../components/ui/ErrorBanner';
import { PageHeader } from '../components/ui/PageHeader';
import { DocumentPreview } from '../components/verification/DocumentPreview';
import { FileDropzone } from '../components/verification/FileDropzone';
import type { ExplainableReport } from '../types/api';

interface Props {
  maxUploadSizeMb: number;
  onAnalysisComplete: (report: ExplainableReport) => void;
}

const STAGES = [
  { id: 'integrity', label: 'File Policy & SHA-256', desc: 'Format signature, size check, and digest.' },
  { id: 'ela', label: 'ELA Forensic Signal', desc: 'JPEG re-compression variance & 4×4 grid scan.' },
  { id: 'cnn', label: 'Forgery CNN Inference', desc: 'Runs when trained checkpoint is available.' },
  { id: 'extract', label: 'Text & Field Extraction', desc: 'pypdf for digital PDFs, OCR for scans.' },
  { id: 'rules', label: 'Deterministic Rule Audit', desc: 'Arithmetic, date, and completeness rules.' },
];

export function VerifyPage({ maxUploadSizeMb, onAnalysisComplete }: Props) {
  const [file, setFile] = useState<File | null>(null);
  const [uploading, setUploading] = useState(false);
  const [progress, setProgress] = useState(0);
  const [error, setError] = useState<string | null>(null);

  const handleAnalyze = async () => {
    if (!file) return;
    setUploading(true);
    setProgress(0);
    setError(null);
    try {
      const response = await uploadForFullAnalysis(file, setProgress);
      if (response.explainable_report) {
        onAnalysisComplete(response.explainable_report);
      } else {
        setError('Server returned a response without an explainable report payload.');
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Verification failed.');
    } finally {
      setUploading(false);
    }
  };

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="Primary Workflow"
        title="Verify Document"
        description="Submit a financial document, receipt, or PDF to run forensic ELA, text extraction, rule-based checks, and ML verification where available."
      />

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        {/* Upload & Preview Desk */}
        <div className="dv-panel space-y-5 p-6 lg:col-span-2">
          <FileDropzone
            file={file}
            onFileSelect={(f) => {
              setFile(f);
              setError(null);
              setProgress(0);
            }}
            maxSizeMb={maxUploadSizeMb}
            disabled={uploading}
          />

          {file && <DocumentPreview file={file} title="Selected Document Preview" />}

          {error && <ErrorBanner message={error} onDismiss={() => setError(null)} />}

          {uploading && (
            <div className="space-y-2 rounded-lg border border-brand-200 bg-brand-50/60 p-4">
              <div className="flex items-center justify-between text-xs font-medium text-brand-800">
                <span className="flex items-center gap-2">
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  {progress < 100
                    ? 'Uploading document securely...'
                    : 'Running forensic & extraction pipeline...'}
                </span>
                <span className="font-mono tabular-nums">{progress}%</span>
              </div>
              <div className="h-1.5 w-full overflow-hidden rounded-full bg-brand-100">
                <div
                  className="h-full rounded-full bg-brand-700 transition-all duration-200"
                  style={{ width: `${progress}%` }}
                />
              </div>
            </div>
          )}

          <div className="flex flex-col items-stretch justify-between gap-3 border-t border-slate-100 pt-4 sm:flex-row sm:items-center">
            <div className="flex items-center gap-2 text-xs text-slate-500">
              <Info className="h-3.5 w-3.5 shrink-0 text-slate-400" />
              Unavailable ML/OCR modules report honestly — no fake scores are produced.
            </div>
            <button
              type="button"
              disabled={!file || uploading}
              onClick={handleAnalyze}
              className="dv-btn-primary sm:w-auto"
            >
              {uploading ? (
                <>
                  <Loader2 className="h-4 w-4 animate-spin" /> Analyzing...
                </>
              ) : (
                <>
                  <ShieldCheck className="h-4 w-4" /> Run Verification
                </>
              )}
            </button>
          </div>
        </div>

        {/* Pipeline Spec Rail */}
        <aside className="dv-panel h-fit p-5">
          <p className="dv-eyebrow mb-3 text-brand-700">Pipeline Stages</p>
          <ol className="space-y-3.5">
            {STAGES.map((stage, i) => (
              <li key={stage.id} className="flex items-start gap-3">
                <span className="flex h-6 w-6 shrink-0 items-center justify-center rounded-md border border-slate-200 bg-slate-50 font-mono text-[11px] font-semibold text-slate-600">
                  {i + 1}
                </span>
                <div>
                  <div className="text-xs font-semibold text-slate-900">{stage.label}</div>
                  <p className="mt-0.5 text-[11px] leading-relaxed text-slate-500">{stage.desc}</p>
                </div>
              </li>
            ))}
          </ol>

          <div className="mt-5 rounded-lg border border-slate-200/80 bg-slate-50 p-3.5 text-[11px] text-slate-600">
            <div className="mb-1 flex items-center gap-1.5 font-semibold text-slate-800">
              <CheckCircle2 className="h-3.5 w-3.5 text-brand-700" />
              Supported Formats
            </div>
            <p className="font-mono text-[10px] text-slate-500">
              .PDF · .JPG · .JPEG · .PNG · .BMP · .TIFF
            </p>
            <p className="mt-1 text-slate-500">Max file size: {maxUploadSizeMb} MB (validated server-side).</p>
          </div>
        </aside>
      </div>
    </div>
  );
}
