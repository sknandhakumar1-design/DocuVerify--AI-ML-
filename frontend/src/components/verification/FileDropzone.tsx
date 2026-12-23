import { useRef, useState } from 'react';
import { FileText, Image as ImageIcon, UploadCloud, X } from 'lucide-react';
import { ACCEPTED_EXTENSIONS } from '../../constants/navigation';
import { formatBytes } from '../../utils/format';

interface FileDropzoneProps {
  label?: string;
  hint?: string;
  file: File | null;
  onFileSelect: (file: File | null) => void;
  maxSizeMb?: number;
  disabled?: boolean;
  compact?: boolean;
}

export function FileDropzone({
  label = 'Drop a document to analyze',
  hint,
  file,
  onFileSelect,
  maxSizeMb = 10,
  disabled = false,
  compact = false,
}: FileDropzoneProps) {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [dragActive, setDragActive] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const resolvedHint = hint || `PDF, JPG, PNG, BMP, or TIFF · up to ${maxSizeMb} MB`;

  const validateAndSelect = (candidate: File | undefined) => {
    if (!candidate) return;
    setError(null);
    const ext = '.' + (candidate.name.split('.').pop() || '').toLowerCase();
    if (!ACCEPTED_EXTENSIONS.includes(ext as (typeof ACCEPTED_EXTENSIONS)[number])) {
      setError(`Unsupported format "${ext}". Allowed: ${ACCEPTED_EXTENSIONS.join(', ')}.`);
      return;
    }
    if (candidate.size === 0) {
      setError('Selected file is empty.');
      return;
    }
    if (candidate.size > maxSizeMb * 1024 * 1024) {
      setError(`File exceeds ${maxSizeMb} MB limit (${formatBytes(candidate.size)}).`);
      return;
    }
    onFileSelect(candidate);
  };

  if (file) {
    const isPdf = file.name.toLowerCase().endsWith('.pdf');
    return (
      <div className="rounded-lg border border-brand-200 bg-brand-50/50 px-3.5 py-3">
        <div className="flex items-center gap-3">
          <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-md bg-brand-100 text-brand-800">
            {isPdf ? <FileText className="h-4 w-4" /> : <ImageIcon className="h-4 w-4" />}
          </div>
          <div className="min-w-0 flex-1">
            <p className="truncate text-sm font-medium text-slate-900">{file.name}</p>
            <p className="font-mono text-[11px] text-slate-500">
              {formatBytes(file.size)} · {isPdf ? 'PDF' : 'IMAGE'}
            </p>
          </div>
          <button
            type="button"
            disabled={disabled}
            onClick={() => {
              setError(null);
              onFileSelect(null);
            }}
            className="rounded-md p-1.5 text-slate-400 transition hover:bg-white hover:text-slate-800 disabled:opacity-40"
            aria-label={`Remove ${file.name}`}
          >
            <X className="h-4 w-4" />
          </button>
        </div>
      </div>
    );
  }

  return (
    <div>
      <div
        role="button"
        tabIndex={disabled ? -1 : 0}
        onKeyDown={(e) => {
          if (!disabled && (e.key === 'Enter' || e.key === ' ')) {
            e.preventDefault();
            inputRef.current?.click();
          }
        }}
        onDragOver={(e) => {
          e.preventDefault();
          if (!disabled) setDragActive(true);
        }}
        onDragLeave={() => setDragActive(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragActive(false);
          if (!disabled) validateAndSelect(e.dataTransfer.files?.[0]);
        }}
        onClick={() => !disabled && inputRef.current?.click()}
        className={`flex cursor-pointer flex-col items-center justify-center rounded-lg border border-dashed text-center transition-colors duration-150 ${
          compact ? 'px-4 py-8' : 'px-6 py-12'
        } ${
          dragActive
            ? 'border-brand-600 bg-brand-50/70'
            : 'border-slate-300 bg-slate-50/60 hover:border-brand-600/70 hover:bg-brand-50/25'
        } ${disabled ? 'cursor-not-allowed opacity-60' : ''}`}
      >
        <input
          ref={inputRef}
          type="file"
          className="hidden"
          accept={ACCEPTED_EXTENSIONS.join(',')}
          onChange={(e) => {
            validateAndSelect(e.target.files?.[0]);
            e.target.value = '';
          }}
        />
        <div className="mb-3 flex h-10 w-10 items-center justify-center rounded-lg border border-slate-200 bg-white text-brand-700 shadow-sm">
          <UploadCloud className="h-5 w-5" />
        </div>
        <p className="text-sm font-medium text-slate-900">{label}</p>
        <p className="mt-1 text-xs text-slate-500">
          or <span className="font-medium text-brand-700 underline underline-offset-2">browse files</span> · {resolvedHint}
        </p>
      </div>
      {error && (
        <p className="mt-2 text-xs font-medium text-rose-700" role="alert">
          {error}
        </p>
      )}
    </div>
  );
}
