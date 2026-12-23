import { useEffect, useState } from 'react';
import { FileText, Maximize2, X } from 'lucide-react';
import { formatBytes } from '../../utils/format';

interface DocumentPreviewProps {
  file: File;
  title?: string;
  compact?: boolean;
}

export function DocumentPreview({ file, title, compact = false }: DocumentPreviewProps) {
  const [objectUrl, setObjectUrl] = useState<string | null>(null);
  const [expanded, setExpanded] = useState(false);

  const isImage = file.type.startsWith('image/') || /\.(jpg|jpeg|png|bmp|tiff|tif)$/i.test(file.name);
  const isPdf = file.type === 'application/pdf' || /\.pdf$/i.test(file.name);

  useEffect(() => {
    const url = URL.createObjectURL(file);
    setObjectUrl(url);
    return () => {
      URL.revokeObjectURL(url);
    };
  }, [file]);

  if (!objectUrl) return null;

  return (
    <>
      <div className="overflow-hidden rounded-lg border border-slate-200 bg-slate-50">
        <div className="flex items-center justify-between border-b border-slate-200/80 bg-white px-3 py-2 text-xs">
          <span className="truncate font-medium text-slate-700">
            {title || 'Document Preview'}
          </span>
          <div className="flex items-center gap-2">
            <span className="font-mono text-[10px] text-slate-400">{formatBytes(file.size)}</span>
            {isImage && (
              <button
                type="button"
                onClick={() => setExpanded(true)}
                className="rounded p-1 text-slate-400 hover:bg-slate-100 hover:text-slate-700"
                title="Expand preview"
                aria-label="Expand preview"
              >
                <Maximize2 className="h-3.5 w-3.5" />
              </button>
            )}
          </div>
        </div>

        <div
          className={`flex items-center justify-center bg-slate-100/70 p-3 ${
            compact ? 'h-48' : 'h-64'
          }`}
        >
          {isImage ? (
            <img
              src={objectUrl}
              alt={`Preview of ${file.name}`}
              className="max-h-full max-w-full rounded border border-slate-200 bg-white object-contain shadow-sm"
            />
          ) : isPdf ? (
            <div className="flex h-full w-full flex-col items-center justify-center overflow-hidden rounded border border-slate-200 bg-white">
              <object
                data={objectUrl}
                type="application/pdf"
                className="h-full w-full"
                aria-label={`PDF preview of ${file.name}`}
              >
                <div className="flex flex-col items-center justify-center gap-2 p-6 text-center text-xs text-slate-500">
                  <FileText className="h-8 w-8 text-slate-300" />
                  <p className="font-medium text-slate-700">{file.name}</p>
                  <p>PDF inline preview is unavailable in this browser.</p>
                </div>
              </object>
            </div>
          ) : (
            <div className="flex flex-col items-center gap-2 text-xs text-slate-500">
              <FileText className="h-7 w-7 text-slate-300" />
              <span>Preview unavailable for this format</span>
            </div>
          )}
        </div>
      </div>

      {expanded && isImage && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-navy-950/80 p-6 backdrop-blur-sm"
          onClick={() => setExpanded(false)}
          role="dialog"
          aria-modal="true"
          aria-label={`Full preview of ${file.name}`}
        >
          <div className="relative max-h-[90vh] max-w-4xl" onClick={(e) => e.stopPropagation()}>
            <button
              type="button"
              onClick={() => setExpanded(false)}
              className="absolute -right-3 -top-3 flex h-8 w-8 items-center justify-center rounded-full bg-white text-slate-700 shadow-elevated hover:bg-slate-100"
              aria-label="Close preview"
            >
              <X className="h-4 w-4" />
            </button>
            <img
              src={objectUrl}
              alt={`Full preview of ${file.name}`}
              className="max-h-[85vh] max-w-full rounded-lg border border-slate-700 bg-white object-contain"
            />
          </div>
        </div>
      )}
    </>
  );
}
