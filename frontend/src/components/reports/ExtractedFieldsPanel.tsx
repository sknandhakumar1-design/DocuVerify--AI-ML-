import { useState } from 'react';
import { ChevronDown, ChevronUp, FileText } from 'lucide-react';
import { Badge } from '../ui/Badge';
import { formatMoney } from '../../utils/format';
import type { ExplainableReport } from '../../types/api';

interface ExtractedFieldsPanelProps {
  meta: ExplainableReport['extraction_metadata'];
  invoice: ExplainableReport['extracted_data'];
}

export function ExtractedFieldsPanel({ meta, invoice }: ExtractedFieldsPanelProps) {
  const [showRaw, setShowRaw] = useState(false);

  const fields = [
    { label: 'Vendor / Entity', value: invoice.vendor_name },
    { label: 'Document Date', value: invoice.date },
    { label: 'Document / Invoice #', value: invoice.invoice_number },
    { label: 'Currency', value: invoice.currency },
    { label: 'Subtotal', value: invoice.subtotal !== null ? invoice.subtotal.toFixed(2) : null },
    { label: 'Tax', value: invoice.tax !== null ? invoice.tax.toFixed(2) : null },
    {
      label: 'Total Amount',
      value: invoice.total_amount !== null ? formatMoney(invoice.total_amount, invoice.currency) : null,
    },
    {
      label: 'Confidence / Source',
      value:
        meta.ocr_confidence !== null
          ? `${(meta.ocr_confidence * 100).toFixed(1)}% (${meta.source})`
          : meta.is_deterministic_text
          ? `Deterministic (${meta.source})`
          : meta.source,
    },
  ];

  return (
    <section className="dv-panel p-5">
      <div className="mb-4 flex items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <FileText className="h-4 w-4 text-brand-700" />
          <h2 className="text-sm font-semibold text-slate-900">Extracted Document Fields</h2>
        </div>
        <Badge status={meta.status} />
      </div>

      {meta.status === 'completed' ? (
        <div className="space-y-4">
          <dl className="grid grid-cols-2 gap-2.5 text-xs">
            {fields.map((f) => (
              <div key={f.label} className="rounded-lg border border-slate-200/70 bg-slate-50 px-3 py-2">
                <dt className="text-[11px] text-slate-500">{f.label}</dt>
                <dd className="mt-0.5 font-medium text-slate-900">
                  {f.value || <span className="font-normal italic text-slate-400">Not extracted</span>}
                </dd>
              </div>
            ))}
          </dl>

          {invoice.raw_text && (
            <div className="border-t border-slate-100 pt-3">
              <button
                type="button"
                onClick={() => setShowRaw((v) => !v)}
                className="flex w-full items-center justify-between text-xs font-medium text-slate-700 transition hover:text-brand-700"
              >
                <span className="font-mono text-[11px]">
                  Raw extracted text ({invoice.raw_text.length} chars)
                </span>
                {showRaw ? <ChevronUp className="h-4 w-4" /> : <ChevronDown className="h-4 w-4" />}
              </button>
              {showRaw && (
                <pre className="mt-2 max-h-56 overflow-auto whitespace-pre-wrap rounded-lg border border-navy-800 bg-navy-950 p-3 font-mono text-[11px] leading-relaxed text-slate-200">
                  {invoice.raw_text}
                </pre>
              )}
            </div>
          )}
        </div>
      ) : (
        <p className="rounded-lg border border-slate-200/70 bg-slate-50 px-4 py-3 text-xs text-slate-600">
          {meta.reason || 'No text could be extracted from this document.'}
        </p>
      )}
    </section>
  );
}
