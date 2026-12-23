import type {
  ComparisonResult,
  ComparisonSummaryItem,
  DashboardStats,
  ExplainableReport,
  FullAnalysisApiResponse,
  HistoryResponse,
  Preferences,
  RuntimeCapabilities,
} from '../types/api';

const BASE = import.meta.env.VITE_API_BASE_URL || '';

async function parseError(res: Response): Promise<string> {
  try {
    const data = await res.json();
    if (typeof data?.detail === 'string') return data.detail;
    return JSON.stringify(data);
  } catch {
    return `${res.status} ${res.statusText}`;
  }
}

export async function checkHealth(): Promise<{ status: string; version: string }> {
  const res = await fetch(`${BASE}/health`);
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function fetchDashboardStats(): Promise<DashboardStats> {
  const res = await fetch(`${BASE}/api/v1/dashboard/stats`);
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export function uploadForFullAnalysis(
  file: File,
  onProgress?: (pct: number) => void,
): Promise<FullAnalysisApiResponse> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open('POST', `${BASE}/api/v1/full-analysis`);

    xhr.upload.onprogress = (e) => {
      if (e.lengthComputable && onProgress) {
        onProgress(Math.round((e.loaded / e.total) * 100));
      }
    };

    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300) {
        try {
          resolve(JSON.parse(xhr.responseText) as FullAnalysisApiResponse);
        } catch {
          reject(new Error('Invalid JSON response from server.'));
        }
      } else {
        try {
          const parsed = JSON.parse(xhr.responseText);
          reject(new Error(parsed.detail || `Request failed (${xhr.status})`));
        } catch {
          reject(new Error(`Request failed (${xhr.status} ${xhr.statusText})`));
        }
      }
    };

    xhr.onerror = () => reject(new Error('Network error while uploading document.'));

    const formData = new FormData();
    formData.append('file', file);
    xhr.send(formData);
  });
}

export async function fetchHistory(params: {
  search?: string;
  outcome?: string;
  risk_level?: string;
  limit?: number;
  offset?: number;
}): Promise<HistoryResponse> {
  const qs = new URLSearchParams();
  if (params.search) qs.set('search', params.search);
  if (params.outcome && params.outcome !== 'ALL') qs.set('outcome', params.outcome);
  if (params.risk_level && params.risk_level !== 'ALL') qs.set('risk_level', params.risk_level);
  qs.set('limit', String(params.limit ?? 50));
  qs.set('offset', String(params.offset ?? 0));

  const res = await fetch(`${BASE}/api/v1/history?${qs.toString()}`);
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function fetchVerificationReport(id: string): Promise<ExplainableReport> {
  const res = await fetch(`${BASE}/api/v1/history/${encodeURIComponent(id)}`);
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function deleteVerification(id: string): Promise<void> {
  const res = await fetch(`${BASE}/api/v1/history/${encodeURIComponent(id)}`, {
    method: 'DELETE',
  });
  if (!res.ok) throw new Error(await parseError(res));
}

export async function downloadReportPdf(id: string, filename?: string): Promise<void> {
  const res = await fetch(`${BASE}/api/v1/reports/${encodeURIComponent(id)}/pdf`);
  if (!res.ok) throw new Error(await parseError(res));
  const blob = await res.blob();
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  const stem = (filename || 'document').replace(/\.[^/.]+$/, '').replace(/[^A-Za-z0-9._-]/g, '_');
  a.download = `DocuVerify_Report_${stem}_${id.slice(0, 8)}.pdf`;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

export async function compareTwoDocuments(
  fileA: File,
  fileB: File,
): Promise<ComparisonResult> {
  const formData = new FormData();
  formData.append('file_a', fileA);
  formData.append('file_b', fileB);
  const res = await fetch(`${BASE}/api/v1/compare-documents`, {
    method: 'POST',
    body: formData,
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function fetchComparisons(): Promise<{ items: ComparisonSummaryItem[] }> {
  const res = await fetch(`${BASE}/api/v1/comparisons`);
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function fetchComparisonById(id: string): Promise<ComparisonResult> {
  const res = await fetch(`${BASE}/api/v1/comparisons/${encodeURIComponent(id)}`);
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function fetchRuntimeSettings(): Promise<{
  runtime: RuntimeCapabilities;
  preferences: Preferences;
}> {
  const res = await fetch(`${BASE}/api/v1/settings/runtime`);
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function updatePreferences(updates: Partial<Preferences>): Promise<Preferences> {
  const res = await fetch(`${BASE}/api/v1/settings/preferences`, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(updates),
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}
