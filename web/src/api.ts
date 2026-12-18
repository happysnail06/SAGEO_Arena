import { useEffect, useState } from 'react';

interface Resource<T> {
  path: string | null;
  data: T | null;
  error: string | null;
  loading: boolean;
}

export function useResource<T>(path: string | null, revision = 0) {
  const [result, setResult] = useState<Resource<T>>({
    path: null, data: null, error: null, loading: false,
  });
  useEffect(() => {
    if (!path) return;
    const controller = new AbortController();
    setResult(previous => ({
      path, data: previous.path === path ? previous.data : null, error: null, loading: true,
    }));
    void (async () => {
      try {
        const response = await fetch(path, { signal: controller.signal });
        if (!response.ok) {
          const body: unknown = await response.json();
          const detail = typeof body === 'object' && body !== null && 'detail' in body && typeof body.detail === 'string'
            ? body.detail : `Request failed (${response.status})`;
          throw new Error(detail);
        }
        const data: T = await response.json();
        if (!controller.signal.aborted) setResult({ path, data, error: null, loading: false });
      } catch (error) {
        if (!controller.signal.aborted) {
          setResult({ path, data: null, error: error instanceof Error ? error.message : String(error), loading: false });
        }
      }
    })();
    return () => controller.abort();
  }, [path, revision]);
  return result.path === path ? result : { path, data: null, error: null, loading: Boolean(path) };
}

export function download(name: string, content: string, type: string) {
  const url = URL.createObjectURL(new Blob([content], { type }));
  const link = document.createElement('a');
  link.href = url;
  link.download = name;
  link.click();
  URL.revokeObjectURL(url);
}

export function passageCsv(rows: Record<string, string | number | null>[]) {
  const columns = ['id', 'doc_id', 'title', 'link', 'retrieval_rank', 'rerank_rank', 'context_position', 'citation_rank'];
  const cell = (value: string | number | null | undefined) => {
    const text = String(value ?? '');
    // Keep captured titles from becoming spreadsheet formulas.
    return `"${(/^[=+\-@\t\r]/.test(text) ? `'${text}` : text).replaceAll('"', '""')}"`;
  };
  return [columns.join(','), ...rows.map(row => columns.map(key => cell(row[key])).join(','))].join('\r\n');
}
