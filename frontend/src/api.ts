import type {
  AnalysisRecord,
  HealthResponse,
  HistoryResponse,
  ProgressEvent,
  SensitivityMode,
} from './types';

async function readErrorMessage(resp: Response): Promise<string> {
  try {
    const data = (await resp.json()) as { detail?: string; message?: string };
    if (data.detail) return data.detail;
    if (data.message) return data.message;
  } catch {
    // ignore JSON parse error
  }
  return `Sunucu hatası (HTTP ${resp.status})`;
}

export async function fetchHealth(): Promise<HealthResponse> {
  const resp = await fetch('/api/health');
  if (!resp.ok) {
    throw new Error(await readErrorMessage(resp));
  }
  return (await resp.json()) as HealthResponse;
}

export async function fetchHistory(limit = 50, offset = 0): Promise<HistoryResponse> {
  const resp = await fetch(`/api/history?limit=${limit}&offset=${offset}`);
  if (!resp.ok) {
    throw new Error(await readErrorMessage(resp));
  }
  return (await resp.json()) as HistoryResponse;
}

export async function fetchHistoryItem(recordId: string): Promise<AnalysisRecord> {
  const resp = await fetch(`/api/history/${encodeURIComponent(recordId)}`);
  if (!resp.ok) {
    throw new Error(await readErrorMessage(resp));
  }
  return (await resp.json()) as AnalysisRecord;
}

export async function deleteHistoryItem(recordId: string): Promise<void> {
  const resp = await fetch(`/api/history/${encodeURIComponent(recordId)}`, {
    method: 'DELETE',
  });
  if (!resp.ok) {
    throw new Error(await readErrorMessage(resp));
  }
}

export async function analyzeImageStream(
  file: File,
  sensitivity: SensitivityMode,
  onProgress: (ev: ProgressEvent) => void
): Promise<AnalysisRecord> {
  const formData = new FormData();
  formData.append('file', file);
  formData.append('sensitivity', sensitivity);

  const resp = await fetch('/api/analyze/stream', {
    method: 'POST',
    body: formData,
  });

  if (!resp.ok) {
    throw new Error(await readErrorMessage(resp));
  }
  if (!resp.body) {
    throw new Error('Canlı akış desteği bu tarayıcıda kullanılamıyor.');
  }

  const reader = resp.body.getReader();
  const decoder = new TextDecoder('utf-8');
  let buffer = '';
  let finalRecord: AnalysisRecord | null = null;

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    const chunks = buffer.split('\n\n');
    buffer = chunks.pop() ?? '';

    for (const chunk of chunks) {
      const lines = chunk.split('\n');
      for (const rawLine of lines) {
        const line = rawLine.trim();
        if (!line.startsWith('data:')) continue;
        const payloadText = line.slice(5).trim();
        if (!payloadText) continue;

        let event: {
          type: 'progress' | 'complete' | 'error';
          step?: number;
          total?: number;
          label?: string;
          result?: AnalysisRecord;
          message?: string;
        };
        try {
          event = JSON.parse(payloadText);
        } catch {
          continue;
        }

        if (event.type === 'progress') {
          onProgress({
            step: event.step ?? 0,
            total: event.total ?? 1,
            label: event.label ?? 'Analiz ediliyor...',
          });
        } else if (event.type === 'error') {
          throw new Error(event.message ?? 'Analiz sırasında bir hata oluştu.');
        } else if (event.type === 'complete' && event.result) {
          finalRecord = event.result;
        }
      }
    }
  }

  // Kalan tamponu kontrol et
  const tail = buffer.trim();
  if (!finalRecord && tail.startsWith('data:')) {
    try {
      const event = JSON.parse(tail.slice(5).trim()) as {
        type: string;
        result?: AnalysisRecord;
        message?: string;
      };
      if (event.type === 'error') {
        throw new Error(event.message ?? 'Analiz sırasında bir hata oluştu.');
      }
      if (event.type === 'complete' && event.result) {
        finalRecord = event.result;
      }
    } catch {
      // ignore trailing noise
    }
  }

  if (!finalRecord) {
    throw new Error('Sunucudan analiz sonucu alınamadı.');
  }
  return finalRecord;
}
