/**
 * ForensiVision V5 Backend API İstemcisi.
 *
 * Sağlık yoklaması, geçmiş analiz yönetimi ve SSE (Server-Sent Events) tabanlı
 * canlı görsel analiz akışı için HTTP yardımcı fonksiyonlarını içerir.
 */
import type {
  AnalysisRecord,
  HealthResponse,
  HistoryResponse,
  ProgressEvent,
  SensitivityMode,
} from './types';

/**
 * Hata yanıtından okunabilir bir mesaj çıkarır; JSON çözümlenemezse HTTP durum kodunu döndürür.
 */
async function readErrorMessage(resp: Response): Promise<string> {
  try {
    const data = (await resp.json()) as { detail?: string; message?: string };
    if (data.detail) return data.detail;
    if (data.message) return data.message;
  } catch {
    // JSON ayrıştırma hatasını yoksay ve genel HTTP durum mesajına düş
  }
  return `Sunucu hatası (HTTP ${resp.status})`;
}

/** Sunucu ve V5 model yükleme durumunu sorgular. */
export async function fetchHealth(): Promise<HealthResponse> {
  const resp = await fetch('/api/health');
  if (!resp.ok) {
    throw new Error(await readErrorMessage(resp));
  }
  return (await resp.json()) as HealthResponse;
}

/** Sayfalı geçmiş analiz kayıtlarını ve özet istatistikleri getirir. */
export async function fetchHistory(limit = 50, offset = 0): Promise<HistoryResponse> {
  const resp = await fetch(`/api/history?limit=${limit}&offset=${offset}`);
  if (!resp.ok) {
    throw new Error(await readErrorMessage(resp));
  }
  return (await resp.json()) as HistoryResponse;
}

/** Belirli bir kayıt kimliğine ait tek analiz detayını getirir. */
export async function fetchHistoryItem(recordId: string): Promise<AnalysisRecord> {
  const resp = await fetch(`/api/history/${encodeURIComponent(recordId)}`);
  if (!resp.ok) {
    throw new Error(await readErrorMessage(resp));
  }
  return (await resp.json()) as AnalysisRecord;
}

/** Belirtilen analiz kaydını ve ilişkili görsel varlıklarını siler. */
export async function deleteHistoryItem(recordId: string): Promise<void> {
  const resp = await fetch(`/api/history/${encodeURIComponent(recordId)}`, {
    method: 'DELETE',
  });
  if (!resp.ok) {
    throw new Error(await readErrorMessage(resp));
  }
}

/**
 * Görseli SSE akışı üzerinden analiz eder, ilerleme olaylarını `onProgress`
 * geri çağrısına iletir ve tamamlandığında nihai `AnalysisRecord` nesnesini döndürür.
 */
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

  // Akış okuyucusu ve UTF-8 metin çözücüsü ile SSE olaylarını parça parça oku
  const reader = resp.body.getReader();
  const decoder = new TextDecoder('utf-8');
  let buffer = '';
  let finalRecord: AnalysisRecord | null = null;

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    // SSE olayları çift yeni satır (\n\n) ile ayrılır; tamamlanmamış son parça tamponda tutulur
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

        // Olay türüne göre ilerleme bildir, hata fırlat veya nihai kaydı sakla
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

  // Akış kapandığında tamponda kalan son SSE satırını kontrol et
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
      // Kuyruktaki eksik/bozuk veri parçasını yoksay
    }
  }

  if (!finalRecord) {
    throw new Error('Sunucudan analiz sonucu alınamadı.');
  }
  return finalRecord;
}
