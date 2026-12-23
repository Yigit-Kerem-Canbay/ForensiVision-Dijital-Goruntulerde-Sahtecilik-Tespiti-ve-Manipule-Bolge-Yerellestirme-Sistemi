/**
 * ForensiVision V5 Ana Uygulama Bileşeni.
 *
 * Sunucu sağlık yoklamasını, geçmiş analiz listesini, dosya yükleme akışını,
 * canlı SSE tarama ilerlemesini ve sonuç/karar panellerini koordine eder.
 */
import { useCallback, useEffect, useState } from 'react';
import { AlertCircle, X } from 'lucide-react';
import {
  analyzeImageStream,
  deleteHistoryItem,
  fetchHealth,
  fetchHistory,
} from './api';
import { ForensicViewer } from './components/ForensicViewer';
import { Header } from './components/Header';
import { HistorySidebar } from './components/HistorySidebar';
import { ScanProgress } from './components/ScanProgress';
import { UploadZone } from './components/UploadZone';
import { VerdictPanel } from './components/VerdictPanel';
import type {
  AnalysisRecord,
  HealthResponse,
  HistoryStats,
  ProgressEvent,
  SensitivityMode,
} from './types';

// Geçmiş yüklenemediğinde veya boşken kullanılacak varsayılan istatistik nesnesi
const EMPTY_STATS: HistoryStats = { total: 0, clean: 0, suspicious: 0, tampered: 0 };

/**
 * ForensiVision V5 Studio'nun kök arayüz bileşeni.
 */
export default function App() {
  // Sunucu durumu ve geçmiş kenar çubuğu durumları
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [history, setHistory] = useState<AnalysisRecord[]>([]);
  const [stats, setStats] = useState<HistoryStats>(EMPTY_STATS);
  const [historyLoading, setHistoryLoading] = useState<boolean>(true);
  const [sidebarOpen, setSidebarOpen] = useState<boolean>(true);

  // Dosya seçimi, önizleme URL'si ve hassasiyet modu durumları
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [sensitivity, setSensitivity] = useState<SensitivityMode>('balanced');

  // Aktif analiz, canlı ilerleme ve hata bildirimi durumları
  const [analyzing, setAnalyzing] = useState<boolean>(false);
  const [progress, setProgress] = useState<ProgressEvent | null>(null);
  const [activeRecord, setActiveRecord] = useState<AnalysisRecord | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  // Geçmiş analizleri ve özet istatistikleri backend API'den çeker
  const loadHistory = useCallback(async () => {
    try {
      const res = await fetchHistory();
      setHistory(res.items);
      setStats(res.stats);
    } catch {
      // backend henüz başlamamış olabilir
    } finally {
      setHistoryLoading(false);
    }
  }, []);

  // Açılışta sağlık ve geçmiş bilgisini al; ardından 15 saniyede bir sağlık yoklaması yap
  useEffect(() => {
    fetchHealth()
      .then(setHealth)
      .catch(() => setHealth(null));
    void loadHistory();

    const timer = window.setInterval(() => {
      fetchHealth()
        .then(setHealth)
        .catch(() => setHealth(null));
    }, 15000);
    return () => window.clearInterval(timer);
  }, [loadHistory]);

  // Önizleme nesne URL'si değiştiğinde veya bileşen söküldüğünde belleği serbest bırak
  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl);
    };
  }, [previewUrl]);

  // Kullanıcı yeni bir dosya seçtiğinde önceki önizlemeyi temizleyip yenisini oluşturur
  const handleSelectFile = (file: File) => {
    setErrorMsg(null);
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setSelectedFile(file);
    setPreviewUrl(URL.createObjectURL(file));
  };

  // Seçili görseli ve önizleme bağlantısını sıfırlar
  const handleClearFile = () => {
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setSelectedFile(null);
    setPreviewUrl(null);
  };

  // Aktif sonucu temizleyip kullanıcıyı yeni yükleme ekranına döndürür
  const handleNewAnalysis = () => {
    setErrorMsg(null);
    setActiveRecord(null);
    setProgress(null);
    handleClearFile();
  };

  // Seçili görseli SSE akışıyla backend'e gönderir ve adım adım ilerlemeyi izler
  const handleStartAnalysis = async () => {
    if (!selectedFile) return;
    setErrorMsg(null);
    setActiveRecord(null);
    setAnalyzing(true);
    setProgress({ step: 0, total: 6, label: 'Görsel sunucuya iletiliyor...' });

    try {
      const record = await analyzeImageStream(selectedFile, sensitivity, (ev) => {
        setProgress(ev);
      });
      setActiveRecord(record);
      await loadHistory();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Analiz sırasında beklenmeyen bir hata oluştu.');
    } finally {
      setAnalyzing(false);
      setProgress(null);
    }
  };

  // Kenar çubuğundan geçmiş bir analiz seçildiğinde aktif görünümü günceller
  const handleSelectHistory = (record: AnalysisRecord) => {
    setErrorMsg(null);
    setAnalyzing(false);
    setActiveRecord(record);
  };

  // Geçmiş kaydını siler ve aktif görünümdeki kayıtsa ekranı temizler
  const handleDeleteHistory = async (recordId: string) => {
    try {
      await deleteHistoryItem(recordId);
      if (activeRecord?.id === recordId) {
        setActiveRecord(null);
      }
      await loadHistory();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Kayıt silinemedi.');
    }
  };

  return (
    <div className="bg-lab-grid flex min-h-screen flex-col">
      {/* Üst gezinme ve sistem durum çubuğu */}
      <Header
        health={health}
        stats={stats}
        sidebarOpen={sidebarOpen}
        onToggleSidebar={() => setSidebarOpen((v) => !v)}
        onNewAnalysis={handleNewAnalysis}
        showNewButton={Boolean(activeRecord) || analyzing}
      />

      <div className="flex flex-1 overflow-hidden">
        {/* Geçmiş analizler kenar çubuğu (masaüstü görünümde) */}
        {sidebarOpen && (
          <div className="hidden lg:block lg:h-[calc(100vh-4rem)] lg:sticky lg:top-16">
            <HistorySidebar
              items={history}
              activeId={activeRecord?.id ?? null}
              loading={historyLoading}
              onSelect={handleSelectHistory}
              onDelete={handleDeleteHistory}
            />
          </div>
        )}

        {/* Ana çalışma alanı: hata/model uyarıları ve duruma göre tarama, sonuç veya yükleme ekranı */}
        <main className="flex-1 overflow-y-auto px-4 py-6 sm:px-6 lg:px-8">
          {/* Hata bildirimi */}
          {errorMsg && (
            <div className="mx-auto mb-5 flex max-w-5xl items-center justify-between gap-3 rounded-xl border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-sm text-rose-200">
              <div className="flex items-center gap-2.5">
                <AlertCircle className="h-4 w-4 shrink-0 text-rose-400" />
                <span>{errorMsg}</span>
              </div>
              <button
                type="button"
                onClick={() => setErrorMsg(null)}
                className="rounded p-1 text-rose-300 hover:bg-rose-500/20"
              >
                <X className="h-4 w-4" />
              </button>
            </div>
          )}

          {/* Backend uyarısı */}
          {health && !health.model_loaded && (
            <div className="mx-auto mb-5 max-w-4xl rounded-xl border border-amber-500/40 bg-amber-500/10 px-4 py-3 text-xs text-amber-200">
              <strong>Model uyarısı:</strong> ForensiVision V5 ağırlık dosyası henüz yüklenemedi.
              {health.load_error ? ` (${health.load_error})` : ''}
            </div>
          )}

          {analyzing && previewUrl && selectedFile ? (
            <div className="flex min-h-[68vh] items-center justify-center">
              <ScanProgress
                previewUrl={previewUrl}
                filename={selectedFile.name}
                progress={progress}
              />
            </div>
          ) : activeRecord ? (
            <div className="mx-auto grid max-w-7xl gap-6 xl:grid-cols-[1fr_360px]">
              <ForensicViewer record={activeRecord} />
              <VerdictPanel record={activeRecord} />
            </div>
          ) : (
            <div className="flex min-h-[70vh] items-center justify-center">
              <UploadZone
                selectedFile={selectedFile}
                previewUrl={previewUrl}
                sensitivity={sensitivity}
                disabled={analyzing || health?.model_loaded === false}
                onSelectFile={handleSelectFile}
                onClearFile={handleClearFile}
                onSensitivityChange={setSensitivity}
                onStartAnalysis={handleStartAnalysis}
              />
            </div>
          )}
        </main>
      </div>
    </div>
  );
}
