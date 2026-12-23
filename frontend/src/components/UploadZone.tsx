/**
 * ForensiVision V5 Görsel Yükleme ve Yapılandırma (UploadZone) Bileşeni.
 *
 * Sürükle-bırak veya dosya seçici ile görsel kabul eder, seçilen görselin
 * önizlemesini gösterir, karar hassasiyet modunu seçtirir ve analizi başlatır.
 */
import { useRef, useState } from 'react';
import {
  UploadCloud,
  Sparkles,
  ScanSearch,
  Layers,
  ShieldAlert,
  Gauge,
  CheckCircle2,
  X,
} from 'lucide-react';
import type { SensitivityMode } from '../types';

/** UploadZone bileşeni özellik sözleşmesi. */
interface UploadZoneProps {
  selectedFile: File | null;
  previewUrl: string | null;
  sensitivity: SensitivityMode;
  disabled: boolean;
  onSelectFile: (file: File) => void;
  onClearFile: () => void;
  onSensitivityChange: (mode: SensitivityMode) => void;
  onStartAnalysis: () => void;
}

// Kabul edilen MIME görüntü türleri
const ACCEPTED_TYPES = ['image/jpeg', 'image/png', 'image/webp', 'image/tiff', 'image/bmp'];

/** Bayt cinsinden dosya boyutunu okunabilir B / KB / MB biçimine dönüştürür. */
function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

/**
 * Görsel yükleme, hassasiyet seçimi ve mimari özet kartlarını içeren ana giriş ekranı.
 */
export function UploadZone({
  selectedFile,
  previewUrl,
  sensitivity,
  disabled,
  onSelectFile,
  onClearFile,
  onSensitivityChange,
  onStartAnalysis,
}: UploadZoneProps) {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [dragging, setDragging] = useState(false);

  // Seçilen veya bırakılan ilk dosyanın desteklenen görüntü uzantısı/MIME türünde olduğunu doğrular
  const handleFiles = (files: FileList | null) => {
    if (!files || files.length === 0) return;
    const f = files[0];
    if (ACCEPTED_TYPES.includes(f.type) || /\.(jpe?g|png|webp|tiff?|bmp)$/i.test(f.name)) {
      onSelectFile(f);
    }
  };

  return (
    <div className="mx-auto flex w-full max-w-4xl flex-col gap-6">
      {/* Başlık */}
      <div className="text-center">
        <div className="mx-auto mb-3 inline-flex items-center gap-2 rounded-full border border-cyan-500/25 bg-cyan-500/10 px-3 py-1 text-[11px] font-medium text-cyan-300">
          <Sparkles className="h-3.5 w-3.5" />
          <span>3-Kademeli Çözünürlük Duyarlı Yapay Zekâ Motoru (ForensiVision V5)</span>
        </div>
        <h1 className="text-2xl font-bold tracking-tight text-white sm:text-3xl">
          Görselinizi Yükleyin, Adli İzi Saniyeler İçinde Görün
        </h1>
        <p className="mx-auto mt-2 max-w-2xl text-sm text-slate-400">
          SwinV2-Tiny + SRM/Bayar/DCT gürültü ve frekans analizi + 2B Öz-Korelasyon mimarisiyle
          Copy-Move ve Splicing manipülasyonlarını tespit eder ve yerelleştirir.
        </p>
      </div>

      {/* Yükleme Kartı */}
      <div className="rounded-2xl border border-slate-800/80 bg-slate-900/55 p-5 shadow-2xl backdrop-blur-xl sm:p-6">
        <input
          ref={inputRef}
          type="file"
          accept=".jpg,.jpeg,.png,.webp,.tif,.tiff,.bmp"
          className="hidden"
          onChange={(e) => handleFiles(e.target.files)}
        />

        {/* Dosya seçilmediyse sürükle-bırak alanı; seçildiyse önizleme ve hassasiyet ayarları */}
        {!selectedFile || !previewUrl ? (
          <div
            onDragOver={(e) => {
              e.preventDefault();
              setDragging(true);
            }}
            onDragLeave={() => setDragging(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDragging(false);
              handleFiles(e.dataTransfer.files);
            }}
            onClick={() => inputRef.current?.click()}
            role="button"
            tabIndex={0}
            onKeyDown={(e) => {
              if (e.key === 'Enter' || e.key === ' ') inputRef.current?.click();
            }}
            className={`group flex cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed px-6 py-14 text-center transition ${
              dragging
                ? 'border-cyan-400 bg-cyan-500/10 shadow-[0_0_30px_rgba(34,211,238,0.18)]'
                : 'border-slate-700/80 bg-slate-950/40 hover:border-cyan-500/60 hover:bg-slate-950/70'
            }`}
          >
            <div className="mb-4 flex h-14 w-14 items-center justify-center rounded-2xl bg-gradient-to-br from-cyan-500/20 to-indigo-500/20 ring-1 ring-cyan-400/30 transition group-hover:scale-105">
              <UploadCloud className="h-7 w-7 text-cyan-300" />
            </div>
            <p className="text-sm font-semibold text-slate-100">
              Görseli buraya sürükleyip bırakın veya <span className="text-cyan-300">dosya seçin</span>
            </p>
            <p className="mt-1.5 text-xs text-slate-400">
              Desteklenen formatlar: JPG, PNG, WebP, TIFF, BMP (Maks. 30 MB)
            </p>
            <div className="mt-4 flex flex-wrap justify-center gap-2 text-[10px] font-mono text-slate-400">
              <span className="rounded-md border border-slate-800 bg-slate-900 px-2 py-0.5">
                EXIF Yön Düzeltme
              </span>
              <span className="rounded-md border border-slate-800 bg-slate-900 px-2 py-0.5">
                6-Geçişli Merkez Örtüşme
              </span>
              <span className="rounded-md border border-slate-800 bg-slate-900 px-2 py-0.5">
                Hann Dikişsiz Maske
              </span>
            </div>
          </div>
        ) : (
          <div className="flex flex-col gap-5 sm:flex-row sm:items-center">
            <div className="relative h-52 w-full shrink-0 overflow-hidden rounded-xl border border-slate-700/80 bg-slate-950 sm:h-44 sm:w-56">
              <img
                src={previewUrl}
                alt={selectedFile.name}
                className="h-full w-full object-contain"
              />
              <button
                type="button"
                onClick={onClearFile}
                title="Görseli kaldır"
                className="absolute right-2 top-2 flex h-7 w-7 items-center justify-center rounded-full bg-slate-950/80 text-slate-300 ring-1 ring-slate-700 transition hover:bg-rose-500/80 hover:text-white"
              >
                <X className="h-4 w-4" />
              </button>
            </div>

            <div className="flex min-w-0 flex-1 flex-col gap-4">
              <div>
                <div className="flex items-center gap-2 text-xs text-emerald-400">
                  <CheckCircle2 className="h-4 w-4" />
                  <span>Analize hazır</span>
                </div>
                <p className="mt-1 truncate text-base font-semibold text-white">
                  {selectedFile.name}
                </p>
                <p className="font-mono text-xs text-slate-400">
                  {formatBytes(selectedFile.size)}
                </p>
              </div>

              {/* Hassasiyet Seçici */}
              <div>
                <label className="mb-1.5 flex items-center gap-1.5 text-xs font-medium text-slate-300">
                  <Gauge className="h-3.5 w-3.5 text-cyan-400" />
                  Karar Hassasiyeti
                </label>
                <div className="grid grid-cols-2 gap-2">
                  <button
                    type="button"
                    onClick={() => onSensitivityChange('balanced')}
                    className={`rounded-xl border px-3 py-2 text-left transition ${
                      sensitivity === 'balanced'
                        ? 'border-cyan-500/60 bg-cyan-500/15 text-white'
                        : 'border-slate-800 bg-slate-950/50 text-slate-400 hover:border-slate-700'
                    }`}
                  >
                    <p className="text-xs font-semibold">Dengeli (%92 Temiz)</p>
                    <p className="text-[10px] text-slate-400">Daha yüksek yakalama oranı</p>
                  </button>
                  <button
                    type="button"
                    onClick={() => onSensitivityChange('strict')}
                    className={`rounded-xl border px-3 py-2 text-left transition ${
                      sensitivity === 'strict'
                        ? 'border-indigo-500/60 bg-indigo-500/15 text-white'
                        : 'border-slate-800 bg-slate-950/50 text-slate-400 hover:border-slate-700'
                    }`}
                  >
                    <p className="text-xs font-semibold">Sıkı (%95 Temiz)</p>
                    <p className="text-[10px] text-slate-400">Minimum yanlış alarm</p>
                  </button>
                </div>
              </div>

              <button
                type="button"
                disabled={disabled}
                onClick={onStartAnalysis}
                className="inline-flex w-full items-center justify-center gap-2 rounded-xl bg-gradient-to-r from-cyan-500 to-indigo-500 px-5 py-3 text-sm font-semibold text-white shadow-[0_0_25px_rgba(34,211,238,0.28)] transition hover:brightness-110 disabled:cursor-not-allowed disabled:opacity-50"
              >
                <ScanSearch className="h-4 w-4" />
                <span>Adli Analizi Başlat</span>
              </button>
            </div>
          </div>
        )}
      </div>

      {/* Mimari Kartları */}
      <div className="grid gap-3 sm:grid-cols-3">
        <div className="rounded-xl border border-slate-800/70 bg-slate-900/40 p-4">
          <div className="mb-2 inline-flex h-8 w-8 items-center justify-center rounded-lg bg-cyan-500/15 text-cyan-300">
            <Layers className="h-4 w-4" />
          </div>
          <h3 className="text-xs font-semibold text-slate-100">3-Akışlı Derin Analiz</h3>
          <p className="mt-1 text-[11px] leading-relaxed text-slate-400">
            RGB SwinV2-Tiny anlamsal omurga, SRM+Bayar gürültü ve 8×8 DCT frekans izleri birlikte işlenir.
          </p>
        </div>

        <div className="rounded-xl border border-slate-800/70 bg-slate-900/40 p-4">
          <div className="mb-2 inline-flex h-8 w-8 items-center justify-center rounded-lg bg-indigo-500/15 text-indigo-300">
            <ScanSearch className="h-4 w-4" />
          </div>
          <h3 className="text-xs font-semibold text-slate-100">Çok Ölçekli Tarama</h3>
          <p className="mt-1 text-[11px] leading-relaxed text-slate-400">
            512px üstü görseller 6 örtüşen pencereyle taranır ve 2B Hann penceresiyle dikişsiz birleştirilir.
          </p>
        </div>

        <div className="rounded-xl border border-slate-800/70 bg-slate-900/40 p-4">
          <div className="mb-2 inline-flex h-8 w-8 items-center justify-center rounded-lg bg-emerald-500/15 text-emerald-300">
            <ShieldAlert className="h-4 w-4" />
          </div>
          <h3 className="text-xs font-semibold text-slate-100">Dürüst &amp; Kalibreli Karar</h3>
          <p className="mt-1 text-[11px] leading-relaxed text-slate-400">
            9.610 görsellik veriyle kalibre edilmiş çözünürlük eşikleri; temiz kararda sıfır leke koruması.
          </p>
        </div>
      </div>

      {/* Akademik Kapsam Notu */}
      <p className="text-center text-[11px] text-slate-500">
        Akademik prototip uyarısı: Sistem yerel manipülasyonları (Copy-Move, Splicing) inceler.
        %100 yapay zekâ üretimi görseller, video kareleri ve çok küçük ekran görüntüleri kapsam dışıdır.
      </p>
    </div>
  );
}
