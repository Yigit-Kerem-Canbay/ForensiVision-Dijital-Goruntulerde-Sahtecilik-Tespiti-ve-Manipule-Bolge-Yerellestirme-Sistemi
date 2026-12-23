/**
 * ForensiVision V5 Etkileşimli Adli Görüntü İnceleyici (ForensicViewer) Bileşeni.
 *
 * Orijinal görsel, ısı haritası bindirmesi, ikili maske ve sürgülü karşılaştırma
 * modları arasında geçiş yapılmasını ve çıktıların (PNG/JPG/JSON/Yazdır) dışa
 * aktarılmasını sağlar.
 */
import { useRef, useState } from 'react';
import {
  SplitSquareHorizontal,
  Flame,
  Binary,
  Image as ImageIcon,
  Download,
  FileJson,
  Printer,
  MoveHorizontal,
} from 'lucide-react';
import type { AnalysisRecord } from '../types';

/** ForensicViewer bileşeni özellik sözleşmesi. */
interface ForensicViewerProps {
  record: AnalysisRecord;
}

/** İnceleyicinin desteklediği dört görsel görünüm modu. */
type ViewMode = 'compare' | 'heatmap' | 'mask' | 'original';

/**
 * Analiz edilen görselin manipülasyon haritalarını etkileşimli olarak görüntüler.
 */
export function ForensicViewer({ record }: ForensicViewerProps) {
  // Görünüm modu, sürgü yüzdesi ve ısı haritası opaklık durumları
  const [mode, setMode] = useState<ViewMode>('compare');
  const [sliderPct, setSliderPct] = useState<number>(50);
  const [opacity, setOpacity] = useState<number>(78);
  const containerRef = useRef<HTMLDivElement | null>(null);
  const draggingRef = useRef(false);

  // İşaretçi X koordinatını kapsayıcı genişliğine göre %0–100 aralığına dönüştürür
  const updateSliderFromClientX = (clientX: number) => {
    const el = containerRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    const pct = ((clientX - rect.left) / Math.max(1, rect.width)) * 100;
    setSliderPct(Math.max(0, Math.min(100, pct)));
  };

  // Analiz kaydının tamamını formatlı JSON dosyası olarak indirir
  const handleDownloadJson = () => {
    const blob = new Blob([JSON.stringify(record, null, 2)], {
      type: 'application/json;charset=utf-8',
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `forensivision_rapor_${record.id.slice(0, 8)}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  // Üst araç çubuğundaki görünüm modu sekmeleri
  const modes: { id: ViewMode; label: string; icon: typeof Flame }[] = [
    { id: 'compare', label: 'Karşılaştırma', icon: SplitSquareHorizontal },
    { id: 'heatmap', label: 'Isı Haritası', icon: Flame },
    { id: 'mask', label: 'İkili Maske', icon: Binary },
    { id: 'original', label: 'Orijinal', icon: ImageIcon },
  ];

  return (
    <div className="flex flex-col gap-4 rounded-2xl border border-slate-800/80 bg-slate-900/55 p-4 backdrop-blur-xl sm:p-5">
      {/* Üst araç çubuğu */}
      <div className="no-print flex flex-wrap items-center justify-between gap-3">
        <div className="inline-flex flex-wrap gap-1 rounded-xl border border-slate-800 bg-slate-950/70 p-1">
          {modes.map((m) => {
            const Icon = m.icon;
            const active = mode === m.id;
            return (
              <button
                key={m.id}
                type="button"
                onClick={() => setMode(m.id)}
                className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition ${
                  active
                    ? 'bg-cyan-500/20 text-cyan-200 ring-1 ring-cyan-500/40'
                    : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                <Icon className="h-3.5 w-3.5" />
                <span>{m.label}</span>
              </button>
            );
          })}
        </div>

        <span className="font-mono text-[11px] text-slate-400">
          {record.filename} • {record.image_size.width}×{record.image_size.height}px
        </span>
      </div>

      {/* Görsel Sahnesi */}
      <div className="relative overflow-hidden rounded-xl border border-slate-800 bg-[#05080f]">
        {mode === 'compare' && (
          <div
            ref={containerRef}
            onPointerDown={(e) => {
              draggingRef.current = true;
              (e.currentTarget as HTMLDivElement).setPointerCapture(e.pointerId);
              updateSliderFromClientX(e.clientX);
            }}
            onPointerMove={(e) => {
              if (!draggingRef.current) return;
              updateSliderFromClientX(e.clientX);
            }}
            onPointerUp={() => {
              draggingRef.current = false;
            }}
            className="relative mx-auto flex min-h-[320px] max-h-[580px] cursor-ew-resize select-none items-center justify-center overflow-hidden touch-none"
          >
            {/* Alt katman: Orijinal */}
            <img
              src={record.assets.original}
              alt="Orijinal"
              draggable={false}
              className="max-h-[580px] w-full object-contain"
            />
            {/* Üst katman: Overlay (soldan kesilmiş) */}
            <img
              src={record.assets.overlay}
              alt="Isı haritası bindirmesi"
              draggable={false}
              className="pointer-events-none absolute inset-0 h-full w-full object-contain"
              style={{ clipPath: `inset(0 0 0 ${sliderPct}%)` }}
            />
            {/* Dikey perde çizgisi */}
            <div
              className="pointer-events-none absolute inset-y-0 w-0.5 bg-cyan-300 shadow-[0_0_12px_#22d3ee]"
              style={{ left: `${sliderPct}%` }}
            >
              <div className="absolute left-1/2 top-1/2 flex h-8 w-8 -translate-x-1/2 -translate-y-1/2 items-center justify-center rounded-full border border-cyan-300 bg-slate-950/90 text-cyan-200 shadow-lg">
                <MoveHorizontal className="h-4 w-4" />
              </div>
            </div>
            <span className="pointer-events-none absolute left-3 top-3 rounded-md bg-slate-950/80 px-2 py-0.5 text-[10px] font-semibold uppercase tracking-wider text-slate-200 backdrop-blur">
              Orijinal
            </span>
            <span className="pointer-events-none absolute right-3 top-3 rounded-md bg-cyan-950/80 px-2 py-0.5 text-[10px] font-semibold uppercase tracking-wider text-cyan-200 ring-1 ring-cyan-500/30 backdrop-blur">
              V5 Analiz
            </span>
          </div>
        )}

        {mode === 'heatmap' && (
          <div className="relative flex min-h-[320px] max-h-[580px] items-center justify-center">
            <img
              src={record.assets.original}
              alt="Orijinal"
              className="max-h-[580px] w-full object-contain"
            />
            <img
              src={record.assets.heatmap}
              alt="Isı Haritası"
              className="pointer-events-none absolute inset-0 h-full w-full object-contain transition-opacity"
              style={{ opacity: opacity / 100 }}
            />
          </div>
        )}

        {mode === 'mask' && (
          <div className="flex min-h-[320px] max-h-[580px] items-center justify-center bg-black">
            <img
              src={record.assets.mask}
              alt="İkili Maske"
              className="max-h-[580px] w-full object-contain"
            />
          </div>
        )}

        {mode === 'original' && (
          <div className="flex min-h-[320px] max-h-[580px] items-center justify-center">
            <img
              src={record.assets.original}
              alt="Orijinal"
              className="max-h-[580px] w-full object-contain"
            />
          </div>
        )}
      </div>

      {/* Opaklık ayarı (sadece Isı Haritası modunda) */}
      {mode === 'heatmap' && (
        <div className="no-print flex items-center gap-3 rounded-xl border border-slate-800 bg-slate-950/60 px-4 py-2.5">
          <span className="text-xs font-medium text-slate-300">Isı Haritası Opaklığı</span>
          <input
            type="range"
            min={0}
            max={100}
            value={opacity}
            onChange={(e) => setOpacity(Number(e.target.value))}
            className="flex-1 accent-cyan-400"
          />
          <span className="w-10 text-right font-mono text-xs text-cyan-300">%{opacity}</span>
        </div>
      )}

      {/* İndirme eylemleri */}
      <div className="no-print flex flex-wrap gap-2">
        <a
          href={record.assets.overlay}
          download={`forensivision_overlay_${record.id.slice(0, 8)}.jpg`}
          className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700/80 bg-slate-950/70 px-3 py-1.5 text-xs font-medium text-slate-200 transition hover:border-cyan-500/50 hover:text-cyan-200"
        >
          <Download className="h-3.5 w-3.5" />
          Bindirme İndir
        </a>
        <a
          href={record.assets.mask}
          download={`forensivision_mask_${record.id.slice(0, 8)}.png`}
          className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700/80 bg-slate-950/70 px-3 py-1.5 text-xs font-medium text-slate-200 transition hover:border-cyan-500/50 hover:text-cyan-200"
        >
          <Download className="h-3.5 w-3.5" />
          Maske İndir
        </a>
        <button
          type="button"
          onClick={handleDownloadJson}
          className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700/80 bg-slate-950/70 px-3 py-1.5 text-xs font-medium text-slate-200 transition hover:border-cyan-500/50 hover:text-cyan-200"
        >
          <FileJson className="h-3.5 w-3.5" />
          JSON Rapor
        </button>
        <button
          type="button"
          onClick={() => window.print()}
          className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700/80 bg-slate-950/70 px-3 py-1.5 text-xs font-medium text-slate-200 transition hover:border-cyan-500/50 hover:text-cyan-200"
        >
          <Printer className="h-3.5 w-3.5" />
          Yazdır
        </button>
      </div>
    </div>
  );
}
