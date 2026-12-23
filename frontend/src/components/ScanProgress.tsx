/**
 * ForensiVision V5 Canlı Tarama İlerleme (ScanProgress) Bileşeni.
 *
 * SSE akışından gelen adım bilgilerini kullanarak görsel üzerinde tarama
 * çizgisi animasyonu, ilerleme yüzdesi ve 4 aşamalı durum göstergesi sunar.
 */
import { Loader2, CheckCircle2, Radio } from 'lucide-react';
import type { ProgressEvent } from '../types';

/** ScanProgress bileşeni özellik sözleşmesi. */
interface ScanProgressProps {
  previewUrl: string;
  filename: string;
  progress: ProgressEvent | null;
}

// Kullanıcıya gösterilen dört temel analiz aşaması
const STAGES = [
  'EXIF üst verisi & yönlendirme',
  '3-akışlı derin özellik çıkarımı',
  'Ölçek/pencere bazlı tarama',
  'Hann birleştirme & karar',
];

/**
 * Devam eden adli analiz sürecini canlı ilerleme görselleştirmesiyle gösterir.
 */
export function ScanProgress({ previewUrl, filename, progress }: ScanProgressProps) {
  // Adım oranından yüzde ilerlemeyi ve aktif aşama indeksini türet
  const step = progress?.step ?? 0;
  const total = progress?.total ?? 6;
  const pct = total > 0 ? Math.min(100, Math.round((step / total) * 100)) : 12;
  const activeStage = pct < 20 ? 0 : pct < 55 ? 1 : pct < 90 ? 2 : 3;

  return (
    <div className="mx-auto flex w-full max-w-2xl flex-col gap-5 rounded-2xl border border-cyan-500/30 bg-slate-900/65 p-6 shadow-[0_0_50px_rgba(6,182,212,0.12)] backdrop-blur-xl">
      {/* Üst başlık ve anlık yüzde rozeti */}
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-2.5">
          <Radio className="h-4 w-4 animate-pulse text-cyan-400" />
          <span className="text-sm font-semibold text-white">Canlı Adli Tarama Sürüyor</span>
        </div>
        <span className="rounded-md bg-cyan-500/15 px-2 py-0.5 font-mono text-xs font-semibold text-cyan-300">
          %{pct}
        </span>
      </div>

      {/* Görsel üzerinde tarama çizgisi */}
      <div className="relative h-72 w-full overflow-hidden rounded-xl border border-slate-700/80 bg-slate-950">
        <img
          src={previewUrl}
          alt={filename}
          className="h-full w-full object-contain opacity-80"
        />
        <div className="animate-scanline pointer-events-none absolute inset-x-0 h-1 bg-gradient-to-r from-transparent via-cyan-300 to-transparent shadow-[0_0_24px_#22d3ee]" />
        <div className="pointer-events-none absolute inset-0 bg-gradient-to-t from-slate-950/80 via-transparent to-slate-950/30" />
        <div className="absolute bottom-3 left-3 right-3 flex items-center justify-between rounded-lg border border-slate-700/70 bg-slate-950/80 px-3 py-2 backdrop-blur-md">
          <div className="flex items-center gap-2 text-xs text-cyan-200">
            <Loader2 className="h-3.5 w-3.5 animate-spin" />
            <span>{progress?.label ?? 'ForensiVision V5 motoru başlatılıyor...'}</span>
          </div>
          {total > 0 && step > 0 && (
            <span className="font-mono text-[11px] text-slate-400">
              {step}/{total}
            </span>
          )}
        </div>
      </div>

      {/* İlerleme Çubuğu */}
      <div className="h-2 w-full overflow-hidden rounded-full bg-slate-800">
        <div
          className="h-full rounded-full bg-gradient-to-r from-cyan-400 via-sky-400 to-indigo-500 transition-all duration-300"
          style={{ width: `${Math.max(8, pct)}%` }}
        />
      </div>

      {/* Aşama göstergeleri */}
      <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
        {STAGES.map((stage, idx) => {
          const done = idx < activeStage;
          const active = idx === activeStage;
          return (
            <div
              key={stage}
              className={`flex items-center gap-1.5 rounded-lg border px-2.5 py-2 text-[10px] font-medium transition ${
                done
                  ? 'border-emerald-500/30 bg-emerald-500/10 text-emerald-300'
                  : active
                    ? 'border-cyan-500/40 bg-cyan-500/10 text-cyan-200'
                    : 'border-slate-800 bg-slate-950/40 text-slate-500'
              }`}
            >
              {done ? (
                <CheckCircle2 className="h-3.5 w-3.5 shrink-0" />
              ) : (
                <span
                  className={`h-2 w-2 shrink-0 rounded-full ${
                    active ? 'bg-cyan-400 animate-pulse' : 'bg-slate-700'
                  }`}
                />
              )}
              <span className="truncate">{stage}</span>
            </div>
          );
        })}
      </div>
    </div>
  );
}
