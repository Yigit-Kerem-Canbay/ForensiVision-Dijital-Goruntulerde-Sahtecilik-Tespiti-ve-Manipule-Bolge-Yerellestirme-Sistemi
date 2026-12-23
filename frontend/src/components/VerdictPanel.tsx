/**
 * ForensiVision V5 Adli Karar ve Üst Veri Paneli (VerdictPanel) Bileşeni.
 *
 * Manipülasyon olasılığı skorunu, kalibreli karar eşiğini, analiz süresini,
 * uyarıları, pencere bazlı geçiş skorlarını ve EXIF üst veri özetini gösterir.
 */
import {
  ShieldCheck,
  ShieldAlert,
  AlertTriangle,
  Clock,
  Layers,
  Camera,
  FileCode2,
  BarChart3,
} from 'lucide-react';
import type { AnalysisRecord, VerdictType } from '../types';

/** VerdictPanel bileşeni özellik sözleşmesi. */
interface VerdictPanelProps {
  record: AnalysisRecord;
}

// Karar sınıfına göre kart, rozet, ilerleme çubuğu ve ikon stilleri
const VERDICT_STYLE: Record<
  VerdictType,
  { card: string; badge: string; bar: string; icon: typeof ShieldCheck }
> = {
  clean: {
    card: 'border-emerald-500/35 bg-gradient-to-br from-emerald-500/15 via-slate-900/70 to-slate-950/80 shadow-[0_0_30px_rgba(16,185,129,0.12)]',
    badge: 'bg-emerald-500/20 text-emerald-300 ring-1 ring-emerald-400/40',
    bar: 'bg-gradient-to-r from-emerald-500 to-teal-300',
    icon: ShieldCheck,
  },
  suspicious: {
    card: 'border-amber-500/35 bg-gradient-to-br from-amber-500/15 via-slate-900/70 to-slate-950/80 shadow-[0_0_30px_rgba(245,158,11,0.12)]',
    badge: 'bg-amber-500/20 text-amber-300 ring-1 ring-amber-400/40',
    bar: 'bg-gradient-to-r from-amber-500 to-yellow-300',
    icon: AlertTriangle,
  },
  tampered: {
    card: 'border-rose-500/40 bg-gradient-to-br from-rose-500/15 via-slate-900/70 to-slate-950/80 shadow-[0_0_30px_rgba(244,63,94,0.14)]',
    badge: 'bg-rose-500/20 text-rose-300 ring-1 ring-rose-400/40',
    bar: 'bg-gradient-to-r from-rose-500 to-orange-400',
    icon: ShieldAlert,
  },
};

// Tekli TTA ve 6-geçişli tarama anahtarları için Türkçe pencere etiketleri
const PASS_LABELS: Record<string, string> = {
  original: 'Orijinal Görünüm',
  hflip_tta: 'Yatay Ayna (TTA)',
  global: 'Global Sahne (512)',
  top_left: 'Sol Üst Karo',
  top_right: 'Sağ Üst Karo',
  bottom_left: 'Sol Alt Karo',
  bottom_right: 'Sağ Alt Karo',
  center: 'Merkez Karo',
};

/**
 * Seçili analiz kaydının adli kararını, pencere skorlarını ve EXIF bulgularını render eder.
 */
export function VerdictPanel({ record }: VerdictPanelProps) {
  // Olasılık, karar eşiği ve işaretli alan oranlarını yüzde gösterimine hazırla
  const st = VERDICT_STYLE[record.verdict];
  const Icon = st.icon;
  const scorePct = Math.round(record.tampered_probability * 1000) / 10;
  const thresholdPct = Math.round(record.decision_threshold * 1000) / 10;
  const areaPct = (record.tampered_area_ratio * 100).toFixed(2);
  const passEntries = Object.entries(record.pass_scores);

  return (
    <div className="flex flex-col gap-4">
      {/* Karar Kartı */}
      <div className={`rounded-2xl border p-5 backdrop-blur-xl ${st.card}`}>
        <div className="flex items-start gap-3">
          <div className={`flex h-11 w-11 shrink-0 items-center justify-center rounded-xl ${st.badge}`}>
            <Icon className="h-6 w-6" />
          </div>
          <div className="min-w-0 flex-1">
            <span className="text-[10px] font-semibold uppercase tracking-widest text-slate-400">
              V5 Adli Değerlendirme
            </span>
            <h2 className="mt-0.5 text-base font-bold text-white">{record.verdict_label_tr}</h2>
          </div>
        </div>

        {/* Skor & Eşik Çubuğu */}
        <div className="mt-5">
          <div className="mb-1.5 flex items-baseline justify-between">
            <span className="text-xs font-medium text-slate-300">Manipülasyon Olasılığı</span>
            <span className="font-mono text-xl font-bold text-white">%{scorePct.toFixed(1)}</span>
          </div>
          <div className="relative h-3 w-full overflow-hidden rounded-full bg-slate-800/90">
            <div
              className={`h-full rounded-full transition-all duration-500 ${st.bar}`}
              style={{ width: `${Math.min(100, Math.max(1, scorePct))}%` }}
            />
            {/* Eşik çizgisi */}
            <div
              title={`Karar Eşiği: %${thresholdPct}`}
              className="absolute inset-y-0 w-0.5 bg-white shadow-[0_0_8px_#fff]"
              style={{ left: `${Math.min(99, Math.max(1, thresholdPct))}%` }}
            />
          </div>
          <div className="mt-1.5 flex justify-between font-mono text-[10px] text-slate-400">
            <span>%0</span>
            <span className="text-slate-200">
              Eşik: %{thresholdPct.toFixed(1)} (
              {record.sensitivity === 'balanced' ? 'Dengeli @%92' : 'Sıkı @%95'})
            </span>
            <span>%100</span>
          </div>
        </div>

        {/* Özet Teknik Etiketler */}
        <div className="mt-4 grid grid-cols-2 gap-2 text-[11px]">
          <div className="rounded-lg border border-slate-800/70 bg-slate-950/55 px-3 py-2">
            <div className="flex items-center gap-1 text-slate-400">
              <Clock className="h-3 w-3" />
              <span>Analiz Süresi</span>
            </div>
            <p className="mt-0.5 font-mono font-semibold text-slate-100">
              {(record.elapsed_ms / 1000).toFixed(2)} sn
            </p>
          </div>
          <div className="rounded-lg border border-slate-800/70 bg-slate-950/55 px-3 py-2">
            <div className="flex items-center gap-1 text-slate-400">
              <Layers className="h-3 w-3" />
              <span>İşaretli Alan</span>
            </div>
            <p className="mt-0.5 font-mono font-semibold text-slate-100">%{areaPct}</p>
          </div>
        </div>
        <p className="mt-3 rounded-lg border border-slate-800/60 bg-slate-950/40 px-3 py-2 text-[11px] text-slate-300">
          {record.resolution_tier_label_tr}
        </p>
      </div>

      {/* Uyarılar */}
      {record.warnings.length > 0 && (
        <div className="rounded-2xl border border-amber-500/35 bg-amber-500/10 p-4">
          <div className="mb-1.5 flex items-center gap-2 text-xs font-semibold text-amber-300">
            <AlertTriangle className="h-4 w-4" />
            <span>Tespit Edilen Uyarılar</span>
          </div>
          <ul className="space-y-1 text-xs text-amber-100/90">
            {record.warnings.map((w, idx) => (
              <li key={idx} className="leading-relaxed">
                • {w}
              </li>
            ))}
          </ul>
        </div>
      )}

      {/* Geçiş Skorları (Pass Scores) */}
      {passEntries.length > 0 && (
        <div className="rounded-2xl border border-slate-800/80 bg-slate-900/55 p-4 backdrop-blur-xl">
          <div className="mb-3 flex items-center gap-2 text-xs font-semibold text-slate-200">
            <BarChart3 className="h-4 w-4 text-cyan-400" />
            <span>Pencere Bazlı Skor Dağılımı</span>
          </div>
          <div className="space-y-2.5">
            {passEntries.map(([key, val]) => {
              const p = Math.round(val * 1000) / 10;
              const over = val >= record.decision_threshold;
              return (
                <div key={key}>
                  <div className="mb-1 flex justify-between text-[11px]">
                    <span className="text-slate-300">{PASS_LABELS[key] ?? key}</span>
                    <span
                      className={`font-mono font-semibold ${
                        over ? 'text-rose-300' : 'text-slate-300'
                      }`}
                    >
                      %{p.toFixed(1)}
                    </span>
                  </div>
                  <div className="h-1.5 w-full overflow-hidden rounded-full bg-slate-800">
                    <div
                      className={`h-full rounded-full ${over ? 'bg-rose-400' : 'bg-cyan-400/80'}`}
                      style={{ width: `${Math.min(100, Math.max(2, p))}%` }}
                    />
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      )}

      {/* EXIF Üst Veri */}
      <div className="rounded-2xl border border-slate-800/80 bg-slate-900/55 p-4 backdrop-blur-xl">
        <div className="mb-3 flex items-center justify-between">
          <div className="flex items-center gap-2 text-xs font-semibold text-slate-200">
            <Camera className="h-4 w-4 text-indigo-400" />
            <span>EXIF Üst Veri İncelemesi</span>
          </div>
          {record.exif.format && (
            <span className="rounded bg-slate-800 px-1.5 py-0.5 font-mono text-[10px] text-slate-300">
              {record.exif.format}
            </span>
          )}
        </div>

        <dl className="space-y-2 text-xs">
          <div className="flex justify-between gap-3 border-b border-slate-800/60 pb-1.5">
            <dt className="text-slate-400">Kamera</dt>
            <dd className="text-right font-medium text-slate-200">
              {[record.exif.camera_make, record.exif.camera_model].filter(Boolean).join(' ') ||
                'Bulunamadı'}
            </dd>
          </div>
          <div className="flex justify-between gap-3 border-b border-slate-800/60 pb-1.5">
            <dt className="flex items-center gap-1 text-slate-400">
              <FileCode2 className="h-3 w-3" />
              Yazılım
            </dt>
            <dd
              className={`text-right font-medium ${
                record.exif.editing_software_detected ? 'text-amber-300' : 'text-slate-200'
              }`}
            >
              {record.exif.software || 'Belirtilmemiş'}
            </dd>
          </div>
          <div className="flex justify-between gap-3 border-b border-slate-800/60 pb-1.5">
            <dt className="text-slate-400">Çekim Tarihi</dt>
            <dd className="text-right font-mono text-[11px] text-slate-200">
              {record.exif.datetime_original || record.exif.datetime_modified || 'Yok'}
            </dd>
          </div>
          <div className="flex justify-between gap-3">
            <dt className="text-slate-400">EXIF Durumu</dt>
            <dd className="text-right text-slate-300">
              {record.exif.has_exif ? 'Mevcut' : 'Kayıt yok (ör. sosyal medya / PNG)'}
            </dd>
          </div>
        </dl>
      </div>
    </div>
  );
}
