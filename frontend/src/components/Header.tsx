/**
 * ForensiVision V5 Üst Başlık (Header) Bileşeni.
 *
 * Uygulama logosunu, geçmiş kenar çubuğu açma/kapama düğmesini, özet analiz
 * istatistiklerini, sunucu/model hazırlık rozetini ve "Yeni Analiz" eylemini sunar.
 */
import { Plus, ShieldCheck, Activity, Cpu, PanelLeft } from 'lucide-react';
import type { HealthResponse, HistoryStats } from '../types';

/** Header bileşeni özellik (props) sözleşmesi. */
interface HeaderProps {
  health: HealthResponse | null;
  stats: HistoryStats;
  sidebarOpen: boolean;
  onToggleSidebar: () => void;
  onNewAnalysis: () => void;
  showNewButton: boolean;
}

/**
 * Sabit üst gezinme ve sistem durum çubuğunu render eder.
 */
export function Header({
  health,
  stats,
  sidebarOpen,
  onToggleSidebar,
  onNewAnalysis,
  showNewButton,
}: HeaderProps) {
  // Backend sağlık yanıtında modelin belleğe yüklenip yüklenmediğini kontrol et
  const isReady = health?.model_loaded === true;

  return (
    <header className="no-print sticky top-0 z-30 border-b border-slate-800/80 bg-[#060913]/85 backdrop-blur-xl">
      <div className="flex h-16 items-center justify-between gap-4 px-4 sm:px-6">
        {/* Sol: Sidebar + Marka */}
        <div className="flex items-center gap-3">
          <button
            type="button"
            onClick={onToggleSidebar}
            title={sidebarOpen ? 'Geçmiş panelini gizle' : 'Geçmiş panelini göster'}
            className="flex h-9 w-9 items-center justify-center rounded-lg border border-slate-800 bg-slate-900/70 text-slate-300 transition hover:border-cyan-500/50 hover:text-cyan-300"
          >
            <PanelLeft className="h-4 w-4" />
          </button>

          <div className="flex items-center gap-2.5">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-gradient-to-br from-cyan-500/25 to-indigo-500/25 ring-1 ring-cyan-400/40 shadow-[0_0_20px_rgba(34,211,238,0.18)]">
              <ShieldCheck className="h-5 w-5 text-cyan-300" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <span className="text-sm font-bold tracking-tight text-white sm:text-base">
                  ForensiVision
                </span>
                <span className="rounded-md border border-cyan-500/30 bg-cyan-500/10 px-1.5 py-0.5 font-mono text-[10px] font-semibold uppercase tracking-wider text-cyan-300">
                  V5 AI Lab
                </span>
              </div>
              <p className="hidden text-[11px] text-slate-400 sm:block">
                Dijital Görüntülerde Sahtecilik Tespiti &amp; Manipüle Bölge Yerelleştirme
              </p>
            </div>
          </div>
        </div>

        {/* Sağ: Durum rozetleri + İstatistik + Yeni Analiz */}
        <div className="flex items-center gap-2 sm:gap-3">
          {/* Toplam analiz ve karar dağılımı özet şeridi */}
          {stats.total > 0 && (
            <div className="hidden items-center gap-2 rounded-full border border-slate-800 bg-slate-900/70 px-3 py-1 text-[11px] font-medium text-slate-300 lg:flex">
              <Activity className="h-3.5 w-3.5 text-slate-400" />
              <span>{stats.total} Analiz</span>
              <span className="text-slate-600">•</span>
              <span className="text-emerald-400">{stats.clean} Temiz</span>
              <span className="text-amber-400">{stats.suspicious} Şüpheli</span>
              <span className="text-rose-400">{stats.tampered} Kirli</span>
            </div>
          )}

          {/* V5 çıkarım motoru ve donanım cihazı (CPU/CUDA) hazırlık rozeti */}
          <div
            className={`flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-[11px] font-medium ${
              isReady
                ? 'border-emerald-500/30 bg-emerald-500/10 text-emerald-300'
                : 'border-amber-500/30 bg-amber-500/10 text-amber-300'
            }`}
          >
            <span
              className={`h-2 w-2 rounded-full ${
                isReady ? 'bg-emerald-400 shadow-[0_0_8px_#34d399]' : 'bg-amber-400 animate-pulse'
              }`}
            />
            <span className="hidden sm:inline">
              {isReady ? 'V5 Motor Hazır' : health ? 'Model Bekleniyor' : 'Bağlanıyor...'}
            </span>
            {isReady && health?.device && (
              <span className="hidden items-center gap-1 font-mono text-[10px] text-emerald-200/80 md:inline-flex">
                <Cpu className="h-3 w-3" />
                {health.device.toUpperCase()}
              </span>
            )}
          </div>

          {/* Aktif sonuç veya tarama varken yeni görsel yüklemeye dönüş düğmesi */}
          {showNewButton && (
            <button
              type="button"
              onClick={onNewAnalysis}
              className="inline-flex items-center gap-1.5 rounded-lg bg-gradient-to-r from-cyan-500 to-indigo-500 px-3 py-1.5 text-xs font-semibold text-white shadow-[0_0_16px_rgba(34,211,238,0.22)] transition hover:brightness-110"
            >
              <Plus className="h-3.5 w-3.5" />
              <span>Yeni Analiz</span>
            </button>
          )}
        </div>
      </div>
    </header>
  );
}
