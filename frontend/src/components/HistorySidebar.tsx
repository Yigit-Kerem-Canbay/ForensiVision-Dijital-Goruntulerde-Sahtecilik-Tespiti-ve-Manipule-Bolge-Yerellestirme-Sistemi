/**
 * ForensiVision V5 Geçmiş Analizler Kenar Çubuğu (HistorySidebar) Bileşeni.
 *
 * SQLite veritabanında saklanan geçmiş analiz kayıtlarını küçük önizleme,
 * olasılık skoru, karar rozeti ve silme eylemiyle listeler.
 */
import { Clock, Trash2, Image as ImageIcon } from 'lucide-react';
import type { AnalysisRecord, VerdictType } from '../types';

/** HistorySidebar bileşeni özellik sözleşmesi. */
interface HistorySidebarProps {
  items: AnalysisRecord[];
  activeId: string | null;
  loading: boolean;
  onSelect: (record: AnalysisRecord) => void;
  onDelete: (recordId: string) => void;
}

// Karar türüne göre küçük önizleme üzerindeki durum noktası renkleri
const VERDICT_DOT: Record<VerdictType, string> = {
  clean: 'bg-emerald-400 shadow-[0_0_8px_#34d399]',
  suspicious: 'bg-amber-400 shadow-[0_0_8px_#fbbf24]',
  tampered: 'bg-rose-400 shadow-[0_0_8px_#fb7185]',
};

// Karar türüne göre kısa Türkçe etiketler
const VERDICT_SHORT: Record<VerdictType, string> = {
  clean: 'Temiz',
  suspicious: 'Şüpheli',
  tampered: 'Manipülasyon',
};

/** ISO-8601 tarih dizesini Türkçe kısa gün/ay ve saat biçimine çevirir. */
function formatTime(iso: string): string {
  try {
    const d = new Date(iso);
    return d.toLocaleString('tr-TR', {
      day: '2-digit',
      month: '2-digit',
      hour: '2-digit',
      minute: '2-digit',
    });
  } catch {
    return iso;
  }
}

/**
 * Geçmiş analiz kayıtlarını kaydırılabilir bir kenar çubuğunda listeler.
 */
export function HistorySidebar({
  items,
  activeId,
  loading,
  onSelect,
  onDelete,
}: HistorySidebarProps) {
  return (
    <aside className="no-print flex h-full w-full flex-col border-r border-slate-800/80 bg-slate-950/60 backdrop-blur-xl lg:w-72 xl:w-80">
      {/* Kenar çubuğu başlığı ve toplam kayıt sayacı */}
      <div className="flex items-center justify-between border-b border-slate-800/70 px-4 py-3">
        <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-300">
          <Clock className="h-3.5 w-3.5 text-cyan-400" />
          <span>Geçmiş Analizler</span>
        </div>
        <span className="rounded-md bg-slate-900 px-2 py-0.5 font-mono text-[10px] text-slate-400">
          {items.length}
        </span>
      </div>

      {/* Kayıt listesi: yükleme iskeleti, boş durum veya seçilebilir analiz kartları */}
      <div className="flex-1 overflow-y-auto p-3 space-y-2">
        {loading && items.length === 0 ? (
          <div className="space-y-2">
            {[1, 2, 3].map((n) => (
              <div
                key={n}
                className="h-16 animate-pulse rounded-xl border border-slate-800/60 bg-slate-900/50"
              />
            ))}
          </div>
        ) : items.length === 0 ? (
          <div className="flex flex-col items-center justify-center rounded-xl border border-dashed border-slate-800 bg-slate-900/20 px-4 py-10 text-center">
            <ImageIcon className="mb-2 h-6 w-6 text-slate-600" />
            <p className="text-xs font-medium text-slate-400">Henüz analiz kaydı yok</p>
            <p className="mt-1 text-[11px] text-slate-500">
              Yüklediğiniz her görsel SQLite veritabanına güvenle kaydedilir.
            </p>
          </div>
        ) : (
          items.map((item) => {
            const isSelected = item.id === activeId;
            return (
              <div
                key={item.id}
                role="button"
                tabIndex={0}
                onClick={() => onSelect(item)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' || e.key === ' ') onSelect(item);
                }}
                className={`group flex cursor-pointer items-center gap-3 rounded-xl border p-2.5 transition ${
                  isSelected
                    ? 'border-cyan-500/50 bg-cyan-500/10 shadow-[0_0_20px_rgba(34,211,238,0.08)]'
                    : 'border-slate-800/70 bg-slate-900/40 hover:border-slate-700 hover:bg-slate-900/75'
                }`}
              >
                <div className="relative h-12 w-12 shrink-0 overflow-hidden rounded-lg border border-slate-800 bg-slate-900">
                  <img
                    src={item.assets.thumb}
                    alt={item.filename}
                    className="h-full w-full object-cover"
                    loading="lazy"
                  />
                  <span
                    className={`absolute bottom-1 right-1 h-2.5 w-2.5 rounded-full ring-2 ring-slate-950 ${
                      VERDICT_DOT[item.verdict]
                    }`}
                  />
                </div>

                <div className="min-w-0 flex-1">
                  <p className="truncate text-xs font-semibold text-slate-200">{item.filename}</p>
                  <div className="mt-1 flex items-center gap-1.5 text-[10px]">
                    <span className="font-mono font-semibold text-cyan-300">
                      %{(item.tampered_probability * 100).toFixed(1)}
                    </span>
                    <span className="text-slate-600">•</span>
                    <span className="truncate text-slate-400">{VERDICT_SHORT[item.verdict]}</span>
                  </div>
                  <div className="mt-0.5 flex items-center justify-between text-[10px] text-slate-500">
                    <span className="font-mono">
                      {item.image_size.width}×{item.image_size.height}
                    </span>
                    <span>{formatTime(item.created_at)}</span>
                  </div>
                </div>

                <button
                  type="button"
                  title="Kaydı sil"
                  onClick={(e) => {
                    e.stopPropagation();
                    onDelete(item.id);
                  }}
                  className="rounded-md p-1.5 text-slate-500 opacity-0 transition hover:bg-rose-500/15 hover:text-rose-400 group-hover:opacity-100"
                >
                  <Trash2 className="h-3.5 w-3.5" />
                </button>
              </div>
            );
          })
        )}
      </div>
    </aside>
  );
}
