/**
 * ForensiVision V5 Frontend TypeScript Tip Tanımları.
 *
 * FastAPI backend uç noktalarıyla paylaşılan istek/yanıt veri sözleşmelerini,
 * EXIF üst veri yapılarını ve SSE ilerleme olaylarını tanımlar.
 */

/** Karar eşiği hassasiyet modu (`balanced`: Dengeli, `strict`: Sıkı). */
export type SensitivityMode = 'balanced' | 'strict';
/** Analiz sonucunda atanan üç seviyeli adli karar sınıfı. */
export type VerdictType = 'clean' | 'suspicious' | 'tampered';

/** Çözünürlük kademesine göre çıkarım modu ve karar eşiklerini tutan yapılandırma. */
export interface TierConfig {
  mode: 'single_tta' | 'six_pass';
  balanced: number;
  strict: number;
  label_tr: string;
}

/** `/api/health` uç noktasından dönen sunucu ve model durum yanıtı. */
export interface HealthResponse {
  status: 'ok' | 'degraded';
  model_loaded: boolean;
  load_error: string | null;
  device: string | null;
  model_version: string;
  tiers: Record<string, TierConfig>;
}

/** Görüntüden çıkarılan EXIF kamera, yazılım ve tarih üst verileri. */
export interface ExifMetadata {
  has_exif: boolean;
  format?: string;
  camera_make?: string | null;
  camera_model?: string | null;
  software?: string | null;
  datetime_original?: string | null;
  datetime_modified?: string | null;
  orientation?: number | null;
  editing_software_detected?: boolean;
  editing_software_note?: string | null;
  raw_summary?: Record<string, string>;
}

/** Bir analiz kaydına ait görsel çıktıların `/api/assets/...` URL haritası. */
export interface AssetUrls {
  original: string;
  heatmap: string;
  overlay: string;
  mask: string;
  thumb: string;
}

/** Veritabanında saklanan ve API üzerinden sunulan tam analiz kaydı. */
export interface AnalysisRecord {
  id: string;
  created_at: string;
  filename: string;
  file_size_bytes: number;
  image_size: { width: number; height: number };
  verdict: VerdictType;
  verdict_label_tr: string;
  is_tampered: boolean;
  tampered_probability: number;
  decision_threshold: number;
  sensitivity: SensitivityMode;
  resolution_tier: string;
  resolution_tier_label_tr: string;
  inference_mode: 'single_tta' | 'six_pass';
  tampered_area_ratio: number;
  elapsed_ms: number;
  warnings: string[];
  exif: ExifMetadata;
  pass_scores: Record<string, number>;
  assets: AssetUrls;
}

/** Geçmiş analizlerin karar sınıfına göre özet sayımları. */
export interface HistoryStats {
  total: number;
  clean: number;
  suspicious: number;
  tampered: number;
}

/** `/api/history` uç noktasından dönen sayfalı liste ve istatistik yanıtı. */
export interface HistoryResponse {
  items: AnalysisRecord[];
  stats: HistoryStats;
}

/** SSE akışı üzerinden iletilen anlık tarama adımı olayı. */
export interface ProgressEvent {
  step: number;
  total: number;
  label: string;
}
