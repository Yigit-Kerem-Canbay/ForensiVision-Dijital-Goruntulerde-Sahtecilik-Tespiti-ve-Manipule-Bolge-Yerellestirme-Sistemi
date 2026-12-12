export type SensitivityMode = 'balanced' | 'strict';
export type VerdictType = 'clean' | 'suspicious' | 'tampered';

export interface TierConfig {
  mode: 'single_tta' | 'six_pass';
  balanced: number;
  strict: number;
  label_tr: string;
}

export interface HealthResponse {
  status: 'ok' | 'degraded';
  model_loaded: boolean;
  load_error: string | null;
  device: string | null;
  model_version: string;
  tiers: Record<string, TierConfig>;
}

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

export interface AssetUrls {
  original: string;
  heatmap: string;
  overlay: string;
  mask: string;
  thumb: string;
}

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

export interface HistoryStats {
  total: number;
  clean: number;
  suspicious: number;
  tampered: number;
}

export interface HistoryResponse {
  items: AnalysisRecord[];
  stats: HistoryStats;
}

export interface ProgressEvent {
  step: number;
  total: number;
  label: string;
}
