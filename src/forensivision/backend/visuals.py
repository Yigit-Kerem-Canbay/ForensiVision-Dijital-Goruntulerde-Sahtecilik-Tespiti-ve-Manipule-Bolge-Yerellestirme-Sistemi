"""
ForensiVision V5 — Web Arayüzü İçin Görsel Çıktı Üretici (Visual Bundle).

Her analiz için Unicode-güvenli (`cv2.imencode` + `Path.write_bytes`) biçimde şu
dosyaları üretir:
- `original.jpg` : EXIF yönlendirmesi düzeltilmiş orijinal görsel (max 1400px)
- `heatmap.png`  : Saydam kanallı (BGRA) `COLORMAP_INFERNO` ısı haritası
- `overlay.jpg`  : Isı haritası + (kirli kararda) keskin ikili maske konturu
- `mask.png`     : İkili (0/255) manipülasyon maskesi
- `thumb.jpg`    : Geçmiş paneli için küçük önizleme (max 240px)
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from forensivision.fusion.v5_engine import ForensiVisionV5Result

# HTTP üzerinden erişimine izin verilen çıktı görseli dosya adları
ALLOWED_ASSET_FILES: frozenset[str] = frozenset(
    {
        "original.jpg",
        "heatmap.png",
        "overlay.jpg",
        "mask.png",
        "thumb.jpg",
    }
)


def _write_encoded(path: Path, ext: str, image: np.ndarray, params: list[int] | None = None) -> None:
    """Windows Unicode yollarında sorunsuz çalışan görsel kayıt yardımcısı."""
    ok, buf = cv2.imencode(ext, image, params or [])
    if not ok:
        raise RuntimeError(f"Görsel kodlanamadı: {path.name}")
    path.write_bytes(buf.tobytes())


def _resize_max_side(
    image: np.ndarray,
    max_side: int,
    interpolation: int = cv2.INTER_AREA,
) -> np.ndarray:
    """En-boy oranını koruyarak uzun kenarı `max_side` piksel ile sınırlar."""
    h, w = image.shape[:2]
    long_side = max(h, w)
    if long_side <= max_side:
        return image
    scale = float(max_side) / float(long_side)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(image, (new_w, new_h), interpolation=interpolation)


def build_asset_urls(record_id: str) -> dict[str, str]:
    """Kayıt kimliği için tüm görsel varlık URL sözlüğünü döndürür."""
    base = f"/api/assets/{record_id}"
    return {
        "original": f"{base}/original.jpg",
        "heatmap": f"{base}/heatmap.png",
        "overlay": f"{base}/overlay.jpg",
        "mask": f"{base}/mask.png",
        "thumb": f"{base}/thumb.jpg",
    }


def save_visual_bundle(
    asset_dir: Path,
    image_bgr: np.ndarray,
    result: ForensiVisionV5Result,
    max_display_side: int = 1400,
) -> dict[str, str]:
    """Analiz sonuçlarından web-dostu görsel setini diske kaydeder."""
    asset_dir.mkdir(parents=True, exist_ok=True)

    # Görüntüyü web gösterim boyutuna ölçekle ve olasılık/maske haritalarını aynı boyuta hizala
    disp_bgr = _resize_max_side(image_bgr, max_display_side, interpolation=cv2.INTER_AREA)
    dh, dw = disp_bgr.shape[:2]

    prob = np.clip(result.probability_map.astype(np.float32), 0.0, 1.0)
    if prob.shape[:2] != (dh, dw):
        prob = cv2.resize(prob, (dw, dh), interpolation=cv2.INTER_LINEAR)

    mask = result.binary_mask
    if mask.shape[:2] != (dh, dw):
        mask = cv2.resize(mask, (dw, dh), interpolation=cv2.INTER_NEAREST)

    # 1. Orijinal görsel
    _write_encoded(asset_dir / "original.jpg", ".jpg", disp_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])

    # 2. Saydam kanallı Inferno ısı haritası (temiz pikseller saydam kalır)
    prob_u8 = np.clip(prob * 255.0, 0.0, 255.0).astype(np.uint8)
    heat_bgr = cv2.applyColorMap(prob_u8, cv2.COLORMAP_INFERNO)
    alpha_u8 = np.clip(prob * 255.0 * 1.15, 0.0, 235.0).astype(np.uint8)
    heat_bgra = np.dstack([heat_bgr, alpha_u8])
    _write_encoded(asset_dir / "heatmap.png", ".png", heat_bgra)

    # 3. Overlay (ısı haritası bindirmesi + kirli kararda maske konturu)
    blend_alpha = np.clip(prob * 0.80, 0.0, 0.80)[..., None]
    overlay_f = disp_bgr.astype(np.float32) * (1.0 - blend_alpha) + heat_bgr.astype(np.float32) * blend_alpha
    overlay_bgr = np.clip(overlay_f, 0.0, 255.0).astype(np.uint8)

    if result.is_tampered and np.count_nonzero(mask) > 0:
        bin_u8 = (mask > 127).astype(np.uint8)
        contours, _ = cv2.findContours(bin_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        thickness = max(2, int(round(max(dh, dw) / 450.0)))
        cv2.drawContours(overlay_bgr, contours, -1, (90, 255, 255), thickness)

    _write_encoded(asset_dir / "overlay.jpg", ".jpg", overlay_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])

    # 4. İkili maske
    mask_u8 = ((mask > 127).astype(np.uint8)) * 255
    _write_encoded(asset_dir / "mask.png", ".png", mask_u8)

    # 5. Küçük önizleme (thumbnail)
    thumb_bgr = _resize_max_side(disp_bgr, 240, interpolation=cv2.INTER_AREA)
    _write_encoded(asset_dir / "thumb.jpg", ".jpg", thumb_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 82])

    return {
        "original": "original.jpg",
        "heatmap": "heatmap.png",
        "overlay": "overlay.jpg",
        "mask": "mask.png",
        "thumb": "thumb.jpg",
    }
