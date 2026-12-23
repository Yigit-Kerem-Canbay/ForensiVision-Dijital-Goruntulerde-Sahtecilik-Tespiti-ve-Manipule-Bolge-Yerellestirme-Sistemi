"""
ForensiVision — EXIF Üst Veri (Metadata) Okuma ve Yönlendirme Düzeltme Yardımcıları.

Yüklenen görsellerden kamera bilgisi, çekim/düzenleme tarihi, yönlendirme (Orientation)
ve bilinen düzenleme yazılımlarının (Photoshop, GIMP, Lightroom vb.) izlerini güvenli
biçimde çıkarır. Bozuk veya EXIF içermeyen görsellerde asla hata fırlatmaz.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import ExifTags, Image, ImageOps

# EXIF Software alanında aranan bilinen görüntü düzenleme yazılımları
EDITING_SOFTWARE_KEYWORDS: tuple[str, ...] = (
    "photoshop",
    "gimp",
    "lightroom",
    "snapseed",
    "picsart",
    "canva",
    "pixelmator",
    "affinity",
    "facetune",
    "meitu",
    "adobe",
    "paint.net",
    "krita",
    "illustrator",
)


def _clean_exif_value(value: Any) -> str | None:
    """EXIF değerini JSON'a uygun, okunabilir ve kısa bir metne dönüştürür."""
    if value is None:
        return None
    if isinstance(value, bytes):
        try:
            text = value.decode("utf-8", errors="ignore").strip("\x00 ").strip()
        except Exception:
            return None
        if not text or not text.isprintable():
            return None
        return text[:200]
    if isinstance(value, (int, float, bool)):
        return str(value)
    if isinstance(value, str):
        text = value.strip("\x00 ").strip()
        if not text:
            return None
        # Kontrol karakterlerini temizle
        printable = "".join(ch for ch in text if ch.isprintable())
        return printable[:200] if printable else None
    try:
        text = str(value).strip()
        if not text or not all(ch.isprintable() for ch in text[:200]):
            return None
        return text[:200]
    except Exception:
        return None


def _empty_exif_result() -> dict[str, Any]:
    """EXIF verisi bulunamadığında veya okunamadığında döndürülen varsayılan boş yapı."""
    return {
        "has_exif": False,
        "camera_make": None,
        "camera_model": None,
        "software": None,
        "datetime_original": None,
        "datetime_modified": None,
        "orientation": None,
        "editing_software_detected": False,
        "editing_software_note": None,
        "raw_summary": {},
    }


def extract_exif_metadata(
    image_bytes: bytes | None = None,
    image_path: str | Path | None = None,
) -> dict[str, Any]:
    """
    Görsel baytlarından veya dosya yolundan güvenli EXIF üst verisi çıkarır.

    Döndürülen sözlük JSON serileştirilebilir alanlar içerir.
    """
    result = _empty_exif_result()
    if image_bytes is None and image_path is None:
        return result

    try:
        # Görseli bayt tamponundan veya dosya yolundan aç
        if image_bytes is not None:
            if not image_bytes:
                return result
            opener = io.BytesIO(image_bytes)
            img = Image.open(opener)
        else:
            img = Image.open(Path(image_path))  # type: ignore[arg-type]

        with img:
            exif_data = img.getexif()
            if not exif_data or len(exif_data) == 0:
                return result

            result["has_exif"] = True
            named: dict[str, Any] = {}
            for tag_id, val in exif_data.items():
                tag_name = ExifTags.TAGS.get(tag_id, str(tag_id))
                named[tag_name] = val

            # Alt IFD (Exif Offset) içinden DateTimeOriginal gibi alanları da çek
            try:
                sub_exif = exif_data.get_ifd(0x8769)
                if sub_exif:
                    for tag_id, val in sub_exif.items():
                        tag_name = ExifTags.TAGS.get(tag_id, str(tag_id))
                        named.setdefault(tag_name, val)
            except Exception:
                pass

            # Temel kamera ve tarih alanlarını temizleyerek ayıkla
            camera_make = _clean_exif_value(named.get("Make"))
            camera_model = _clean_exif_value(named.get("Model"))
            software = _clean_exif_value(named.get("Software"))
            datetime_original = _clean_exif_value(named.get("DateTimeOriginal"))
            datetime_modified = _clean_exif_value(named.get("DateTime"))
            orientation_raw = named.get("Orientation")
            orientation = int(orientation_raw) if isinstance(orientation_raw, int) else None

            # Yazılım bilgisinde düzenleme aracı izi (Photoshop, GIMP vb.) tara
            editing_detected = False
            editing_note = None
            if software:
                sw_lower = software.lower()
                matched = [kw for kw in EDITING_SOFTWARE_KEYWORDS if kw in sw_lower]
                if matched:
                    editing_detected = True
                    editing_note = (
                        f"EXIF Software alanında düzenleme yazılımı izi tespit edildi: '{software}'."
                    )

            # Büyük ikili alanları atlayarak en fazla 15 okunabilir etiket özeti oluştur
            raw_summary: dict[str, str] = {}
            for key, val in named.items():
                if len(raw_summary) >= 15:
                    break
                if key in ("MakerNote", "UserComment", "XMLPacket", "PrintImageMatching"):
                    continue
                if isinstance(val, (bytes, bytearray)):
                    continue
                cleaned = _clean_exif_value(val)
                if cleaned is not None:
                    raw_summary[str(key)] = cleaned

            result.update(
                {
                    "camera_make": camera_make,
                    "camera_model": camera_model,
                    "software": software,
                    "datetime_original": datetime_original,
                    "datetime_modified": datetime_modified,
                    "orientation": orientation,
                    "editing_software_detected": editing_detected,
                    "editing_software_note": editing_note,
                    "raw_summary": raw_summary,
                }
            )
            return result
    except Exception:
        return result


def decode_image_with_exif_orientation(image_bytes: bytes) -> tuple[np.ndarray, str]:
    """
    Görsel baytlarını EXIF yönlendirmesini (Orientation) düzelterek BGR uint8 numpy dizisine çözer.

    Dönüş:
        (image_bgr, detected_format)
    """
    if not image_bytes:
        raise ValueError("Boş görsel verisi çözülemedi.")

    try:
        # PIL ile EXIF Orientation etiketini uygulayarak görseli doğru yöne çevir ve BGR'ye dönüştür
        with Image.open(io.BytesIO(image_bytes)) as img:
            detected_format = str(img.format or "UNKNOWN").upper()
            transposed = ImageOps.exif_transpose(img)
            rgb_img = transposed.convert("RGB")
            rgb_arr = np.asarray(rgb_img, dtype=np.uint8)
            bgr_arr = cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2BGR)
            return bgr_arr, detected_format
    except Exception:
        # Fallback: OpenCV imdecode
        buf = np.frombuffer(image_bytes, dtype=np.uint8)
        bgr_arr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if bgr_arr is None:
            raise ValueError("Görsel formatı desteklenmiyor veya dosya bozuk.")
        return bgr_arr, "UNKNOWN"
