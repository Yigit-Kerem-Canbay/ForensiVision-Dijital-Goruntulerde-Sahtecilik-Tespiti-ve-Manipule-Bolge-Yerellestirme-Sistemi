"""
ForensiVision V5 — Üretim Çıkarım Motoru ve EXIF Birim/Entegrasyon Testleri.

Bu test paketi; çözünürlük katmanı yönlendirmesini, 8'in katı akıllı letterbox hizalamasını,
EXIF yönelim/yazılım ayrıştırmasını, V5 çıkarım motorunun aşamalı ilerleme ve sıfır yanlış
pozitif kapılama davranışını doğrular.
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from forensivision.fusion import (
    DEFAULT_V5_WEIGHTS,
    TIER_CONFIGS,
    ForensiVisionV5Engine,
    decode_image_with_exif_orientation,
    extract_exif_metadata,
    select_resolution_tier,
    smart_letterbox_to_square,
)
from forensivision.models import ForensiVisionV2Net


def _make_jpeg_with_exif(width: int = 160, height: int = 100) -> bytes:
    """EXIF Software ve Orientation=6 içeren test JPEG baytları üretir."""
    arr = np.full((height, width, 3), 140, dtype=np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    exif = img.getexif()
    exif[0x010F] = "TestCam"               # Make
    exif[0x0110] = "Model-X"               # Model
    exif[0x0131] = "Adobe Photoshop 2025"  # Software
    exif[0x0112] = 6                       # Orientation: Rotate 90 CW
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif.tobytes(), quality=90)
    return buf.getvalue()


def test_resolution_tier_routing_and_thresholds():
    """Görsel boyutlarına göre doğru çözünürlük katmanının seçildiğini ve kalibre edilmiş eşik değerlerinin korunduğunu doğrular."""
    # Katman sınır değerleri için yönlendirme kontrolleri
    assert select_resolution_tier(256, 512) == "small_le_512"
    assert select_resolution_tier(512, 512) == "small_le_512"
    assert select_resolution_tier(513, 400) == "medium_513_1280"
    assert select_resolution_tier(800, 1280) == "medium_513_1280"
    assert select_resolution_tier(1281, 900) == "large_gt_1280"
    assert select_resolution_tier(3060, 4080) == "large_gt_1280"

    # Her katman için balanced ve strict karar eşiklerini doğrula
    assert TIER_CONFIGS["small_le_512"]["balanced"] == pytest.approx(0.2796)
    assert TIER_CONFIGS["small_le_512"]["strict"] == pytest.approx(0.3329)
    assert TIER_CONFIGS["medium_513_1280"]["balanced"] == pytest.approx(0.3035)
    assert TIER_CONFIGS["medium_513_1280"]["strict"] == pytest.approx(0.3510)
    assert TIER_CONFIGS["large_gt_1280"]["balanced"] == pytest.approx(0.4600)
    assert TIER_CONFIGS["large_gt_1280"]["strict"] == pytest.approx(0.5150)


def test_smart_letterbox_alignment():
    """Akıllı letterbox dönüşümünün hedef kare boyuta doldurma yaparken dolgu sınırlarını 8'in katına hizaladığını doğrular."""
    # Dikdörtgen test görüntüsü üzerinde letterbox uygula
    img = np.zeros((300, 480, 3), dtype=np.uint8)
    sq, val, (left, top, nw, nh) = smart_letterbox_to_square(img, target_size=512)
    assert sq.shape == (512, 512, 3)
    assert val.shape == (512, 512)
    assert (nw, nh) == (480, 300)
    assert left % 8 == 0
    assert top % 8 == 0
    assert int(val[top : top + nh, left : left + nw].min()) == 255
    if top > 0:
        assert int(val[0, 0]) == 0


def test_exif_extraction_and_orientation_transpose():
    """EXIF kamera, düzenleme yazılımı ve Orientation=6 bilgisinin doğru okunduğunu ve görselin yönelime göre döndürüldüğünü test eder."""
    # EXIF meta verilerini ayrıştır ve alanları kontrol et
    jpeg_bytes = _make_jpeg_with_exif(width=160, height=100)
    exif = extract_exif_metadata(image_bytes=jpeg_bytes)
    assert exif["has_exif"] is True
    assert exif["camera_make"] == "TestCam"
    assert exif["camera_model"] == "Model-X"
    assert exif["software"] == "Adobe Photoshop 2025"
    assert exif["orientation"] == 6
    assert exif["editing_software_detected"] is True
    assert exif["editing_software_note"] is not None

    bgr, fmt = decode_image_with_exif_orientation(jpeg_bytes)
    assert fmt == "JPEG"
    # Orientation=6 (90° döndürme) sonrası (100, 160) -> (160, 100)
    assert bgr.shape == (160, 100, 3)


def test_exif_graceful_on_corrupt_and_empty_bytes():
    """Boş veya bozuk bayt dizilerinde EXIF okuyucunun çökmeden varsayılan sonuç döndürdüğünü ve çözücünün ValueError fırlattığını doğrular."""
    assert extract_exif_metadata(image_bytes=b"")["has_exif"] is False
    assert extract_exif_metadata(image_bytes=b"not-an-image")["has_exif"] is False
    with pytest.raises(ValueError):
        decode_image_with_exif_orientation(b"")


@pytest.mark.parametrize(
    ("height", "width", "expected_tier", "expected_steps"),
    [
        (300, 480, "small_le_512", 2),
        (520, 800, "medium_513_1280", 6),
        (900, 1400, "large_gt_1280", 6),
    ],
)
def test_v5_engine_modes_shapes_progress_and_zero_fp_gating(
    height: int,
    width: int,
    expected_tier: str,
    expected_steps: int,
):
    """Farklı çözünürlük katmanlarında çıktı şekillerini, ilerleme geri çağrım adımlarını, uyarı üretimini ve sıfır FP kapılamasını doğrular."""
    # CPU üzerinde izole V5 motoru ve sentetik test görüntüsü hazırla
    model = ForensiVisionV2Net(pretrained_backbone=False)
    engine = ForensiVisionV5Engine(model=model, device="cpu", input_size=256, med_long_side=512)

    img = np.random.default_rng(42).integers(20, 230, size=(height, width, 3), dtype=np.uint8)
    events: list[tuple[int, int, str]] = []

    res = engine.predict(
        img,
        sensitivity="balanced",
        exif={"has_exif": True, "editing_software_detected": True, "editing_software_note": "Photoshop izi"},
        progress_callback=lambda step, total, label: events.append((step, total, label)),
    )

    # Çıkarım sonuçlarını, ilerleme adımlarını ve JSON serileştirmesini doğrula
    assert res.resolution_tier == expected_tier
    assert res.binary_mask.shape == (height, width)
    assert res.probability_map.shape == (height, width)
    assert res.confidence_map.shape == (height, width)
    assert 0.0 <= float(res.probability_map.min()) <= float(res.probability_map.max()) <= 1.0
    assert 0.0 <= res.tampered_probability <= 1.0
    assert res.verdict in ("clean", "suspicious", "tampered")
    if not res.is_tampered:
        assert int(np.count_nonzero(res.binary_mask)) == 0
    assert len(events) == expected_steps
    assert [e[0] for e in events] == list(range(1, expected_steps + 1))
    assert all(e[1] == expected_steps for e in events)
    assert any("Photoshop" in w for w in res.warnings)
    if min(height, width) < 320:
        assert any("Düşük çözünürlüklü" in w for w in res.warnings)
    # JSON serileştirilebilirlik
    dumped = json.dumps(res.to_summary_dict(), ensure_ascii=False)
    assert '"verdict"' in dumped


@pytest.mark.skipif(not DEFAULT_V5_WEIGHTS.exists(), reason="V5 checkpoint not present locally")
def test_v5_engine_loads_real_checkpoint_and_predicts_bytes():
    """Yerel V5 ağırlık dosyası mevcut olduğunda kontrol noktasının yüklenip ham JPEG baytları üzerinden tahmin ürettiğini doğrular."""
    engine = ForensiVisionV5Engine.from_checkpoint(DEFAULT_V5_WEIGHTS, device="cpu")
    jpeg_bytes = _make_jpeg_with_exif(width=220, height=180)
    res, bgr = engine.predict_bytes(jpeg_bytes, sensitivity="strict")
    assert bgr.shape == (220, 180, 3)
    assert res.resolution_tier == "small_le_512"
    assert res.decision_threshold == pytest.approx(0.3329)
    assert any("Düşük çözünürlüklü" in w for w in res.warnings)
    assert any("Adobe Photoshop 2025" in w for w in res.warnings)
    summary = res.to_summary_dict()
    json.dumps(summary, ensure_ascii=False)
