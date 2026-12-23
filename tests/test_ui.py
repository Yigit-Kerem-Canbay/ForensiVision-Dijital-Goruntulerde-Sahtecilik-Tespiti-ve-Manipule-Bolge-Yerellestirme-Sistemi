"""
ForensiVision Arayüz Yardımcıları ve Sentetik Demo Modülü Birim Testleri.

Kapsam:
- Görüntü çözümleme ve renk uzayı dönüşümleri (algoritmalar için BGR, arayüz için RGB)
- Bozuk, boş veya geçersiz dosya girdilerinin hata yönetimi
- Gerçek maske (ground truth) yükleme ve sıkı boyut eşleştirme doğrulaması
- Gerçek maske olmadığında dürüst metrik davranışı (None döndürme)
- Copy-Move ve Splicing analiz çalıştırıcıları
- Dışa aktarım JSON yükü oluşturma ve PNG bayt tamponu kodlama
- Sentetik demo örnek üreticileri
"""

from __future__ import annotations

import io
import json

import cv2
import numpy as np
import pytest

from forensivision.ui.helpers import (
    compute_optional_metrics,
    generate_export_payload,
    image_to_png_bytes,
    load_uploaded_image,
    mask_to_png_bytes,
    run_copy_move_analysis,
    run_splicing_analysis,
    validate_and_load_ground_truth,
)
from forensivision.ui.synthetic import (
    generate_synthetic_copy_move_sample,
    generate_synthetic_splicing_sample,
    get_synthetic_demo_sample,
)


@pytest.fixture
def sample_png_bytes() -> bytes:
    """Küçük bir test görüntüsü için ham PNG bayt dizisi üretir."""
    img = np.full((60, 80, 3), 150, dtype=np.uint8)
    img[15:35, 20:40] = [200, 50, 50]
    success, buffer = cv2.imencode(".png", img)
    assert success
    return buffer.tobytes()


@pytest.fixture
def sample_mask_bytes() -> bytes:
    """Küçük bir test maskesi için ham PNG bayt dizisi üretir."""
    mask = np.zeros((60, 80), dtype=np.uint8)
    mask[15:35, 20:40] = 255
    success, buffer = cv2.imencode(".png", mask)
    assert success
    return buffer.tobytes()


# =========================================================================
# Görüntü Yükleme ve Doğrulama Testleri
# =========================================================================


def test_load_uploaded_image_valid(sample_png_bytes: bytes):
    """Geçerli görüntü baytlarının doğru BGR, RGB dizileri ve format bilgisi ürettiğini doğrular."""
    img_bgr, img_rgb, fmt = load_uploaded_image(sample_png_bytes, filename="test.png")

    assert img_bgr.shape == (60, 80, 3)
    assert img_rgb.shape == (60, 80, 3)
    assert fmt == "PNG"
    assert img_bgr.dtype == np.uint8
    assert img_rgb.dtype == np.uint8

    # BGR ve RGB kanal sıralamasını doğrula ([15, 20] pikseli BGR [200, 50, 50] olarak ayarlandı)
    assert np.array_equal(img_bgr[15, 20], [200, 50, 50])
    assert np.array_equal(img_rgb[15, 20], [50, 50, 200])


def test_load_uploaded_image_from_bytesio(sample_png_bytes: bytes):
    """BytesIO bellek tamponlarının sorunsuz desteklendiğini doğrular."""
    bio = io.BytesIO(sample_png_bytes)
    img_bgr, img_rgb, fmt = load_uploaded_image(bio)
    assert img_bgr.shape == (60, 80, 3)
    assert fmt == "PNG"


def test_load_uploaded_image_invalid_and_empty():
    """Geçersiz veya boş girdilerde açıklayıcı ValueError istisnalarının fırlatıldığını doğrular."""
    with pytest.raises(ValueError, match="boş veya None"):
        load_uploaded_image(None)

    with pytest.raises(ValueError, match="0 bayt"):
        load_uploaded_image(b"")

    with pytest.raises(ValueError, match="çözümlenemedi"):
        load_uploaded_image(b"corrupted non image bytes header")


# =========================================================================
# Gerçek Maske (Ground Truth) Yükleme ve Boyut Doğrulama Testleri
# =========================================================================


def test_validate_and_load_ground_truth_valid(sample_mask_bytes: bytes):
    """Beklenen boyutla eşleşen maskenin [0, 255] ikili uint8 maske olarak döndürüldüğünü doğrular."""
    mask = validate_and_load_ground_truth(sample_mask_bytes, expected_shape=(60, 80))
    assert mask is not None
    assert mask.shape == (60, 80)
    assert mask.dtype == np.uint8
    assert np.all(np.isin(mask, [0, 255]))
    assert np.sum(mask == 255) == (20 * 20)


def test_validate_and_load_ground_truth_none():
    """None veya boş bayt dizisi verildiğinde hata vermeden None döndürüldüğünü doğrular."""
    assert validate_and_load_ground_truth(None, expected_shape=(60, 80)) is None
    assert validate_and_load_ground_truth(b"", expected_shape=(60, 80)) is None


def test_validate_and_load_ground_truth_dimension_mismatch(sample_mask_bytes: bytes):
    """Boyut uyuşmazlığında sessiz yeniden boyutlandırmayı önlemek için ValueError fırlatıldığını doğrular."""
    with pytest.raises(ValueError, match="uyuşmuyor"):
        validate_and_load_ground_truth(sample_mask_bytes, expected_shape=(100, 100))


# =========================================================================
# Dürüst Metrik Hesaplama Testleri
# =========================================================================


def test_compute_optional_metrics_absent_ground_truth():
    """Dürüst Metrik Kuralı: Gerçek maske yüklenmediğinde None döndürüldüğünü doğrular."""
    pred_mask = np.zeros((50, 50), dtype=np.uint8)
    res = compute_optional_metrics(pred_mask, gt_mask=None)
    assert res is None


def test_compute_optional_metrics_present_ground_truth():
    """Gerçek maske sağlandığında doğruluk metriklerinin eksiksiz hesaplandığını doğrular."""
    gt = np.zeros((50, 50), dtype=np.uint8)
    gt[10:30, 10:30] = 255

    pred = np.zeros((50, 50), dtype=np.uint8)
    pred[10:30, 10:30] = 255

    res = compute_optional_metrics(pred, gt_mask=gt)
    assert res is not None
    assert res["ground_truth_provided"] is True
    assert res["precision"] == 1.0
    assert res["recall"] == 1.0
    assert res["f1_score"] == 1.0
    assert res["iou"] == 1.0


# =========================================================================
# Analiz Çalıştırıcıları ve Dışa Aktarım Testleri
# =========================================================================


def test_run_copy_move_analysis_execution():
    """Arayüz yardımcısı üzerinden Copy-Move tespit hattının çalıştığını doğrular."""
    img, _, _, _ = generate_synthetic_copy_move_sample()
    result, elapsed = run_copy_move_analysis(img)

    assert elapsed > 0.0
    assert result.mask.shape == img.shape[:2]
    assert result.is_tampered is True
    assert result.num_inliers >= 4


def test_run_splicing_analysis_execution():
    """Arayüz yardımcısı üzerinden Splicing tespit hattının çalıştığını doğrular."""
    img, _, _, _ = generate_synthetic_splicing_sample()
    result, elapsed = run_splicing_analysis(img)

    assert elapsed > 0.0
    assert result.mask.shape == img.shape[:2]
    assert result.noise_result is not None


def test_generate_export_payload_json():
    """Dışa aktarım JSON yükünün yapısını ve serileştirilebilirliğini doğrular."""
    img, _, gt, _ = generate_synthetic_copy_move_sample()
    cm_res, cm_time = run_copy_move_analysis(img)
    cm_metrics = compute_optional_metrics(cm_res.mask, gt)

    payload_str = generate_export_payload(
        analysis_type="copy_move",
        image_shape=img.shape,
        detected_format="PNG",
        copy_move_result=cm_res,
        copy_move_time=cm_time,
        copy_move_metrics=cm_metrics,
        has_ground_truth=True,
    )

    data = json.loads(payload_str)
    assert data["system"] == "ForensiVision"
    assert data["analysis_type"] == "copy_move"
    assert data["input_metadata"]["has_ground_truth_mask"] is True
    assert "copy_move_analysis" in data
    assert data["copy_move_analysis"]["is_tampered"] is True
    assert "metrics" in data["copy_move_analysis"]


def test_buffer_encoding_helpers():
    """Maske ve görüntü dizilerinin PNG bayt tamponlarına kodlandığını doğrular."""
    mask = np.full((40, 40), 255, dtype=np.uint8)
    mask_bytes = mask_to_png_bytes(mask)
    assert isinstance(mask_bytes, bytes)
    assert len(mask_bytes) > 0

    img = np.full((40, 40, 3), 120, dtype=np.uint8)
    img_bytes = image_to_png_bytes(img, is_rgb=False)
    assert isinstance(img_bytes, bytes)
    assert len(img_bytes) > 0


# =========================================================================
# Sentetik Demo Üretici Testleri
# =========================================================================


def test_synthetic_demo_generators():
    """Hem Copy-Move hem de Splicing sentetik demo üreticilerinin beklenen boyutlarda çıktı verdiğini doğrular."""
    cm_bgr, cm_rgb, cm_gt, cm_desc = get_synthetic_demo_sample("copy_move")
    assert cm_bgr.shape == (400, 400, 3)
    assert cm_rgb.shape == (400, 400, 3)
    assert cm_gt.shape == (400, 400)
    assert "Copy-Move" in cm_desc
    assert np.count_nonzero(cm_gt) > 0

    sp_bgr, sp_rgb, sp_gt, sp_desc = get_synthetic_demo_sample("splicing")
    assert sp_bgr.shape == (400, 400, 3)
    assert sp_rgb.shape == (400, 400, 3)
    assert sp_gt.shape == (400, 400)
    assert "Splicing" in sp_desc
    assert np.count_nonzero(sp_gt) > 0
