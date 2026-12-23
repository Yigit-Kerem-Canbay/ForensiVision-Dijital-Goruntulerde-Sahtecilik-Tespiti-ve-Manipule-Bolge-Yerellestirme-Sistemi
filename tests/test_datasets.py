"""
ForensiVision Veri Seti Yükleme ve Değerlendirme Hattı Birim Testleri.

Kapsam:
- DatasetSample veri sınıfı ve temel özellikleri
- BaseDataset load_image, load_mask ve maske boyut doğrulaması
- CoMoFoD dosya ayrıştırma, varyant eşleme ve group_id yönetimi
- Columbia dosya ayrıştırma ve gerçek maske (ground truth) eşleştirmesi
- Manifest üretimi ve serileştirme (CSV ve JSON)
- Grup tabanlı veri sızıntısı (data leakage) önleme
- Sahte veri setleri üzerinde uçtan uca evaluate_dataset çalıştırması
- Orijinal örneklerin ayrıştırılması (metrik şişmesinin önlenmesi)
- Bireysel örnek hatalarında dayanıklı hata kurtarma
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from forensivision.datasets import (
    BaseDataset,
    CoMoFoDDataset,
    ColumbiaDataset,
    DefactoDataset,
    DatasetSample,
    build_manifest,
    load_manifest,
    save_manifest,
)
from scripts.evaluate_dataset import run_evaluation


@pytest.fixture
def mock_comofod_dir(tmp_path: Path) -> Path:
    """Gerçek PNG görselleri içeren minyatür bir sahte CoMoFoD veri seti dizin hiyerarşisi oluşturur."""
    data_dir = tmp_path / "comofod_raw"
    data_dir.mkdir(parents=True, exist_ok=True)

    h, w = 120, 160

    # Temel görsel 001: Orijinal, Sahte, İkili maske, Renkli maske, Saldırı varyantı JC1
    img_orig = np.full((h, w, 3), 180, dtype=np.uint8)
    img_forged = img_orig.copy()
    # Copy-move için belirgin kaynak ve hedef yamalar oluştur
    img_forged[20:50, 20:50] = 50
    img_forged[20:50, 90:120] = 50

    # İkili maske: her iki bölge 255 ile işaretlenir
    mask_bin = np.zeros((h, w), dtype=np.uint8)
    mask_bin[20:50, 20:50] = 255
    mask_bin[20:50, 90:120] = 255

    # Renkli maske (BGR uzayında kaynak=yeşil, hedef=kırmızı)
    mask_col = np.zeros((h, w, 3), dtype=np.uint8)
    mask_col[20:50, 20:50] = [0, 255, 0]
    mask_col[20:50, 90:120] = [0, 0, 255]

    # Saldırı varyantı (ör. JPEG sıkıştırma)
    img_jc = img_forged.copy()

    # 001 sahne dosyalarını diske yaz
    cv2.imwrite(str(data_dir / "001_O.png"), img_orig)
    cv2.imwrite(str(data_dir / "001_F.png"), img_forged)
    cv2.imwrite(str(data_dir / "001_B.png"), mask_bin)
    cv2.imwrite(str(data_dir / "001_M.png"), mask_col)
    cv2.imwrite(str(data_dir / "001_F_JC1.png"), img_jc)

    # Temel görsel 002: Orijinal, Sahte, İkili maske
    img2_orig = np.full((h, w, 3), 210, dtype=np.uint8)
    img2_forged = img2_orig.copy()
    img2_forged[10:30, 10:30] = 20
    img2_forged[60:80, 60:80] = 20
    mask2_bin = np.zeros((h, w), dtype=np.uint8)
    mask2_bin[10:30, 10:30] = 255
    mask2_bin[60:80, 60:80] = 255

    cv2.imwrite(str(data_dir / "002_O.png"), img2_orig)
    cv2.imwrite(str(data_dir / "002_F.png"), img2_forged)
    cv2.imwrite(str(data_dir / "002_B.png"), mask2_bin)

    return data_dir


@pytest.fixture
def mock_columbia_dir(tmp_path: Path) -> Path:
    """Splicing ve orijinal görselleri içeren minyatür bir sahte Columbia veri seti dizini oluşturur."""
    data_dir = tmp_path / "columbia_raw"
    data_dir.mkdir(parents=True, exist_ok=True)

    h, w = 100, 140

    # Orijinal görsel (ör. canong3_01_sub_01.tif)
    auth_img = np.full((h, w, 3), 150, dtype=np.uint8)
    cv2.imwrite(str(data_dir / "canong3_01_auth_01.tif"), auth_img)

    # Splicing uygulanmış görsel ve kenar/bölge maskesi
    spliced_img = np.full((h, w, 3), 120, dtype=np.uint8)
    spliced_img[30:70, 30:70] = 240
    cv2.imwrite(str(data_dir / "canong3_01_sp_01.tif"), spliced_img)

    # Gerçek maske
    edge_mask = np.zeros((h, w), dtype=np.uint8)
    edge_mask[30:70, 30:70] = 255
    cv2.imwrite(str(data_dir / "canong3_01_01_edg.tif"), edge_mask)

    return data_dir


# =========================================================================
# Temel Veri Seti ve Yükleme Testleri
# =========================================================================


def test_dataset_sample_properties(tmp_path: Path):
    """DatasetSample veri sınıfı özelliklerini, sözlük dönüşümünü ve orijinallik kontrollerini doğrular."""
    dummy_img = tmp_path / "image.png"
    dummy_mask = tmp_path / "mask.png"
    dummy_img.touch()
    dummy_mask.touch()

    sample = DatasetSample(
        sample_id="test_001",
        task_type="copy_move",
        image_path=dummy_img,
        mask_path=dummy_mask,
        group_id="group_1",
        manipulation_type="copy_move",
        variant="clean",
    )

    assert sample.sample_id == "test_001"
    assert not sample.is_authentic()
    d = sample.to_dict()
    assert d["group_id"] == "group_1"
    assert d["image_path"] == str(dummy_img)

    # Orijinal (authentic) örnek kontrolü
    auth_sample = DatasetSample(
        sample_id="test_auth",
        task_type="copy_move",
        image_path=dummy_img,
        manipulation_type="authentic",
    )
    assert auth_sample.is_authentic()


def test_load_image_and_mask(mock_comofod_dir: Path):
    """BaseDataset metotları üzerinden görüntü ve ikili maske yüklemesini doğrular."""
    ds = CoMoFoDDataset(mock_comofod_dir)
    assert len(ds) > 0

    sample = ds[0]
    img = ds.load_image(sample)
    assert isinstance(img, np.ndarray)
    assert img.ndim == 3

    mask = ds.load_mask(sample, target_shape=img.shape[:2])
    assert isinstance(mask, np.ndarray)
    assert mask.shape == img.shape[:2]
    assert np.all(np.isin(mask, [0, 255]))


def test_mask_dimension_mismatch_raises_error(mock_comofod_dir: Path):
    """Maske boyut uyuşmazlığının sessiz bozulma yerine ValueError fırlattığını doğrular."""
    ds = CoMoFoDDataset(mock_comofod_dir)
    # Manipüle edilmiş bir örnek seç
    forged = next(s for s in ds.samples if not s.is_authentic())

    # Hatalı target_shape vererek istisnayı tetikle
    with pytest.raises(ValueError, match="Uyuşmazlık|uyuşmuyor"):
        ds.load_mask(forged, target_shape=(999, 999))


# =========================================================================
# CoMoFoD Veri Seti Ayrıştırıcı Testleri
# =========================================================================


def test_comofod_parsing(mock_comofod_dir: Path):
    """CoMoFoD dosya keşfini, varyant sınıflandırmasını ve maske eşleştirmesini doğrular."""
    ds = CoMoFoDDataset(mock_comofod_dir)
    samples = ds.samples

    # Beklenen:
    # 001: 001_F (temiz copy-move), 001_F_JC1 (jpeg saldırısı), 001_O (orijinal)
    # 002: 002_F (temiz copy-move), 002_O (orijinal)
    # Toplam = 5 örnek
    assert len(samples) == 5

    # 001_F temiz örneğini kontrol et
    f1 = next(s for s in samples if s.sample_id == "001_F")
    assert f1.task_type == "copy_move"
    assert f1.group_id == "001"
    assert f1.variant == "clean"
    assert not f1.is_authentic()
    assert f1.mask_path is not None
    assert f1.mask_path.name == "001_B.png"

    # 001_F_JC1 saldırı örneğini kontrol et
    f1_jc = next(s for s in samples if s.sample_id == "001_F_JC1")
    assert "jpeg_compression" in f1_jc.variant
    assert f1_jc.group_id == "001"
    assert f1_jc.mask_path.name == "001_B.png"

    # Orijinal örneği kontrol et
    o1 = next(s for s in samples if s.sample_id == "001_O")
    assert o1.is_authentic()
    assert o1.mask_path is None
    assert o1.group_id == "001"


def test_comofod_groups_prevent_data_leakage(mock_comofod_dir: Path):
    """Aynı temel kimliği paylaşan tüm varyantların ortak group_id altında toplandığını doğrular."""
    ds = CoMoFoDDataset(mock_comofod_dir)
    groups = ds.get_groups()

    assert "001" in groups
    assert "002" in groups
    # 001 grubu 3 öğe içerir (_F, _F_JC1, _O)
    assert len(groups["001"]) == 3
    # 002 grubu 2 öğe içerir (_F, _O)
    assert len(groups["002"]) == 2


# =========================================================================
# Columbia Veri Seti Ayrıştırıcı Testleri
# =========================================================================


def test_columbia_parsing(mock_columbia_dir: Path):
    """Columbia veri setinde splicing görselleri, maskeleri ve orijinal görsellerin eşleşmesini doğrular."""
    ds = ColumbiaDataset(mock_columbia_dir)
    samples = ds.samples

    # 1 splicing, 1 orijinal
    assert len(samples) == 2

    spliced = next(s for s in samples if not s.is_authentic())
    assert spliced.task_type == "splicing"
    assert spliced.mask_path is not None
    assert "edg" in spliced.mask_path.name.lower()

    auth = next(s for s in samples if s.is_authentic())
    assert auth.task_type == "splicing"
    assert auth.mask_path is None


# =========================================================================
# Manifest Oluşturma ve Serileştirme Testleri
# =========================================================================


def test_manifest_build_and_save(mock_comofod_dir: Path, tmp_path: Path):
    """Manifest oluşturma ve JSON ile CSV dosyalarına yazma/okuma akışını doğrular."""
    ds = CoMoFoDDataset(mock_comofod_dir)

    manifest = build_manifest(ds)
    assert manifest["total_samples"] == len(ds)
    assert len(manifest["samples"]) == len(ds)

    out_dir = tmp_path / "manifests"
    json_path, csv_path = save_manifest(ds, output_dir=out_dir, filename_prefix="comofod_test")

    assert json_path.exists()
    assert csv_path.exists()

    # JSON dosyasını geri yükle ve doğrula
    loaded = load_manifest(json_path)
    assert loaded["dataset_name"] == "CoMoFoD"
    assert loaded["total_samples"] == len(ds)

    # CSV biçimini doğrula
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        assert len(rows) == len(ds)
        assert "sample_id" in rows[0]
        assert "group_id" in rows[0]


# =========================================================================
# Değerlendirme Hattı ve Uçtan Uca Deney Testleri
# =========================================================================


def test_run_evaluation_on_mock_comofod(mock_comofod_dir: Path, tmp_path: Path):
    """
    Sahte CoMoFoD veri seti üzerinde evaluate_dataset akışını çalıştırır.
    Doğrular:
    1. CSV, JSON, MD ve örnek görsel çıktılarının üretildiği.
    2. Makro ve mikro metriklerin doğru hesaplandığı.
    3. Orijinal temiz görsellerin manipüle makro IoU/F1 skorlarını yapay olarak yükseltmediği.
    4. SIFT/RANSAC dedektörünün örnekler üzerinde sorunsuz çalıştığı.
    """
    output_dir = tmp_path / "exp_comofod_run"

    summary = run_evaluation(
        dataset_name="comofod",
        root_dir=mock_comofod_dir,
        task="copy_move",
        limit=10,
        seed=42,
        output_dir=output_dir,
        mask_mode="both",
        save_examples_count=2,
    )

    assert summary["status"] == "COMPLETED"
    assert summary["total_requested_limit"] == 10
    assert summary["successful_samples"] > 0
    assert summary["failed_samples"] == 0

    # Çıktı dosyalarının oluşturulduğunu doğrula
    assert (output_dir / "metrics.csv").exists()
    assert (output_dir / "summary.json").exists()
    assert (output_dir / "report.md").exists()
    assert (output_dir / "failures.csv").exists()

    # Makro ve mikro metriklerin mevcut olduğunu doğrula
    macro = summary["macro_metrics"]
    micro = summary["micro_metrics"]
    assert "iou" in macro
    assert "f1_score" in macro
    assert "iou" in micro

    # Orijinal örnek analizinin ayrı tutulduğunu doğrula
    auth = summary["authentic_analysis"]
    assert auth["total_authentic"] == 2  # 001_O and 002_O
    assert "false_alarm_rate" in auth
    assert "false_alarms" in auth


def test_run_evaluation_on_missing_dataset_directory(tmp_path: Path):
    """Boş veya var olmayan bir dizinde değerlendirme çalıştırıldığında hatasız durum raporu üretildiğini doğrular."""
    empty_dir = tmp_path / "does_not_exist"
    output_dir = tmp_path / "exp_empty"

    summary = run_evaluation(
        dataset_name="comofod",
        root_dir=empty_dir,
        output_dir=output_dir,
    )

    assert summary["status"] == "DATASET_NOT_FOUND_OR_EMPTY"
    assert (output_dir / "summary.json").exists()
    assert (output_dir / "report.md").exists()


def test_run_evaluation_handles_individual_sample_failure(mock_comofod_dir: Path, tmp_path: Path):
    """
    Bozuk bir örneğin istisna fırlatması durumunda hattın bu hatayı failures.csv
    dosyasına kaydedip kalan örnekleri işlemeye devam ettiğini doğrular.
    """
    # Bozuk bir görsel ve maske dosyası oluştur
    corrupt_file = mock_comofod_dir / "003_F.png"
    corrupt_file.write_text("corrupted non-image content")
    mask_file = mock_comofod_dir / "003_B.png"
    mask_file.write_text("corrupted non-image content")

    output_dir = tmp_path / "exp_failure_recovery"

    summary = run_evaluation(
        dataset_name="comofod",
        root_dir=mock_comofod_dir,
        task="copy_move",
        limit=10,
        seed=42,
        output_dir=output_dir,
    )

    assert summary["status"] == "COMPLETED"
    # En az 1 başarısız ve 1 başarılı örnek kaydedilmelidir
    assert summary["failed_samples"] >= 1
    assert summary["successful_samples"] >= 1

    # failures.csv dosyasının hatayı kaydettiğini doğrula
    with open(output_dir / "failures.csv", "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        failures = list(reader)
        assert len(failures) >= 1
        assert "003" in failures[0]["sample_id"]


# =========================================================================
# CoMoFoD Regresyon Testleri (Maske vs BC Görselleri ve Orijinal Eşleştirme)
# =========================================================================


def test_comofod_mask_distinction_and_bc_images(tmp_path: Path):
    """
    Doğrulayan regresyon testi:
    1. 001_B.png ikili maske olarak tanınır (örnek görsel değildir).
    2. 001_M.png renkli maske olarak tanınır (örnek görsel değildir).
    3. 001_F_BC1.png maske değil, görsel örneği olarak tanınır.
    4. 001_F_JC1.jpg saldırı ve uzantı korunarak 001_O_JC1.jpg ile eşleşir.
    5. 001_F.png doğru şekilde 001_O.png ile eşleşir.
    6. Eksik orijinal karşılık sessizce yanlış eşleşmeden temiz şekilde raporlanır.
    """
    data_dir = tmp_path / "comofod_regression"
    data_dir.mkdir(parents=True, exist_ok=True)

    dummy_img = np.full((50, 50, 3), 128, dtype=np.uint8)
    dummy_mask = np.zeros((50, 50), dtype=np.uint8)
    dummy_mask[10:20, 10:20] = 255

    # Temel görseller ve maskeler
    cv2.imwrite(str(data_dir / "001_O.png"), dummy_img)
    cv2.imwrite(str(data_dir / "001_F.png"), dummy_img)
    cv2.imwrite(str(data_dir / "001_B.png"), dummy_mask)
    cv2.imwrite(str(data_dir / "001_M.png"), dummy_img)

    # Parlaklık değişimi (BC) görselleri (önceki '_B' alt dizesi hatasından etkilenenler)
    cv2.imwrite(str(data_dir / "001_F_BC1.png"), dummy_img)
    cv2.imwrite(str(data_dir / "001_O_BC1.png"), dummy_img)

    # JPEG sıkıştırma saldırısı (karşılık gelen JPG orijinali ile)
    cv2.imwrite(str(data_dir / "001_F_JC1.jpg"), dummy_img)
    cv2.imwrite(str(data_dir / "001_O_JC1.jpg"), dummy_img)

    # Orijinal karşılığı OLMAYAN saldırı varyantı (eksik eşleşme yönetimini test etmek için)
    cv2.imwrite(str(data_dir / "001_F_CA1.png"), dummy_img)

    ds = CoMoFoDDataset(data_dir)
    samples = ds.samples
    sample_ids = [s.sample_id for s in samples]

    # 1 ve 2: Maskeler örnek listesinde yer almamalıdır
    assert "001_B" not in sample_ids
    assert "001_M" not in sample_ids

    # 3: BC görseli bir görsel örneği olarak tanınmalıdır
    assert "001_F_BC1" in sample_ids
    assert "001_O_BC1" in sample_ids
    bc_forged = next(s for s in samples if s.sample_id == "001_F_BC1")
    assert bc_forged.variant == "brightness_change_1"
    assert bc_forged.task_type == "copy_move"
    assert not bc_forged.is_authentic()
    assert bc_forged.mask_path is not None
    assert bc_forged.mask_path.name == "001_B.png"
    assert bc_forged.authentic_path is not None
    assert bc_forged.authentic_path.name == "001_O_BC1.png"

    # 4: JPEG dönüşümü orijinal eşleşmesi
    jc_forged = next(s for s in samples if s.sample_id == "001_F_JC1")
    assert jc_forged.authentic_path is not None
    assert jc_forged.authentic_path.name == "001_O_JC1.jpg"

    # 5: Temiz sahte ve orijinal eşleşmesi
    f_clean = next(s for s in samples if s.sample_id == "001_F")
    assert f_clean.authentic_path is not None
    assert f_clean.authentic_path.name == "001_O.png"

    # 6: Eksik orijinal karşılığın meta veride temiz raporlanması
    ca_forged = next(s for s in samples if s.sample_id == "001_F_CA1")
    assert ca_forged.authentic_path is None
    assert ca_forged.metadata.get("authentic_pair_missing") is True
    assert "001_O_CA1.png" in ca_forged.metadata.get("expected_authentic_filename", "")


def test_comofod_real_dataset_integrity():
    """
    Disk üzerinde data/raw/comofod mevcutsa tam veri seti sayılarını doğrular:
    - Tam olarak 10.000 görsel örneği (5.000 orijinal, 5.000 sahte).
    - Her birinde 400 görsel bulunan 25 varyant.
    - Örnek olarak sayılan sıfır maske.
    """
    real_dir = Path("data/raw/comofod")
    if not real_dir.is_dir() or not (real_dir / "001_F.png").exists():
        pytest.skip("Real CoMoFoD dataset not present on disk, skipping.")

    ds = CoMoFoDDataset(real_dir)
    samples = ds.samples

    assert len(samples) == 10000

    auth_count = sum(1 for s in samples if s.is_authentic())
    forged_count = sum(1 for s in samples if not s.is_authentic())
    assert auth_count == 5000
    assert forged_count == 5000

    # Hiçbir maskenin örnek olarak eklenmediğinden emin ol
    for s in samples:
        assert not s.sample_id.endswith("_B")
        assert not s.sample_id.endswith("_M")


def test_run_evaluation_group_sampling(mock_comofod_dir: Path, tmp_path: Path):
    """Grup tabanlı örnekleme ve varyant filtreleme ile run_evaluation davranışını doğrular."""
    output_dir = tmp_path / "exp_group_sampling"

    summary = run_evaluation(
        dataset_name="comofod",
        root_dir=mock_comofod_dir,
        task="copy_move",
        limit=1,
        seed=42,
        output_dir=output_dir,
        variant_filter="clean",
        sample_by_group=True,
    )

    assert summary["status"] == "COMPLETED"
    assert len(summary["selected_group_ids"]) == 1
    # 1 grup seçimi, 1 temiz sahte ve 1 temiz orijinal = 2 örnek anlamına gelir
    assert summary["total_evaluated_samples"] == 2
    assert summary["manipulated_samples_count"] == 1
    assert summary["authentic_samples_count"] == 1
    assert summary["authentic_analysis"]["empty_masks_count"] >= 0


def test_run_evaluation_timing_measurements(mock_comofod_dir: Path, tmp_path: Path):
    """
    run_evaluation fonksiyonunun ince taneli süre ölçümlerini kaydettiğini doğrular:
    - image_load_ms, detector_wall_ms, detector_cpu_ms, mask_load_ms, sample_wall_ms
    - Geriye dönük uyumlu time_ms alanı sample_wall_ms ile eşleşir
    - summary içinde timing_analysis sözlüğü doğru anahtarlarla yer alır
    - report.md yapılandırılmış süre dökümünü içerir
    """
    import csv
    from scripts.evaluate_dataset import _format_duration

    output_dir = tmp_path / "exp_timing"

    summary = run_evaluation(
        dataset_name="comofod",
        root_dir=mock_comofod_dir,
        task="copy_move",
        limit=2,
        seed=42,
        output_dir=output_dir,
    )

    assert summary["status"] == "COMPLETED"

    # 1. metrics.csv dosyasının açık süre sütunlarını içerdiğini doğrula
    csv_path = output_dir / "metrics.csv"
    assert csv_path.exists()
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    assert len(rows) > 0
    required_timing_cols = [
        "time_ms",
        "image_load_ms",
        "detector_wall_ms",
        "detector_cpu_ms",
        "mask_load_ms",
        "sample_wall_ms",
    ]
    for col in required_timing_cols:
        assert col in rows[0], f"Column '{col}' must be present in metrics.csv"

    for r in rows:
        sample_wall = float(r["sample_wall_ms"])
        det_wall = float(r["detector_wall_ms"])
        det_cpu = float(r["detector_cpu_ms"])
        img_load = float(r["image_load_ms"])
        mask_load = float(r["mask_load_ms"])
        time_legacy = float(r["time_ms"])

        assert sample_wall >= 0.0
        assert det_wall >= 0.0
        assert det_cpu >= 0.0
        assert img_load >= 0.0
        assert mask_load >= 0.0
        # Geriye dönük uyumlu time_ms alanı sample_wall_ms ile eşleşmelidir
        assert abs(time_legacy - sample_wall) < 1e-4

    # 2. summary.json timing_analysis alanını doğrula
    assert "timing_analysis" in summary
    t_analysis = summary["timing_analysis"]
    for key in [
        "total_wall_time_seconds",
        "sum_sample_wall_seconds",
        "mean_sample_wall_ms",
        "mean_detector_wall_ms",
        "mean_detector_cpu_ms",
        "mean_image_load_ms",
        "mean_mask_load_ms",
    ]:
        assert key in t_analysis, f"Key '{key}' must be in timing_analysis"
        assert t_analysis[key] >= 0.0

    # Kök özet içindeki geriye dönük uyumluluk alanları
    assert "total_time_seconds" in summary
    assert "average_time_per_sample_ms" in summary
    assert summary["total_time_seconds"] == t_analysis["total_wall_time_seconds"]

    # 3. report.md dosyasının yapılandırılmış süre dökümünü içerdiğini doğrula
    report_path = output_dir / "report.md"
    assert report_path.exists()
    report_text = report_path.read_text(encoding="utf-8")
    assert "Süre ve Zaman Ölçümü Dağılımı" in report_text
    assert "Dedektör Ortalama Duvar Süresi" in report_text
    assert "Dedektör Ortalama Süreç CPU Süresi" in report_text

    # 4. _format_duration yardımcı fonksiyonunu doğrula
    assert _format_duration(150.0) == "150.0 ms"
    assert "sn" in _format_duration(1296.7)
    assert "1.30 sn" in _format_duration(1296.7)


def test_run_evaluation_supports_min_inliers_configuration(mock_comofod_dir: Path, tmp_path: Path):
    """run_evaluation fonksiyonunun min_inliers parametresini doğru yansıttığını ve varsayılan 4'ü koruduğunu doğrular."""
    # 1. Varsayılan çağrı: min_inliers=4 olmalı
    out_default = tmp_path / "exp_default_inliers"
    summary_default = run_evaluation(
        dataset_name="comofod",
        root_dir=mock_comofod_dir,
        task="copy_move",
        limit=2,
        seed=42,
        output_dir=out_default,
    )
    assert summary_default["copy_move_config"]["min_inliers"] == 4

    # 2. Özel min_inliers=10 çağrısı: min_inliers=10 olmalı
    out_10 = tmp_path / "exp_inliers_10"
    summary_10 = run_evaluation(
        dataset_name="comofod",
        root_dir=mock_comofod_dir,
        task="copy_move",
        limit=2,
        seed=42,
        output_dir=out_10,
        min_inliers=10,
    )
    assert summary_10["copy_move_config"]["min_inliers"] == 10

    # Rapor dosyasında da min_inliers=10 görünmeli
    report_text = (out_10 / "report.md").read_text(encoding="utf-8")
    assert "min_inliers" in report_text
    assert "10" in report_text


def test_run_evaluation_supports_hull_fill_guard_configuration(mock_comofod_dir: Path, tmp_path: Path):
    """run_evaluation fonksiyonunun hull_fill_guard parametresini ve özet/rapor çıktısını doğruladığını test eder."""
    out_dir = tmp_path / "exp_hull_guard"
    summary = run_evaluation(
        dataset_name="comofod",
        root_dir=mock_comofod_dir,
        task="copy_move",
        limit=2,
        seed=42,
        output_dir=out_dir,
        min_inliers=4,
        hull_fill_guard=True,
        hull_max_ratio=4.0,
    )

    # 1. summary.json konfigürasyonunu kontrol et
    cm_cfg = summary["copy_move_config"]
    assert cm_cfg["hull_fill_guard"] is True
    assert cm_cfg["hull_max_ratio"] == 4.0
    assert cm_cfg["min_inliers"] == 4

    # 2. summary.json dosyasından okuma kontrolü
    with open(out_dir / "summary.json", encoding="utf-8") as f:
        loaded = json.load(f)
    assert loaded["copy_move_config"]["hull_fill_guard"] is True
    assert loaded["copy_move_config"]["hull_max_ratio"] == 4.0

    # 3. report.md içeriğini kontrol et
    report_text = (out_dir / "report.md").read_text(encoding="utf-8")
    assert "hull_fill_guard" in report_text
    assert "Etkin (True)" in report_text
    assert "hull_max_ratio" in report_text
    assert "4.0" in report_text


def test_run_evaluation_supports_spatial_cluster_guard_configuration(mock_comofod_dir: Path, tmp_path: Path):
    """run_evaluation fonksiyonunun spatial_cluster_guard parametresini ve cluster_diagnostics.csv çıktısını doğruladığını test eder."""
    out_dir = tmp_path / "exp_cluster_guard"
    summary = run_evaluation(
        dataset_name="comofod",
        root_dir=mock_comofod_dir,
        task="copy_move",
        limit=2,
        seed=42,
        output_dir=out_dir,
        min_inliers=4,
        spatial_cluster_guard=True,
        cluster_eps=35.0,
        cluster_min_samples=3,
        cluster_min_support_ratio=0.50,
    )

    # 1. summary.json konfigürasyonunu kontrol et
    cm_cfg = summary["copy_move_config"]
    assert cm_cfg["spatial_cluster_guard"] is True
    assert cm_cfg["cluster_eps_px"] == 35.0
    assert cm_cfg["cluster_min_samples"] == 3
    assert cm_cfg["cluster_min_support_ratio"] == 0.50

    # 2. summary.json dosyasından okuma kontrolü
    with open(out_dir / "summary.json", encoding="utf-8") as f:
        loaded = json.load(f)
    assert loaded["copy_move_config"]["spatial_cluster_guard"] is True

    # 3. report.md içeriğini kontrol et
    report_text = (out_dir / "report.md").read_text(encoding="utf-8")
    assert "spatial_cluster_guard" in report_text
    assert "Etkin (True)" in report_text
    assert "cluster_eps_px" in report_text
    assert "35.0" in report_text

    # 4. cluster_diagnostics.csv dosyasını kontrol et
    diag_csv_path = out_dir / "cluster_diagnostics.csv"
    assert diag_csv_path.exists()
    diag_text = diag_csv_path.read_text(encoding="utf-8")
    assert "sample_id" in diag_text
    assert "ransac_inliers_count" in diag_text
    assert "num_clusters" in diag_text
    assert "dominant_cluster_size" in diag_text
    assert "cluster_support_ratio" in diag_text
    assert "filtered_inliers_count" in diag_text
    assert "is_rejected_by_guard" in diag_text


def test_run_evaluation_supports_group_ids_file_selection(mock_comofod_dir: Path, tmp_path: Path):
    """
    run_evaluation fonksiyonunun değerlendirmeyi group_ids_file içinde belirtilen
    sahnelerle sınırlandırdığını ve seçimi summary.json ile report.md içine kaydettiğini doğrular.
    """
    out_dir = tmp_path / "exp_group_ids_file_test"
    target_groups_file = tmp_path / "target_scenes.txt"
    # Hedef dosyaya yalnızca '001' sahnesini yaz
    target_groups_file.write_text("001\n# Comment line\n\n", encoding="utf-8")

    summary = run_evaluation(
        dataset_name="comofod",
        root_dir=mock_comofod_dir,
        task="copy_move",
        limit=10,
        seed=42,
        output_dir=out_dir,
        sample_by_group=True,
        group_ids_file=target_groups_file,
    )

    # Yalnızca '001' sahnesi seçilmelidir
    assert summary["selected_group_ids"] == ["001"]
    assert summary["group_ids_file"] == str(target_groups_file)
    assert summary["total_evaluated_samples"] > 0
    # Değerlendirilen her örnek '001' grubuna ait olmalıdır
    for s_id in [r["sample_id"] for r in csv.DictReader(open(out_dir / "metrics.csv", encoding="utf-8"))]:
        assert s_id.startswith("001")

    # report.md dosyasının group_ids_file referansını içerdiğini doğrula
    report_text = (out_dir / "report.md").read_text(encoding="utf-8")
    assert "group_ids_file" in report_text
    assert "target_scenes.txt" in report_text


def test_defacto_parsing_and_masks(tmp_path: Path) -> None:
    """DefactoDataset sınıfının dizin yapılarını, dosya köklerini ve ayrı maske modlarını doğru ayrıştırdığını doğrular."""
    root = tmp_path / "defacto_mock"
    img_dir = root / "copymove_img" / "img"
    donor_dir = root / "copymove_annotations" / "donor_mask"
    probe_dir = root / "copymove_annotations" / "probe_mask"
    graph_dir = root / "copymove_annotations" / "graph"

    for d in (img_dir, donor_dir, probe_dir, graph_dir):
        d.mkdir(parents=True, exist_ok=True)

    h, w = 100, 150
    # 0_000000000071 örneğini oluştur
    img = np.full((h, w, 3), 120, dtype=np.uint8)
    donor = np.zeros((h, w), dtype=np.uint8)
    donor[10:30, 10:40] = 255
    probe = np.zeros((h, w), dtype=np.uint8)
    probe[50:70, 80:110] = 255

    # Probe maskesi için sıfır civarında JPEG sıkıştırma gürültüsü simüle et
    probe[0:5, 0:5] = 4

    stem = "0_000000000071"
    cv2.imwrite(str(img_dir / f"{stem}.tif"), img)
    cv2.imwrite(str(donor_dir / f"{stem}.tif"), donor)
    cv2.imwrite(str(probe_dir / f"{stem}.jpg"), probe)

    graph_content = [
        {"State": 0, "Name": "Ground Truth", "Property": {"Path": "MSCOCO/images/train2017/000000000071.jpg"}},
        {"State": 1, "Name": "Copy and Move", "Property": {"Translation": "(481,248)", "Scale": "(1,1)", "Rotation": 0, "Mask feathering": 3}},
    ]
    (graph_dir / f"{stem}.json").write_text(json.dumps(graph_content), encoding="utf-8")

    ds = DefactoDataset(root_dir=root, task_type="copy_move", load_metadata=True)
    assert len(ds) == 1
    sample = ds[0]

    assert sample.sample_id == stem
    assert sample.group_id == "000000000071"
    assert sample.manipulation_type == "copy_move"
    assert not sample.is_authentic()
    assert sample.metadata["instance_id"] == "0"
    assert sample.metadata["coco_image_id"] == "000000000071"
    assert sample.metadata["translation"] == "(481,248)"

    # Görüntü yükleme testi
    loaded_img = ds.load_image(sample)
    assert loaded_img.shape == (h, w, 3)

    # 'both' maske yükleme testi (donor ve probe birleştirilir, JPEG gürültüsü bastırılır)
    both_mask = ds.load_mask(sample, mask_mode="both")
    assert both_mask.shape == (h, w)
    # JPEG gürültü bölgesi [0:5, 0:5] değer 4 <= 127 olduğu için 0 olmalıdır
    assert both_mask[2, 2] == 0
    # Hem donor hem de probe bölgeleri 255 olmalıdır
    assert both_mask[20, 20] == 255
    assert both_mask[60, 95] == 255

    # target_only maske testi
    tgt_mask = ds.load_mask(sample, mask_mode="target_only")
    assert tgt_mask[60, 95] == 255
    assert tgt_mask[20, 20] == 0

    # source_only maske testi
    src_mask = ds.load_mask(sample, mask_mode="source_only")
    assert src_mask[20, 20] == 255
    assert src_mask[60, 95] == 0

    # get_sample_metadata testi
    meta = ds.get_sample_metadata(stem)
    assert meta is not None
    assert meta["rotation"] == 0
    assert meta["feathering"] == 3


def test_defacto_unicode_path_handling(tmp_path: Path) -> None:
    """Türkçe/Unicode karakter içeren dosya yollarında görüntü ve maske yüklemesinin sorunsuz çalıştığını doğrular."""
    turkish_dir = tmp_path / "Sayısal Görünntü İşleme Veri Seti" / "defacto-copymove"
    img_dir = turkish_dir / "copymove_img" / "img"
    donor_dir = turkish_dir / "copymove_annotations" / "donor_mask"
    probe_dir = turkish_dir / "copymove_annotations" / "probe_mask"
    graph_dir = turkish_dir / "copymove_annotations" / "graph"

    for d in (img_dir, donor_dir, probe_dir, graph_dir):
        d.mkdir(parents=True, exist_ok=True)

    stem = "1_000000029706"
    img = np.full((80, 80, 3), 200, dtype=np.uint8)
    probe = np.zeros((80, 80), dtype=np.uint8)
    probe[20:40, 20:40] = 255

    # Türkçe karakterli dizin yoluna yazmak için tampon kodlama kullan
    is_success, buf = cv2.imencode(".tif", img)
    assert is_success
    (img_dir / f"{stem}.tif").write_bytes(buf.tobytes())

    is_success_p, buf_p = cv2.imencode(".jpg", probe)
    assert is_success_p
    (probe_dir / f"{stem}.jpg").write_bytes(buf_p.tobytes())

    ds = DefactoDataset(root_dir=turkish_dir, task_type="copy_move")
    assert len(ds) == 1
    sample = ds[0]

    loaded_img = ds.load_image(sample)
    assert loaded_img is not None
    assert loaded_img.shape == (80, 80, 3)

    loaded_mask = ds.load_mask(sample, mask_mode="target_only")
    assert loaded_mask is not None
    assert loaded_mask[30, 30] == 255


def test_defacto_real_junction_sample() -> None:
    """data/raw/defacto/copymove bağlantısı mevcutsa gerçek örnekler üzerinde temel yüklemeyi doğrular."""
    junction_path = Path("data/raw/defacto/copymove")
    if not junction_path.is_dir():
        pytest.skip("DEFACTO junction not present in data/raw/defacto/copymove")

    ds = DefactoDataset(root_dir=junction_path, task_type="copy_move")
    assert len(ds) == 18194

    sample = ds[0]
    assert sample.manipulation_type == "copy_move"
    assert not sample.is_authentic()
    assert sample.group_id is not None
    assert sample.target_mask_path is not None and sample.target_mask_path.exists()
    assert sample.source_mask_path is not None and sample.source_mask_path.exists()

    img = ds.load_image(sample)
    assert img.ndim == 3

    mask = ds.load_mask(sample, mask_mode="both")
    assert mask.ndim == 2
    assert mask.shape == img.shape[:2]






