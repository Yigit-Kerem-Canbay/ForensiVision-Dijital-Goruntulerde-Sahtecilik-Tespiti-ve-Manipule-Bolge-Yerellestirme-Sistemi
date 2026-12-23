"""
ForensiVision V5 — FastAPI Backend, SQLite ve SSE Entegrasyon Testleri.

Bu modül; sağlık kontrolü, tekil ve akışlı (SSE) görüntü analizi, görsel varlık
sunumu, analiz geçmişi CRUD işlemleri ile güvenlik ve hata koruma mekanizmalarını doğrular.
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from forensivision.backend import create_app
from forensivision.fusion import ForensiVisionV5Engine
from forensivision.models import ForensiVisionV2Net


def _make_sample_jpeg(width: int = 360, height: int = 240, software: str = "Adobe Photoshop 2025") -> bytes:
    """Belirtilen boyut ve EXIF yazılım bilgisiyle deterministik bir test JPEG bayt dizisi üretir."""
    arr = np.random.default_rng(7).integers(30, 220, size=(height, width, 3), dtype=np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    exif = img.getexif()
    exif[0x010F] = "Canon"
    exif[0x0110] = "EOS-Test"
    exif[0x0131] = software
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif.tobytes(), quality=90)
    return buf.getvalue()


@pytest.fixture()
def client(tmp_path: Path) -> TestClient:
    """Rastgele ağırlıklı CPU V5 motoru ve geçici depolama dizini ile izole FastAPI test istemcisi oluşturur."""
    model = ForensiVisionV2Net(pretrained_backbone=False)
    engine = ForensiVisionV5Engine(model=model, device="cpu", input_size=256, med_long_side=512)
    app = create_app(engine=engine, storage_dir=tmp_path / "history")
    with TestClient(app) as tc:
        yield tc


def test_health_endpoint(client: TestClient) -> None:
    """Sağlık kontrolü (/api/health) uç noktasının model durumunu, sürümü ve çözünürlük katmanlarını döndürdüğünü doğrular."""
    # Sağlık uç noktasına istek gönder
    resp = client.get("/api/health")
    # Yanıt durumunu ve beklenen alanları doğrula
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["model_loaded"] is True
    assert data["model_version"] == "ForensiVision V5"
    assert set(data["tiers"].keys()) == {"small_le_512", "medium_513_1280", "large_gt_1280"}


def test_analyze_and_assets_and_history_crud(client: TestClient) -> None:
    """Görüntü analizi, üretilen varlıkların sunumu ve geçmiş kayıtlarının listeleme/detay/silme yaşam döngüsünü test eder."""
    # Örnek JPEG oluştur ve analiz uç noktasına gönder
    jpeg_bytes = _make_sample_jpeg(width=360, height=240)
    resp = client.post(
        "/api/analyze",
        files={"file": ("test_photo.jpg", jpeg_bytes, "image/jpeg")},
        data={"sensitivity": "balanced"},
    )
    assert resp.status_code == 200
    rec = resp.json()
    rec_id = rec["id"]

    assert rec["filename"] == "test_photo.jpg"
    assert rec["resolution_tier"] == "small_le_512"
    assert rec["exif"]["editing_software_detected"] is True
    assert any("Adobe Photoshop 2025" in w for w in rec["warnings"])
    assert any("Düşük çözünürlüklü" in w for w in rec["warnings"])

    # Tüm 5 görsel varlığı erişilebilir ve boş olmamalı
    for key in ("original", "heatmap", "overlay", "mask", "thumb"):
        asset_resp = client.get(rec["assets"][key])
        assert asset_resp.status_code == 200
        assert len(asset_resp.content) > 50

    # History list & detail
    hist_resp = client.get("/api/history")
    assert hist_resp.status_code == 200
    hist = hist_resp.json()
    assert hist["stats"]["total"] == 1
    assert hist["items"][0]["id"] == rec_id

    detail_resp = client.get(f"/api/history/{rec_id}")
    assert detail_resp.status_code == 200
    assert detail_resp.json()["id"] == rec_id

    # Delete lifecycle
    del_resp = client.delete(f"/api/history/{rec_id}")
    assert del_resp.status_code == 200
    assert del_resp.json()["deleted"] is True

    assert client.get(f"/api/history/{rec_id}").status_code == 404
    assert client.get(rec["assets"]["original"]).status_code == 404
    assert client.get("/api/history").json()["stats"]["total"] == 0


def test_analyze_stream_sse(client: TestClient) -> None:
    """SSE (/api/analyze/stream) uç noktasının 6 aşamalı ilerleme olaylarını ve final analiz sonucunu aktardığını doğrular."""
    # Orta çözünürlüklü örnek görseli akışlı analiz uç noktasına gönder
    jpeg_bytes = _make_sample_jpeg(width=640, height=480, software="Camera App")
    with client.stream(
        "POST",
        "/api/analyze/stream",
        files={"file": ("stream_test.jpg", jpeg_bytes, "image/jpeg")},
        data={"sensitivity": "strict"},
    ) as resp:
        assert resp.status_code == 200
        events = []
        for line in resp.iter_lines():
            if line.startswith("data: "):
                events.append(json.loads(line[6:]))

    # İlerleme ve tamamlanma olaylarının sırasını ve geçmiş kaydını doğrula
    progress_events = [e for e in events if e["type"] == "progress"]
    complete_events = [e for e in events if e["type"] == "complete"]
    assert len(progress_events) == 6
    assert [e["step"] for e in progress_events] == [1, 2, 3, 4, 5, 6]
    assert len(complete_events) == 1
    rec = complete_events[0]["result"]
    assert rec["sensitivity"] == "strict"
    assert rec["resolution_tier"] == "medium_513_1280"
    assert client.get(f"/api/history/{rec['id']}").status_code == 200


def test_error_and_security_guards(client: TestClient) -> None:
    """Bozuk görsel, geçersiz hassasiyet parametresi ve path traversal girişimlerinin uygun HTTP hata kodlarıyla reddedildiğini doğrular."""
    # Bozuk görsel baytları -> 400
    bad_img = client.post(
        "/api/analyze",
        files={"file": ("bad.jpg", b"not-a-valid-image", "image/jpeg")},
        data={"sensitivity": "balanced"},
    )
    assert bad_img.status_code == 400

    # Geçersiz hassasiyet -> 400
    bad_sens = client.post(
        "/api/analyze",
        files={"file": ("ok.jpg", _make_sample_jpeg(), "image/jpeg")},
        data={"sensitivity": "ultra"},
    )
    assert bad_sens.status_code == 400

    # İzin verilmeyen dosya adı / path traversal -> 400/404
    assert client.get("/api/assets/abcdef123456/secret.txt").status_code == 400
    assert client.get("/api/assets/..%2Fetc/passwd").status_code in (400, 404)
    assert client.get("/api/history/bad!id").status_code == 400
