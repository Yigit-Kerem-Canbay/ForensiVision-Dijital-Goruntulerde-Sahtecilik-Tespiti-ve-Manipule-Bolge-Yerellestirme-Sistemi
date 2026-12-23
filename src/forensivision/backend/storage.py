"""
ForensiVision V5 — SQLite Tabanlı Geçmiş Analiz Deposu (Repository).

Yerleşik `sqlite3` modülünü kullanarak harici veritabanı kurulumu gerektirmeden
analiz geçmişini ve görsel çıktı yollarını kalıcı olarak saklar.
"""

from __future__ import annotations

import json
import shutil
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from forensivision.backend.visuals import build_asset_urls
from forensivision.fusion.v5_engine import ForensiVisionV5Result

DEFAULT_STORAGE_DIR: Path = Path("data/history")


class AnalysisRepository:
    """Thread-safe SQLite analiz geçmişi deposu."""

    def __init__(self, storage_dir: Path = DEFAULT_STORAGE_DIR) -> None:
        """Depo dizinlerini hazırlar ve SQLite tablo şemasını başlatır."""
        self.storage_dir = Path(storage_dir)
        self.db_path = self.storage_dir / "forensivision.db"
        self.assets_root = self.storage_dir / "assets"
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.assets_root.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        """Çoklu iş parçacığı uyumlu ve sözlük erişimli SQLite bağlantısı açar."""
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        """`analyses` tablosu mevcut değilse şemayı oluşturur."""
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS analyses (
                    id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    file_size_bytes INTEGER NOT NULL,
                    width INTEGER NOT NULL,
                    height INTEGER NOT NULL,
                    verdict TEXT NOT NULL,
                    verdict_label_tr TEXT NOT NULL,
                    is_tampered INTEGER NOT NULL,
                    tampered_probability REAL NOT NULL,
                    decision_threshold REAL NOT NULL,
                    sensitivity TEXT NOT NULL,
                    resolution_tier TEXT NOT NULL,
                    resolution_tier_label_tr TEXT NOT NULL,
                    inference_mode TEXT NOT NULL,
                    tampered_area_ratio REAL NOT NULL,
                    elapsed_ms REAL NOT NULL,
                    warnings_json TEXT NOT NULL,
                    exif_json TEXT NOT NULL,
                    pass_scores_json TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def get_asset_dir(self, record_id: str) -> Path:
        """Belirtilen analiz kaydına ait görsel varlık klasör yolunu döndürür."""
        return self.assets_root / record_id

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        """Veritabanı satırını API yanıtına uygun JSON-serileştirilebilir sözlüğe dönüştürür."""
        record_id = str(row["id"])
        return {
            "id": record_id,
            "created_at": str(row["created_at"]),
            "filename": str(row["filename"]),
            "file_size_bytes": int(row["file_size_bytes"]),
            "image_size": {"width": int(row["width"]), "height": int(row["height"])},
            "verdict": str(row["verdict"]),
            "verdict_label_tr": str(row["verdict_label_tr"]),
            "is_tampered": bool(row["is_tampered"]),
            "tampered_probability": float(row["tampered_probability"]),
            "decision_threshold": float(row["decision_threshold"]),
            "sensitivity": str(row["sensitivity"]),
            "resolution_tier": str(row["resolution_tier"]),
            "resolution_tier_label_tr": str(row["resolution_tier_label_tr"]),
            "inference_mode": str(row["inference_mode"]),
            "tampered_area_ratio": float(row["tampered_area_ratio"]),
            "elapsed_ms": float(row["elapsed_ms"]),
            "warnings": json.loads(row["warnings_json"]),
            "exif": json.loads(row["exif_json"]),
            "pass_scores": json.loads(row["pass_scores_json"]),
            "assets": build_asset_urls(record_id),
        }

    def save_record(
        self,
        record_id: str,
        filename: str,
        file_size_bytes: int,
        result: ForensiVisionV5Result,
    ) -> dict[str, Any]:
        """Analiz sonucunu ve üst verilerini veritabanına ekler, kaydedilen sözlüğü döndürür."""
        created_at = datetime.now(timezone.utc).isoformat()
        width, height = result.image_size
        # Yol enjeksiyonunu önlemek için yalnızca temel dosya adını sakla
        safe_name = Path(filename).name if filename else "image"

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO analyses (
                    id, created_at, filename, file_size_bytes, width, height,
                    verdict, verdict_label_tr, is_tampered, tampered_probability,
                    decision_threshold, sensitivity, resolution_tier,
                    resolution_tier_label_tr, inference_mode, tampered_area_ratio,
                    elapsed_ms, warnings_json, exif_json, pass_scores_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record_id,
                    created_at,
                    safe_name,
                    int(file_size_bytes),
                    int(width),
                    int(height),
                    result.verdict,
                    result.verdict_label_tr,
                    1 if result.is_tampered else 0,
                    float(result.tampered_probability),
                    float(result.decision_threshold),
                    result.sensitivity,
                    result.resolution_tier,
                    result.resolution_tier_label_tr,
                    result.inference_mode,
                    float(result.tampered_area_ratio),
                    float(result.elapsed_ms),
                    json.dumps(result.warnings, ensure_ascii=False),
                    json.dumps(result.exif, ensure_ascii=False),
                    json.dumps(result.pass_scores, ensure_ascii=False),
                ),
            )
            conn.commit()

        rec = self.get_record(record_id)
        if rec is None:
            raise RuntimeError("Kaydedilen analiz veritabanından okunamadı.")
        return rec

    def list_records(self, limit: int = 50, offset: int = 0) -> list[dict[str, Any]]:
        """Kayıtları yeniden eskiye sıralayarak sayfalı biçimde listeler."""
        safe_limit = max(1, min(200, int(limit)))
        safe_offset = max(0, int(offset))
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM analyses
                ORDER BY created_at DESC
                LIMIT ? OFFSET ?
                """,
                (safe_limit, safe_offset),
            ).fetchall()
        return [self._row_to_dict(r) for r in rows]

    def get_record(self, record_id: str) -> dict[str, Any] | None:
        """Verilen kimliğe sahip analiz kaydını getirir; bulunamazsa `None` döndürür."""
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM analyses WHERE id = ?", (record_id,)).fetchone()
        return self._row_to_dict(row) if row is not None else None

    def delete_record(self, record_id: str) -> bool:
        """Kaydı veritabanından ve ilişkili görsel varlık klasörünü diskten siler."""
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM analyses WHERE id = ?", (record_id,))
            conn.commit()
            deleted = cur.rowcount > 0

        # Veritabanı silme işlemi başarılıysa diski de temizle
        if deleted:
            asset_dir = self.get_asset_dir(record_id)
            if asset_dir.exists():
                shutil.rmtree(asset_dir, ignore_errors=True)
        return deleted

    def get_stats(self) -> dict[str, int]:
        """Tüm geçmiş kayıtlar üzerinden karar sınıfı dağılımını hesaplar."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT verdict, COUNT(*) AS cnt FROM analyses GROUP BY verdict"
            ).fetchall()
        counts = {"clean": 0, "suspicious": 0, "tampered": 0}
        for row in rows:
            v = str(row["verdict"])
            if v in counts:
                counts[v] = int(row["cnt"])
        return {
            "total": sum(counts.values()),
            "clean": counts["clean"],
            "suspicious": counts["suspicious"],
            "tampered": counts["tampered"],
        }
