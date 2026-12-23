"""
ForensiVision V5 — FastAPI Backend Paketi.

Bu paket; REST/SSE API uygulamasını, SQLite tabanlı analiz geçmişi deposunu
ve web arayüzü için görsel çıktı üreticisini dışa aktarır.
"""

# Temel backend bileşenlerini paket kökünden erişilebilir kıl
from forensivision.backend.app import app, create_app
from forensivision.backend.storage import AnalysisRepository, DEFAULT_STORAGE_DIR
from forensivision.backend.visuals import ALLOWED_ASSET_FILES, save_visual_bundle

# Dışa aktarılan herkese açık semboller
__all__ = [
    "app",
    "create_app",
    "AnalysisRepository",
    "DEFAULT_STORAGE_DIR",
    "ALLOWED_ASSET_FILES",
    "save_visual_bundle",
]
