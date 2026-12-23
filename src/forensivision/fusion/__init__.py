"""
ForensiVision Hibrit Füzyon ve Çıkarım (Inference) Paketi.

Bu paket; V5 3-kademeli üretim çıkarım motorunu (`ForensiVisionV5Engine`),
EXIF üst veri ve yönlendirme yardımcılarını, V2 çift ölçekli çıkarım hattını,
stacking meta-sınıflandırıcıyı ve klasik ONNX+SIFT hibrit dedektörünü içerir.
"""

# Klasik ONNX + SIFT hibrit dedektör (v1 uyumluluğu)
from forensivision.fusion.detector import (
    FusionConfig,
    FusionResult,
    ForensiVisionFusionDetector,
    detect_forgery_hybrid,
)

# EXIF üst veri okuma ve yönlendirme düzeltme
from forensivision.fusion.exif import (
    decode_image_with_exif_orientation,
    extract_exif_metadata,
)

# 16 boyutlu adli kanıt çıkarımı ve stacking meta-sınıflandırıcı
from forensivision.fusion.meta_classifier import (
    FEATURE_NAMES,
    ForensicEvidenceVector,
    StackingForensicClassifier,
    compute_jpeg_blockiness,
    compute_region_discrepancy,
)

# V2 çift ölçekli (Global + Yerel ROI) hibrit çıkarım hattı
from forensivision.fusion.pipeline_v2 import (
    ForensiVisionV2Pipeline,
    ForensiVisionV2Prediction,
)

# V5 3-kademeli çözünürlük duyarlı üretim çıkarım motoru
from forensivision.fusion.v5_engine import (
    DEFAULT_V5_WEIGHTS,
    LOW_RES_WARNING_PX,
    SUSPICIOUS_MARGIN,
    TIER_CONFIGS,
    ForensiVisionV5Engine,
    ForensiVisionV5Result,
    select_resolution_tier,
    smart_letterbox_to_square,
)

__all__ = [
    "FusionConfig",
    "FusionResult",
    "ForensiVisionFusionDetector",
    "detect_forgery_hybrid",
    "extract_exif_metadata",
    "decode_image_with_exif_orientation",
    "FEATURE_NAMES",
    "ForensicEvidenceVector",
    "StackingForensicClassifier",
    "compute_jpeg_blockiness",
    "compute_region_discrepancy",
    "ForensiVisionV2Pipeline",
    "ForensiVisionV2Prediction",
    "DEFAULT_V5_WEIGHTS",
    "LOW_RES_WARNING_PX",
    "SUSPICIOUS_MARGIN",
    "TIER_CONFIGS",
    "ForensiVisionV5Engine",
    "ForensiVisionV5Result",
    "select_resolution_tier",
    "smart_letterbox_to_square",
]
