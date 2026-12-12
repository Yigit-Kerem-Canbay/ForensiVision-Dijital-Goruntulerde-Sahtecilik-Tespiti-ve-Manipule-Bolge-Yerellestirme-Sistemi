"""
ForensiVision Hibrit Füzyon (Deep Learning + Geometrik Eşleştirme) Paketi.
"""

from forensivision.fusion.detector import (
    FusionConfig,
    FusionResult,
    ForensiVisionFusionDetector,
    detect_forgery_hybrid,
)
from forensivision.fusion.exif import (
    decode_image_with_exif_orientation,
    extract_exif_metadata,
)
from forensivision.fusion.meta_classifier import (
    FEATURE_NAMES,
    ForensicEvidenceVector,
    StackingForensicClassifier,
    compute_jpeg_blockiness,
    compute_region_discrepancy,
)
from forensivision.fusion.pipeline_v2 import (
    ForensiVisionV2Pipeline,
    ForensiVisionV2Prediction,
)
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
