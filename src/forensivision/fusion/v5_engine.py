"""
ForensiVision V5 — 3 Çözünürlük Kademeli Üretim Çıkarım Motoru.

Bu modül, 9.610 görsellik Kaggle kalibrasyonu ve 270 gerçek telefon fotoğrafı doğrulamasıyla
kanıtlanmış üretim stratejisini uygular:

1. Kademe 1 (`small_le_512`, `max(H, W) <= 512`):
   - Tek Geçiş + Yatay Ayna TTA (`balanced=0.2796`, `strict=0.3329`).
2. Kademe 2 (`medium_513_1280`, `512 < max(H, W) <= 1280`):
   - 6-Geçişli Merkez Örtüşmeli (`Global 512 + 4 Köşe + 1 Merkez` @ `1024px`)
     + 2B Hann Dikişsiz Maske Birleştirme (`balanced=0.3035`, `strict=0.3510`).
3. Kademe 3 (`large_gt_1280`, `max(H, W) > 1280`):
   - 6-Geçişli Merkez Örtüşmeli (`Global 512 + 4 Köşe + 1 Merkez` @ `1024px`)
     + 2B Hann Dikişsiz Maske Birleştirme (`balanced=0.4600`, `strict=0.5150`).

Kritik Hizalama Garantisi:
- Her letterbox kare tahmini daima `[c_top : c_top + c_nh, c_left : c_left + c_nw]`
  dilimiyle geri çözülür; asla `(0, 0)` köşesinden `[:th, :tw]` kesilmez.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal

import cv2
import numpy as np
import torch

from forensivision.fusion.exif import (
    decode_image_with_exif_orientation,
    extract_exif_metadata,
)
from forensivision.models.forensivision_v2 import ForensiVisionV2Net

SensitivityMode = Literal["balanced", "strict"]
VerdictType = Literal["clean", "suspicious", "tampered"]

# Karar eşikleri ve 3-kademeli çözünürlük kalibrasyon sabitleri
SUSPICIOUS_MARGIN: float = 0.05
LOW_RES_WARNING_PX: int = 320
DEFAULT_V5_WEIGHTS: Path = Path("models/v5_trained/forensivision_v5_best.pt")

# Her çözünürlük kademesi için doğrulanmış çıkarım modu ve balanced/strict eşikleri
TIER_CONFIGS: dict[str, dict[str, Any]] = {
    "small_le_512": {
        "mode": "single_tta",
        "balanced": 0.2796,
        "strict": 0.3329,
        "label_tr": "Küçük Görsel (≤512px) — Tek Geçiş + Yatay TTA",
    },
    "medium_513_1280": {
        "mode": "six_pass",
        "balanced": 0.3035,
        "strict": 0.3510,
        "label_tr": "Orta Görsel (513–1280px) — 6-Geçişli Merkez Örtüşmeli",
    },
    "large_gt_1280": {
        "mode": "six_pass",
        "balanced": 0.4600,
        "strict": 0.5150,
        "label_tr": "Yüksek Çözünürlük (>1280px) — 6-Geçişli Merkez Örtüşmeli",
    },
}

VERDICT_LABELS_TR: dict[str, str] = {
    "clean": "Temiz (Manipülasyon İzi Bulunamadı)",
    "suspicious": "Şüpheli (Sınırda Bulgu — Uzman İncelemesi Önerilir)",
    "tampered": "Manipülasyon Tespit Edildi",
}


def select_resolution_tier(height: int, width: int) -> str:
    """Görselin uzun kenarına göre kalibre edilmiş çözünürlük kademesini seçer."""
    long_side = max(int(height), int(width))
    if long_side <= 512:
        return "small_le_512"
    if long_side <= 1280:
        return "medium_513_1280"
    return "large_gt_1280"


def smart_letterbox_to_square(
    img: np.ndarray,
    target_size: int = 512,
) -> tuple[np.ndarray, np.ndarray, tuple[int, int, int, int]]:
    """
    Küçük görselleri büyütmeden, büyükleri oranını koruyarak küçültüp
    8-piksel hizalı gri (128) kareye yerleştirir.

    Dönüş:
        (img_sq, valid_sq, (left, top, new_w, new_h))
    """
    # Uzun kenar <= 512 ise büyütmeden koru; > 512 ise en-boy oranını koruyarak küçült
    h, w = img.shape[:2]
    if max(h, w) > target_size:
        scale = float(target_size) / float(max(h, w))
        new_w = max(8, min(target_size, int(round(w * scale))))
        new_h = max(8, min(target_size, int(round(h * scale))))
        img_r = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    else:
        new_w, new_h = w, h
        img_r = img

    if new_h == target_size and new_w == target_size:
        valid_full = np.full((target_size, target_size), 255, dtype=np.uint8)
        return img_r, valid_full, (0, 0, target_size, target_size)

    # 8-piksel (JPEG/DCT blok) hizalı merkez dolgusu hesapla ve gri (128) kenarlık ekle
    valid_r = np.full((new_h, new_w), 255, dtype=np.uint8)
    pad_h = target_size - new_h
    pad_w = target_size - new_w
    top = ((pad_h // 2) // 8) * 8
    bottom = pad_h - top
    left = ((pad_w // 2) // 8) * 8
    right = pad_w - left

    img_sq = cv2.copyMakeBorder(
        img_r,
        top,
        bottom,
        left,
        right,
        borderType=cv2.BORDER_CONSTANT,
        value=(128, 128, 128),
    )
    valid_sq = cv2.copyMakeBorder(
        valid_r,
        top,
        bottom,
        left,
        right,
        borderType=cv2.BORDER_CONSTANT,
        value=0,
    )
    return img_sq, valid_sq, (left, top, new_w, new_h)


def make_2d_hann_window(size: int = 512, min_floor: float = 0.15) -> np.ndarray:
    """Karo kenarlarındaki dikiş izini yok eden 2B Hann/Kosinüs ağırlık penceresi."""
    w1d = np.hanning(size).astype(np.float32)
    w1d = np.maximum(w1d, min_floor)
    w2d = np.outer(w1d, w1d)
    return w2d / float(w2d.max())


def _to_tensors(
    img_sq: np.ndarray,
    valid_sq: np.ndarray,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """BGR uint8 kare görseli ve geçerlilik maskesini model girdi tensörlerine dönüştürür."""
    rgb = cv2.cvtColor(img_sq, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    x_t = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).contiguous().to(device)
    v_t = torch.from_numpy((valid_sq > 127).astype(np.float32)).unsqueeze(0).unsqueeze(0).contiguous().to(device)
    return x_t, v_t


def _score_outputs(
    out: Any,
    valid_mask: torch.Tensor,
    k5: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Model çıktılarından kalibre edilmiş `0.55 * cls_p + 0.45 * top5(prob_m * conf_m)` skorunu hesaplar."""
    prob_m = torch.sigmoid(out.mask_logits) * valid_mask
    conf_m = torch.sigmoid(out.confidence_logits) * valid_mask
    cls_p = torch.sigmoid(out.cls_logits).view(-1)
    w_anom = prob_m * conf_m
    top5 = torch.topk(w_anom.view(w_anom.shape[0], -1), k=k5, dim=1)[0].mean(dim=1)
    dl_sc = (0.55 * cls_p + 0.45 * top5).cpu().numpy()
    return (
        dl_sc.astype(np.float32),
        prob_m.squeeze(1).cpu().numpy().astype(np.float32),
        conf_m.squeeze(1).cpu().numpy().astype(np.float32),
    )


def _postprocess_binary_mask(prob_map: np.ndarray, threshold: float = 0.50) -> np.ndarray:
    """Manipülasyon olasılık haritasını morfolojik olarak temizleyip ikili maskeye (0/255) dönüştürür."""
    # Morfolojik açma/kapama ile tekil gürültü noktalarını temizle
    h, w = prob_map.shape[:2]
    raw_bin = (prob_map >= threshold).astype(np.uint8) * 255
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    clean_bin = cv2.morphologyEx(raw_bin, cv2.MORPH_OPEN, k5)
    clean_bin = cv2.morphologyEx(clean_bin, cv2.MORPH_CLOSE, k5)

    # Bağlantılı bileşen analizi ile çok küçük yanlış pozitif adacıklarını ele
    num_lbl, lbls, stats, _ = cv2.connectedComponentsWithStats(clean_bin, connectivity=8)
    filtered = np.zeros_like(clean_bin)
    min_cc_px = max(32, int(h * w * 0.0003))
    for i in range(1, num_lbl):
        if int(stats[i, cv2.CC_STAT_AREA]) >= min_cc_px:
            filtered[lbls == i] = 255
    return filtered


@dataclass(frozen=True)
class ForensiVisionV5Result:
    """ForensiVision V5 uçtan uca analiz sonucu."""

    verdict: VerdictType
    verdict_label_tr: str
    is_tampered: bool
    tampered_probability: float
    decision_threshold: float
    sensitivity: SensitivityMode
    resolution_tier: str
    resolution_tier_label_tr: str
    inference_mode: str
    image_size: tuple[int, int]  # (W, H)
    tampered_area_ratio: float
    elapsed_ms: float
    binary_mask: np.ndarray      # (H, W) uint8 (0 veya 255)
    probability_map: np.ndarray  # (H, W) float32 [0.0, 1.0]
    confidence_map: np.ndarray   # (H, W) float32 [0.0, 1.0]
    warnings: list[str]
    exif: dict[str, Any]
    pass_scores: dict[str, float]

    def to_summary_dict(self) -> dict[str, Any]:
        """NumPy dizileri hariç JSON serileştirilebilir özet sözlüğü döndürür."""
        return {
            "verdict": self.verdict,
            "verdict_label_tr": self.verdict_label_tr,
            "is_tampered": self.is_tampered,
            "tampered_probability": self.tampered_probability,
            "decision_threshold": self.decision_threshold,
            "sensitivity": self.sensitivity,
            "resolution_tier": self.resolution_tier,
            "resolution_tier_label_tr": self.resolution_tier_label_tr,
            "inference_mode": self.inference_mode,
            "image_size": {"width": self.image_size[0], "height": self.image_size[1]},
            "tampered_area_ratio": self.tampered_area_ratio,
            "elapsed_ms": self.elapsed_ms,
            "warnings": list(self.warnings),
            "exif": dict(self.exif),
            "pass_scores": dict(self.pass_scores),
        }


class ForensiVisionV5Engine:
    """
    ForensiVision V5 (SwinV2-Tiny + SRM/Bayar/DCT + 2D Self-Correlation)
    3-Kademeli Çözünürlük Duyarlı Üretim Çıkarım Motoru.
    """

    def __init__(
        self,
        model: ForensiVisionV2Net,
        device: str | torch.device = "cpu",
        input_size: int = 512,
        med_long_side: int = 1024,
    ) -> None:
        """Motoru, hedef cihazı, ağ girdi boyutunu ve 2B Hann birleştirme penceresini hazırlar."""
        self.device = torch.device(device)
        self.input_size = int(input_size)
        self.med_long_side = int(med_long_side)
        self.model = model.to(self.device).eval()
        self._hann_win = make_2d_hann_window(self.input_size, min_floor=0.15)
        self._k5 = max(1, (self.input_size * self.input_size) // 20)

    @classmethod
    def from_checkpoint(
        cls,
        weights_path: str | Path = DEFAULT_V5_WEIGHTS,
        device: str | torch.device | None = None,
        input_size: int = 512,
    ) -> ForensiVisionV5Engine:
        """Eğitilmiş V5 `.pt` ağırlık dosyasını `strict=True` ile yükler."""
        w_path = Path(weights_path)
        if not w_path.exists():
            raise FileNotFoundError(f"ForensiVision V5 model ağırlığı bulunamadı: {w_path}")

        resolved_device = (
            torch.device("cuda" if torch.cuda.is_available() else "cpu")
            if device is None
            else torch.device(device)
        )
        model = ForensiVisionV2Net(pretrained_backbone=False)
        try:
            ckpt = torch.load(w_path, map_location=resolved_device, weights_only=False)
        except TypeError:
            ckpt = torch.load(w_path, map_location=resolved_device)

        state = ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt
        model.load_state_dict(state, strict=True)
        return cls(model=model, device=resolved_device, input_size=input_size)

    def _emit_progress(
        self,
        callback: Callable[[int, int, str], None] | None,
        step: int,
        total: int,
        label: str,
    ) -> None:
        """İsteğe bağlı ilerleme geri çağrısına adım bilgisini iletir."""
        if callback is not None:
            callback(step, total, label)

    def _run_single_tta(
        self,
        image_bgr: np.ndarray,
        progress_callback: Callable[[int, int, str], None] | None,
    ) -> tuple[float, np.ndarray, np.ndarray, dict[str, float]]:
        """Kademe 1 (<=512px): Tek geçiş + yatay ayna (TTA) çıkarımını çalıştırır."""
        orig_h, orig_w = image_bgr.shape[:2]
        g_sq, g_v, (left, top, nw, nh) = smart_letterbox_to_square(image_bgr, target_size=self.input_size)
        x_orig, v_orig = _to_tensors(g_sq, g_v, self.device)

        self._emit_progress(progress_callback, 1, 2, "Orijinal görünüm analiz ediliyor...")
        out_orig = self.model(x_orig, valid_mask=v_orig)
        sc_orig, p_orig, c_orig = _score_outputs(out_orig, v_orig, self._k5)

        self._emit_progress(progress_callback, 2, 2, "Yatay ayna (TTA) doğrulaması yapılıyor...")
        x_flip = torch.flip(x_orig, dims=[3])
        v_flip = torch.flip(v_orig, dims=[3])
        out_flip = self.model(x_flip, valid_mask=v_flip)
        sc_flip, p_flip, c_flip = _score_outputs(out_flip, v_flip, self._k5)

        p_flip_un = np.fliplr(p_flip[0])
        c_flip_un = np.fliplr(c_flip[0])

        # Kalibre edilmiş TTA ortalaması
        prob_avg = 0.5 * (p_orig[0] + p_flip_un)
        conf_avg = 0.5 * (c_orig[0] + c_flip_un)
        cls_avg = 0.5 * (
            float(torch.sigmoid(out_orig.cls_logits).view(-1)[0].cpu())
            + float(torch.sigmoid(out_flip.cls_logits).view(-1)[0].cpu())
        )
        v_np = (g_v > 127).astype(np.float32)
        anom_flat = (prob_avg * conf_avg * v_np).reshape(-1)
        top_vals = np.partition(anom_flat, -self._k5)[-self._k5 :]
        dl_score = float(0.55 * cls_avg + 0.45 * float(top_vals.mean()))

        # Letterbox hizalama koruması: sadece gerçek görsel alanını dilimle
        prob_valid = prob_avg[top : top + nh, left : left + nw]
        conf_valid = conf_avg[top : top + nh, left : left + nw]

        prob_full = cv2.resize(prob_valid, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
        conf_full = cv2.resize(conf_valid, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
        prob_full = np.clip(prob_full, 0.0, 1.0).astype(np.float32)
        conf_full = np.clip(conf_full, 0.0, 1.0).astype(np.float32)

        pass_scores = {
            "original": round(float(sc_orig[0]), 4),
            "hflip_tta": round(float(sc_flip[0]), 4),
        }
        return dl_score, prob_full, conf_full, pass_scores

    def _run_six_pass(
        self,
        image_bgr: np.ndarray,
        progress_callback: Callable[[int, int, str], None] | None,
    ) -> tuple[float, np.ndarray, np.ndarray, dict[str, float]]:
        """Kademe 2 ve 3 (>512px): 6-geçişli merkez örtüşmeli (Global + 4 Köşe + Merkez)
        çıkarım yapar ve 2B Hann penceresi ile dikişsiz olasılık haritası birleştirir.
        """
        orig_h, orig_w = image_bgr.shape[:2]
        s = self.input_size

        # 1. Global Geçiş (512x512 letterbox)
        self._emit_progress(progress_callback, 1, 6, "Genel sahne taraması yapılıyor (1/6)...")
        g_sq, g_v, (g_left, g_top, g_nw, g_nh) = smart_letterbox_to_square(image_bgr, target_size=s)
        xg, vg = _to_tensors(g_sq, g_v, self.device)
        out_g = self.model(xg, valid_mask=vg)
        sc_g, p_g, c_g = _score_outputs(out_g, vg, self._k5)
        s_global = float(sc_g[0])

        # 2. Orta Çözünürlük (uzun kenar med_long_side): 4 köşe + 1 merkez karo
        if max(orig_h, orig_w) > self.med_long_side:
            scale = float(self.med_long_side) / float(max(orig_h, orig_w))
            mh = max(64, int(round(orig_h * scale)))
            mw = max(64, int(round(orig_w * scale)))
            med_img = cv2.resize(image_bgr, (mw, mh), interpolation=cv2.INTER_AREA)
        else:
            med_img = image_bgr
            mh, mw = orig_h, orig_w

        tile_specs = [
            ("top_left", "Sol üst bölge taranıyor (2/6)...", 0, 0),
            ("top_right", "Sağ üst bölge taranıyor (3/6)...", max(0, mw - s), 0),
            ("bottom_left", "Sol alt bölge taranıyor (4/6)...", 0, max(0, mh - s)),
            ("bottom_right", "Sağ alt bölge taranıyor (5/6)...", max(0, mw - s), max(0, mh - s)),
            (
                "center",
                "Merkez bölge taranıyor (6/6)...",
                max(0, (mw - s) // 2),
                max(0, (mh - s) // 2),
            ),
        ]

        prob_num = np.zeros((mh, mw), dtype=np.float32)
        conf_num = np.zeros((mh, mw), dtype=np.float32)
        weight_den = np.zeros((mh, mw), dtype=np.float32)
        pass_scores: dict[str, float] = {"global": round(s_global, 4)}
        tile_scores: list[float] = []

        for idx, (name, label, x0, y0) in enumerate(tile_specs, start=2):
            self._emit_progress(progress_callback, idx, 6, label)
            y1 = min(mh, y0 + s)
            x1 = min(mw, x0 + s)
            crop = med_img[y0:y1, x0:x1]
            c_sq, c_v, (c_left, c_top, c_nw, c_nh) = smart_letterbox_to_square(crop, target_size=s)
            xc, vc = _to_tensors(c_sq, c_v, self.device)
            out_c = self.model(xc, valid_mask=vc)
            sc_c, p_c, c_c = _score_outputs(out_c, vc, self._k5)

            tile_score = float(sc_c[0])
            tile_scores.append(tile_score)
            pass_scores[name] = round(tile_score, 4)

            # Kritik: Her karoda gerçek piksel alanını (c_top/c_left ofsetiyle) dilimle
            p_valid = p_c[0][c_top : c_top + c_nh, c_left : c_left + c_nw]
            c_valid = c_c[0][c_top : c_top + c_nh, c_left : c_left + c_nw]

            tw, th = x1 - x0, y1 - y0
            if (c_nh, c_nw) != (th, tw):
                p_valid = cv2.resize(p_valid, (tw, th), interpolation=cv2.INTER_LINEAR)
                c_valid = cv2.resize(c_valid, (tw, th), interpolation=cv2.INTER_LINEAR)

            if (th, tw) == (s, s):
                w_crop = self._hann_win
            else:
                w_crop = cv2.resize(self._hann_win, (tw, th), interpolation=cv2.INTER_LINEAR)

            # 2B Hann penceresi ağırlıklarıyla karo biriktiricilerine ekle
            prob_num[y0:y1, x0:x1] += w_crop * p_valid
            conf_num[y0:y1, x0:x1] += w_crop * c_valid
            weight_den[y0:y1, x0:x1] += w_crop

        # 5 yerel karonun Hann-ağırlıklı ortalamasını al ve 1. global geçişle (%35 global + %65 yerel) harmanla
        hann_prob = prob_num / np.maximum(weight_den, 1e-6)
        hann_conf = conf_num / np.maximum(weight_den, 1e-6)

        g_prob_valid = p_g[0][g_top : g_top + g_nh, g_left : g_left + g_nw]
        g_conf_valid = c_g[0][g_top : g_top + g_nh, g_left : g_left + g_nw]
        g_prob_up = cv2.resize(g_prob_valid, (mw, mh), interpolation=cv2.INTER_LINEAR)
        g_conf_up = cv2.resize(g_conf_valid, (mw, mh), interpolation=cv2.INTER_LINEAR)

        blended_prob = 0.35 * g_prob_up + 0.65 * hann_prob
        blended_conf = 0.35 * g_conf_up + 0.65 * hann_conf

        prob_full = cv2.resize(blended_prob, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
        conf_full = cv2.resize(blended_conf, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
        prob_full = np.clip(prob_full, 0.0, 1.0).astype(np.float32)
        conf_full = np.clip(conf_full, 0.0, 1.0).astype(np.float32)

        dl_score = float(max(s_global, max(tile_scores)))
        return dl_score, prob_full, conf_full, pass_scores

    @torch.no_grad()
    def predict(
        self,
        image_bgr: np.ndarray,
        sensitivity: SensitivityMode = "balanced",
        exif: dict[str, Any] | None = None,
        progress_callback: Callable[[int, int, str], None] | None = None,
    ) -> ForensiVisionV5Result:
        """BGR uint8 görsel üzerinde 3-kademeli V5 adli analizini çalıştırır."""
        if image_bgr is None or image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
            raise ValueError("Geçerli bir 3 kanallı BGR görüntü bekleniyor.")
        if sensitivity not in ("balanced", "strict"):
            raise ValueError(f"Geçersiz hassasiyet modu: {sensitivity}")

        # Çözünürlük kademesini seç ve ilgili kademe modunu (single_tta veya six_pass) çalıştır
        t0 = time.perf_counter()
        orig_h, orig_w = image_bgr.shape[:2]
        tier_key = select_resolution_tier(orig_h, orig_w)
        tier_cfg = TIER_CONFIGS[tier_key]
        threshold = float(tier_cfg[sensitivity])
        mode = str(tier_cfg["mode"])

        if mode == "single_tta":
            dl_score, prob_map, conf_map, pass_scores = self._run_single_tta(image_bgr, progress_callback)
        else:
            dl_score, prob_map, conf_map, pass_scores = self._run_six_pass(image_bgr, progress_callback)

        dl_score = float(np.clip(dl_score, 0.0, 1.0))

        # 3 seviyeli karar (tampered / suspicious / clean) ve Zero-FP Mask Gating:
        # Yalnızca kesin manipülasyon kararında ikili maske üret; şüpheli/temizde maskeyi sıfırla.
        if dl_score >= threshold:
            verdict: VerdictType = "tampered"
            is_tampered = True
            binary_mask = _postprocess_binary_mask(prob_map, threshold=0.50)
        elif dl_score >= threshold - SUSPICIOUS_MARGIN:
            verdict = "suspicious"
            is_tampered = False
            binary_mask = np.zeros((orig_h, orig_w), dtype=np.uint8)
        else:
            verdict = "clean"
            is_tampered = False
            binary_mask = np.zeros((orig_h, orig_w), dtype=np.uint8)

        # Düşük çözünürlük ve EXIF düzenleme yazılımı uyarılarını derle
        tampered_area_ratio = float(np.count_nonzero(binary_mask) / float(orig_h * orig_w))
        exif_info = dict(exif) if exif is not None else {"has_exif": False, "editing_software_detected": False}

        warnings: list[str] = []
        if min(orig_h, orig_w) < LOW_RES_WARNING_PX:
            warnings.append(
                f"Düşük çözünürlüklü görsel ({orig_w}×{orig_h}px). "
                f"{LOW_RES_WARNING_PX}px altındaki görsellerde sıkıştırma ve detay kaybı nedeniyle "
                "yanlış alarm olasılığı artabilir."
            )
        if exif_info.get("editing_software_detected"):
            warnings.append(
                exif_info.get("editing_software_note")
                or "EXIF üst verisinde düzenleme yazılımı izi tespit edildi."
            )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return ForensiVisionV5Result(
            verdict=verdict,
            verdict_label_tr=VERDICT_LABELS_TR[verdict],
            is_tampered=is_tampered,
            tampered_probability=round(dl_score, 4),
            decision_threshold=round(threshold, 4),
            sensitivity=sensitivity,
            resolution_tier=tier_key,
            resolution_tier_label_tr=str(tier_cfg["label_tr"]),
            inference_mode=mode,
            image_size=(orig_w, orig_h),
            tampered_area_ratio=round(tampered_area_ratio, 6),
            elapsed_ms=round(elapsed_ms, 1),
            binary_mask=binary_mask,
            probability_map=prob_map,
            confidence_map=conf_map,
            warnings=warnings,
            exif=exif_info,
            pass_scores=pass_scores,
        )

    def predict_bytes(
        self,
        image_bytes: bytes,
        sensitivity: SensitivityMode = "balanced",
        progress_callback: Callable[[int, int, str], None] | None = None,
    ) -> tuple[ForensiVisionV5Result, np.ndarray]:
        """Ham dosya baytlarından EXIF çıkarır, yönlendirmeyi düzeltir ve V5 analizini çalıştırır."""
        # EXIF üst verisini ve yönlendirme düzeltmeli BGR görüntüyü ham baytlardan çıkar
        exif_info = extract_exif_metadata(image_bytes=image_bytes)
        image_bgr, detected_format = decode_image_with_exif_orientation(image_bytes)
        exif_info["format"] = detected_format
        # EXIF bulgularını da içerecek şekilde V5 çıkarımını çalıştır
        result = self.predict(
            image_bgr=image_bgr,
            sensitivity=sensitivity,
            exif=exif_info,
            progress_callback=progress_callback,
        )
        return result, image_bgr
