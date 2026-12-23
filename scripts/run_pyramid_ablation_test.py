"""
ForensiVision V4 — 2 Aşamalı Akıllı Piramit vs. 5-Geçişli Baz Çıkarım Karşılaştırma (Ablation) Testi.

270 gerçek telefon fotoğrafında (`4080x3060`: 135 Temiz + 68 Copy-Move + 67 Splicing)
mevcut `Global 512 + 2x2 1024px` baz yöntemiyle yeni:
1. Örtüşmeli Merkez Karosu (`+1 Merkez Karo` -> orta dikiş körlüğünü giderme),
2. Yumuşak Hann/Gaussian Ağırlıklı Dikişsiz Harita Birleştirme,
3. Aşama 2 — En şüpheli odak noktasına `1:1` Doğal Çözünürlük Büyüteci (`512x512` sıfır küçültme)
yaklaşımlarını birebir aynı koşulda yarıştırır.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR / "src") not in sys.path:
    sys.path.insert(0, str(ROOT_DIR / "src"))
if str(ROOT_DIR / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT_DIR / "scripts"))

from forensivision.models import ForensiVisionV2Net
from run_multiscale_real_world_test import (
    _score_outputs,
    _summarize_variant,
    _to_tensors,
    smart_letterbox_to_square,
)
from run_real_world_test import (
    EvalItem,
    prepare_real_world_dataset,
    safe_imread,
)


def _make_2d_blend_window(size: int = 512, min_floor: float = 0.15) -> np.ndarray:
    """Karo kenarlarındaki dikiş izini yok eden 2B Hann/Kosinüs ağırlık penceresi."""
    w1d = np.hanning(size).astype(np.float32)
    w1d = np.maximum(w1d, min_floor)
    w2d = np.outer(w1d, w1d)
    return w2d / float(w2d.max())


def _extract_5_medium_tiles(
    img_bgr: np.ndarray,
    med_long_side: int = 1024,
    tile_size: int = 512,
) -> tuple[np.ndarray, list[tuple[np.ndarray, np.ndarray, tuple[int, int, int, int]]]]:
    """4 köşe + 1 tam merkez örtüşen 512x512 karo çıkarır."""
    h, w = img_bgr.shape[:2]
    if max(h, w) > med_long_side:
        scale = float(med_long_side) / float(max(h, w))
        mh, mw = max(64, int(round(h * scale))), max(64, int(round(w * scale)))
        med_img = cv2.resize(img_bgr, (mw, mh), interpolation=cv2.INTER_AREA)
    else:
        med_img = img_bgr
        mh, mw = h, w

    coords = [
        (0, 0),
        (max(0, mw - tile_size), 0),
        (0, max(0, mh - tile_size)),
        (max(0, mw - tile_size), max(0, mh - tile_size)),
        (max(0, (mw - tile_size) // 2), max(0, (mh - tile_size) // 2)),
    ]
    tiles = []
    for x0, y0 in coords:
        y1 = min(mh, y0 + tile_size)
        x1 = min(mw, x0 + tile_size)
        crop = med_img[y0:y1, x0:x1]
        c_sq, v_sq, _ = smart_letterbox_to_square(crop, target_size=tile_size)
        tiles.append((c_sq, v_sq, (x0, y0, x1 - x0, y1 - y0)))
    return med_img, tiles


def _px_metrics(pred_bin: np.ndarray, gt_bin: np.ndarray) -> tuple[float, float]:
    """İkili tahmin ve doğruluk maskeleri arasındaki IoU ve Dice skorlarını hesaplar."""
    tp = float((pred_bin * gt_bin).sum())
    p_s = float(pred_bin.sum())
    g_s = float(gt_bin.sum())
    union = p_s + g_s - tp
    iou = tp / (union + 1e-6)
    dice = (2.0 * tp) / (p_s + g_s + 1e-6)
    return iou, dice


def run_ablation(
    items: list[EvalItem],
    weights_path: Path,
    calibration_json: Path,
    output_json: Path,
    input_size: int = 512,
    skip_roi: bool = False,
) -> dict[str, Any]:
    """5-geçişli baz yöntem ile 6/7-geçişli piramit stratejilerini gerçek dünya kümesinde kıyaslar."""
    # Kalibrasyon eşiğini yükle ve V4 modelini başlat
    cal_data = json.loads(calibration_json.read_text(encoding="utf-8"))
    cal_th = float(cal_data.get("dl_only_threshold", 0.3037))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🧠 V4 Model yükleniyor ({device}): {weights_path}", flush=True)
    model = ForensiVisionV2Net(pretrained_backbone=False).to(device)
    state = torch.load(weights_path, map_location=device)
    if isinstance(state, dict) and "model_state" in state:
        state = state["model_state"]
    model.load_state_dict(state, strict=True)
    model.eval()

    k5 = max(1, (input_size * input_size) // 20)
    blend_win = _make_2d_blend_window(input_size, min_floor=0.15)

    records: list[dict[str, Any]] = []
    loc_stats: dict[str, dict[str, dict[str, list[float]]]] = {
        "baseline_5pass_mask": {
            "copy_move": {"iou": [], "dice": []},
            "splicing": {"iou": [], "dice": []},
        },
        "pyramid_6pass_gauss_mask": {
            "copy_move": {"iou": [], "dice": []},
            "splicing": {"iou": [], "dice": []},
        },
    }

    t0 = time.time()
    with torch.no_grad():
        for idx, it in enumerate(items):
            img = safe_imread(it.image_path, cv2.IMREAD_COLOR)
            if img is None:
                continue
            orig_h, orig_w = img.shape[:2]

            # Aşama 1: Global (512) + 4 Köşe (1024px) + 1 Merkez (1024px) = 6 geçiş tek batch
            g_sq, g_v, (gx0, gy0, gw, gh) = smart_letterbox_to_square(img, target_size=input_size)
            med_img, tiles = _extract_5_medium_tiles(img, med_long_side=1024, tile_size=input_size)
            mh, mw = med_img.shape[:2]

            x_list, v_list = [], []
            xt, vt = _to_tensors(g_sq, g_v)
            x_list.append(xt)
            v_list.append(vt)
            for c_sq, v_sq, _ in tiles:
                xt, vt = _to_tensors(c_sq, v_sq)
                x_list.append(xt)
                v_list.append(vt)

            x_b = torch.stack(x_list, dim=0).to(device)
            v_b = torch.stack(v_list, dim=0).to(device)
            out_6 = model(x_b, valid_mask=v_b)
            dl_6, prob_6, anom_6 = _score_outputs(out_6, v_b, k5)

            s_global = float(dl_6[0])
            s_2x2_max = float(np.max(dl_6[1:5]))
            s_5tiles_max = float(np.max(dl_6[1:6]))

            # Yumuşak Gaussian/Hann ağırlıklı birleştirme + eski max karşılaştırması
            old_max_prob = np.zeros((mh, mw), dtype=np.float32)
            gauss_prob_num = np.zeros((mh, mw), dtype=np.float32)
            gauss_anom_num = np.zeros((mh, mw), dtype=np.float32)
            gauss_den = np.zeros((mh, mw), dtype=np.float32)

            for t_i, (_, _, (tx0, ty0, tw, th)) in enumerate(tiles):
                p_crop = prob_6[t_i + 1][:th, :tw]
                a_crop = anom_6[t_i + 1][:th, :tw]
                w_crop = blend_win[:th, :tw]
                if t_i < 4:
                    old_max_prob[ty0 : ty0 + th, tx0 : tx0 + tw] = np.maximum(
                        old_max_prob[ty0 : ty0 + th, tx0 : tx0 + tw], p_crop
                    )
                gauss_prob_num[ty0 : ty0 + th, tx0 : tx0 + tw] += w_crop * p_crop
                gauss_anom_num[ty0 : ty0 + th, tx0 : tx0 + tw] += w_crop * a_crop
                gauss_den[ty0 : ty0 + th, tx0 : tx0 + tw] += w_crop

            gauss_prob = gauss_prob_num / np.maximum(gauss_den, 1e-6)
            gauss_anom = gauss_anom_num / np.maximum(gauss_den, 1e-6)

            # Aşama 2: 1:1 Doğal Çözünürlük Büyüteci (Gauss ile yumuşatılmış tepe noktasına odaklan)
            if skip_roi:
                s_roi_1to1 = s_5tiles_max
            else:
                smooth_anom = cv2.GaussianBlur(gauss_anom, (15, 15), 0)
                peak_idx = int(np.argmax(smooth_anom))
                py_med, px_med = divmod(peak_idx, mw)
                cy_orig = int(round((py_med + 0.5) * (orig_h / float(mh))))
                cx_orig = int(round((px_med + 0.5) * (orig_w / float(mw))))

                rx0 = int(np.clip(cx_orig - input_size // 2, 0, max(0, orig_w - input_size)))
                ry0 = int(np.clip(cy_orig - input_size // 2, 0, max(0, orig_h - input_size)))
                roi_crop = img[ry0 : min(orig_h, ry0 + input_size), rx0 : min(orig_w, rx0 + input_size)]
                r_sq, r_v, _ = smart_letterbox_to_square(roi_crop, target_size=input_size)
                xr, vr = _to_tensors(r_sq, r_v)
                out_roi = model(xr.unsqueeze(0).to(device), valid_mask=vr.unsqueeze(0).to(device))
                dl_roi, _, _ = _score_outputs(out_roi, vr.unsqueeze(0).to(device), k5)
                s_roi_1to1 = float(dl_roi[0])

            # Piksel yerelleştirme karşılaştırması
            if it.manip_type in ("copy_move", "splicing") and it.mask_path is not None:
                gt_raw = safe_imread(it.mask_path, cv2.IMREAD_GRAYSCALE)
                if gt_raw is not None:
                    g_valid = prob_6[0][gy0 : gy0 + gh, gx0 : gx0 + gw]
                    g_up = cv2.resize(g_valid, (mw, mh), interpolation=cv2.INTER_LINEAR)
                    gt_med = cv2.resize(gt_raw, (mw, mh), interpolation=cv2.INTER_NEAREST)
                    gt_bin = (gt_med > 127).astype(np.float32)

                    base_pred = ((0.40 * g_up + 0.60 * old_max_prob) >= 0.50).astype(np.float32)
                    pyr_pred = ((0.35 * g_up + 0.65 * gauss_prob) >= 0.50).astype(np.float32)

                    b_iou, b_dice = _px_metrics(base_pred, gt_bin)
                    p_iou, p_dice = _px_metrics(pyr_pred, gt_bin)
                    loc_stats["baseline_5pass_mask"][it.manip_type]["iou"].append(b_iou)
                    loc_stats["baseline_5pass_mask"][it.manip_type]["dice"].append(b_dice)
                    loc_stats["pyramid_6pass_gauss_mask"][it.manip_type]["iou"].append(p_iou)
                    loc_stats["pyramid_6pass_gauss_mask"][it.manip_type]["dice"].append(p_dice)

            records.append(
                {
                    "sample_id": it.sample_id,
                    "manip_type": it.manip_type,
                    "is_tampered": it.is_tampered,
                    "s_global": s_global,
                    "s_2x2_max": s_2x2_max,
                    "s_5tiles_max": s_5tiles_max,
                    "s_roi_1to1": s_roi_1to1,
                }
            )

            if (idx + 1) % 30 == 0 or (idx + 1) == len(items):
                print(f"   ⏳ İlerleme: {idx + 1}/{len(items)} ({time.time() - t0:.1f} sn)", flush=True)

    # Strateji skorlarını hesapla, JSON raporunu kaydet ve karşılaştırma tablosunu yazdır
    y_true = np.array([r["is_tampered"] for r in records], dtype=np.int32)
    mtypes = np.array([r["manip_type"] for r in records])
    s_g = np.array([r["s_global"] for r in records], dtype=np.float64)
    s_2x2 = np.array([r["s_2x2_max"] for r in records], dtype=np.float64)
    s_5t = np.array([r["s_5tiles_max"] for r in records], dtype=np.float64)
    s_roi = np.array([r["s_roi_1to1"] for r in records], dtype=np.float64)

    s1_center_max = np.maximum(s_g, s_5t)
    s_adaptive = np.where((s1_center_max >= 0.20) & (s1_center_max <= 0.75), 0.75 * s1_center_max + 0.25 * s_roi, s1_center_max)

    strategies = {
        "1_Baseline_5Pass_Max": np.maximum(s_g, s_2x2),
        "2_6Pass_Center_Max": s1_center_max,
        "3_6Pass_Center_Blend": 0.35 * s_g + 0.65 * s_5t,
        "4_7Pass_Pyramid_Max": np.maximum(s1_center_max, s_roi),
        "5_7Pass_Pyramid_Weighted": 0.70 * s1_center_max + 0.30 * s_roi,
        "6_7Pass_Pyramid_Adaptive": s_adaptive,
    }

    variant_reports = {k: _summarize_variant(y_true, sc, mtypes, cal_th) for k, sc in strategies.items()}
    loc_summary = {
        mode: {
            mtype: {mk: round(float(np.mean(vals)), 4) for mk, vals in md.items()}
            for mtype, md in d.items()
        }
        for mode, d in loc_stats.items()
    }

    report = {
        "elapsed_seconds": round(time.time() - t0, 2),
        "total_evaluated": len(records),
        "strategies": variant_reports,
        "localization_comparison": loc_summary,
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== KARŞILAŞTIRMA TABLOSU (@ %92 Temiz Özgüllüğü) ===", flush=True)
    print(f"{'Strateji':<28} | {'AUC':>6} | {'Temiz':>11} | {'CM':>11} | {'Montaj':>11} | {'Top.Kirli':>11} | {'F1':>6}", flush=True)
    print("-" * 98, flush=True)
    for name, vr in variant_reports.items():
        m = vr["at_92pct_clean_spec"]
        c = m["counts"]
        print(
            f"{name:<28} | {m['roc_auc']:.4f} | {c['clean_ok']:>11} | {c['copy_move_ok']:>11} | "
            f"{c['splicing_ok']:>11} | {c['total_tampered_ok']:>11} | {m['f1_score']:.4f}",
            flush=True,
        )
    print("\n=== PİKSEL YERELLEŞTİRME ===", flush=True)
    print(json.dumps(loc_summary, indent=2, ensure_ascii=False), flush=True)
    return report


def main() -> None:
    """Komut satırı argümanlarını ayrıştırır ve V4 piramit ablasyon testini başlatır."""
    parser = argparse.ArgumentParser(description="ForensiVision Çok-Ölçekli & 6-Geçişli Merkez Örtüşme Testi")
    parser.add_argument("--weights", type=Path, default=Path("models/v4_trained/forensivision_v4_best.pt"))
    parser.add_argument("--calibration", type=Path, default=Path("models/v4_trained/forensivision_v4_calibration.json"))
    parser.add_argument("--output-json", type=Path, default=Path("data/output/real_world_pyramid_ablation_v4.json"))
    parser.add_argument("--skip-roi", action="store_true")
    args = parser.parse_args()

    items, _ = prepare_real_world_dataset(Path("data/real_world_test"), seed=42, regenerate=False)
    run_ablation(
        items=items,
        weights_path=args.weights,
        calibration_json=args.calibration,
        output_json=args.output_json,
        skip_roi=args.skip_roi,
    )


if __name__ == "__main__":
    main()
