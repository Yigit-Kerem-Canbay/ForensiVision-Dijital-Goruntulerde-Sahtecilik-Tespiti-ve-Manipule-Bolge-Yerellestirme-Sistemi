"""
ForensiVision v3 — Çok-Ölçekli Pencereleme (Global 512 + 2x2 1024px Karolar + 1:1 Doğal ROI)
Gerçek Dünya Telefon Fotoğrafları Test Betiği (Hamle 1).

4080x3060 gibi yüksek çözünürlüklü telefon fotoğraflarını tek bir 512x512 kareye
64 kat sıkıştırmanın yarattığı bilgi kaybını gidermek için her görseli 3 ölçekte inceler:
1. Global (512x512): Tüm sahneyi tek seferde görür (uzak Copy-Move dahil).
2. Orta Çözünürlük 2x2 Örtüşen Karolar (uzun kenar 1024 -> 4 adet 512x512 pencere).
3. 1:1 Doğal Çözünürlük ROI (0x küçültme!): En şüpheli bölgeden orijinal piksellerle 512x512 kesit.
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
from run_real_world_test import (
    EvalItem,
    _compute_binary_metrics,
    prepare_real_world_dataset,
    safe_imread,
)


def smart_letterbox_to_square(
    img: np.ndarray,
    target_size: int = 512,
) -> tuple[np.ndarray, np.ndarray, tuple[int, int, int, int]]:
    """Küçük görselleri büyütmeden, büyükleri küçülterek 8-piksel hizalı gri (128) kareye yerleştirir."""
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
        return img_r, np.full((target_size, target_size), 255, dtype=np.uint8), (0, 0, target_size, target_size)

    valid_r = np.full((new_h, new_w), 255, dtype=np.uint8)
    pad_h = target_size - new_h
    pad_w = target_size - new_w
    top = ((pad_h // 2) // 8) * 8
    bottom = pad_h - top
    left = ((pad_w // 2) // 8) * 8
    right = pad_w - left

    img_sq = cv2.copyMakeBorder(img_r, top, bottom, left, right, borderType=cv2.BORDER_CONSTANT, value=(128, 128, 128))
    valid_sq = cv2.copyMakeBorder(valid_r, top, bottom, left, right, borderType=cv2.BORDER_CONSTANT, value=0)
    return img_sq, valid_sq, (left, top, new_w, new_h)


def _to_tensors(img_sq: np.ndarray, valid_sq: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    """Kare BGR görüntüyü ve geçerlilik maskesini normalize edilmiş PyTorch tensörlerine dönüştürür."""
    rgb = cv2.cvtColor(img_sq, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    x_t = torch.from_numpy(rgb).permute(2, 0, 1).contiguous()
    v_t = torch.from_numpy((valid_sq > 127).astype(np.float32)).unsqueeze(0).contiguous()
    return x_t, v_t


def _extract_2x2_tiles(
    img_bgr: np.ndarray,
    med_long_side: int = 1024,
    tile_size: int = 512,
) -> tuple[np.ndarray, list[tuple[np.ndarray, np.ndarray, tuple[int, int, int, int]]]]:
    """Görseli uzun kenar `med_long_side` olacak şekilde ölçekler ve tamamını kapsayan 4 örtüşen 512x512 karo çıkarır."""
    h, w = img_bgr.shape[:2]
    if max(h, w) > med_long_side:
        scale = float(med_long_side) / float(max(h, w))
        mh, mw = max(64, int(round(h * scale))), max(64, int(round(w * scale)))
        med_img = cv2.resize(img_bgr, (mw, mh), interpolation=cv2.INTER_AREA)
    else:
        med_img = img_bgr
        mh, mw = h, w

    ys = [0, max(0, mh - tile_size)]
    xs = [0, max(0, mw - tile_size)]
    tiles = []
    for y0 in ys:
        for x0 in xs:
            y1 = min(mh, y0 + tile_size)
            x1 = min(mw, x0 + tile_size)
            crop = med_img[y0:y1, x0:x1]
            c_sq, v_sq, _ = smart_letterbox_to_square(crop, target_size=tile_size)
            tiles.append((c_sq, v_sq, (x0, y0, x1 - x0, y1 - y0)))
    return med_img, tiles


def _score_outputs(out: Any, valid_mask: torch.Tensor, k5: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Model çıktılarından crop bazlı dl_score, prob_m ve w_anom döndürür."""
    prob_m = torch.sigmoid(out.mask_logits) * valid_mask
    conf_m = torch.sigmoid(out.confidence_logits) * valid_mask
    cls_p = torch.sigmoid(out.cls_logits).view(-1)
    w_anom = prob_m * conf_m
    top5 = torch.topk(w_anom.view(w_anom.shape[0], -1), k=k5, dim=1)[0].mean(dim=1)
    dl_sc = (0.55 * cls_p + 0.45 * top5).cpu().numpy()
    return dl_sc, prob_m.squeeze(1).cpu().numpy(), w_anom.squeeze(1).cpu().numpy()


def _summarize_variant(
    y_true: np.ndarray,
    y_score: np.ndarray,
    mtypes: np.ndarray,
    cal_th: float,
) -> dict[str, Any]:
    """Kalibre edilmiş ve %90/%92/%95 temiz özgüllük eşiklerinde sınıf bazlı metrikleri özetler."""
    au_m = mtypes == "authentic"
    cm_m = mtypes == "copy_move"
    sp_m = mtypes == "splicing"

    def _at(th: float) -> dict[str, Any]:
        m = _compute_binary_metrics(y_true, y_score, th)
        n_au_ok = int((y_score[au_m] < th).sum())
        n_cm_ok = int((y_score[cm_m] >= th).sum())
        n_sp_ok = int((y_score[sp_m] >= th).sum())
        n_tp_ok = int((y_score[y_true == 1] >= th).sum())
        m["counts"] = {
            "clean_ok": f"{n_au_ok}/{int(au_m.sum())}",
            "copy_move_ok": f"{n_cm_ok}/{int(cm_m.sum())}",
            "splicing_ok": f"{n_sp_ok}/{int(sp_m.sum())}",
            "total_tampered_ok": f"{n_tp_ok}/{int((y_true == 1).sum())}",
        }
        m["per_class"] = {
            "clean_specificity": round(n_au_ok / float(au_m.sum()), 4),
            "copy_move_recall": round(n_cm_ok / float(cm_m.sum()), 4),
            "splicing_recall": round(n_sp_ok / float(sp_m.sum()), 4),
        }
        return m

    th_90 = float(np.quantile(y_score[au_m], 0.90)) + 1e-6
    th_92 = float(np.quantile(y_score[au_m], 0.92)) + 1e-6
    th_95 = float(np.quantile(y_score[au_m], 0.95)) + 1e-6
    return {
        f"at_calibrated_threshold_{cal_th}": _at(cal_th),
        "at_90pct_clean_spec": _at(th_90),
        "at_92pct_clean_spec": _at(th_92),
        "at_95pct_clean_spec": _at(th_95),
    }


def run_multiscale_evaluation(
    items: list[EvalItem],
    weights_path: Path,
    calibration_json: Path,
    output_json: Path,
    input_size: int = 512,
    skip_native_roi: bool = False,
) -> dict[str, Any]:
    """Gerçek dünya test kümesi üzerinde 3 ölçekli (Global + 2x2 Karo + 1:1 ROI) değerlendirmeyi çalıştırır."""
    # Kalibrasyon eşiğini oku ve V3 model ağırlıklarını yükle
    cal_data = json.loads(calibration_json.read_text(encoding="utf-8"))
    cal_th = float(cal_data.get("dl_only_threshold", 0.3562))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🧠 V3 Model yükleniyor ({device}): {weights_path}", flush=True)
    model = ForensiVisionV2Net(pretrained_backbone=False).to(device)
    state = torch.load(weights_path, map_location=device)
    if isinstance(state, dict) and "model_state" in state:
        state = state["model_state"]
    model.load_state_dict(state, strict=True)
    model.eval()

    k5 = max(1, (input_size * input_size) // 20)
    records: list[dict[str, Any]] = []
    px_stats: dict[str, dict[str, list[float]]] = {
        "copy_move": {"iou": [], "dice": [], "precision": [], "recall": []},
        "splicing": {"iou": [], "dice": [], "precision": [], "recall": []},
    }

    t0 = time.time()
    with torch.no_grad():
        for idx, it in enumerate(items):
            img = safe_imread(it.image_path, cv2.IMREAD_COLOR)
            if img is None:
                continue
            orig_h, orig_w = img.shape[:2]

            # 1. Global (512x512) + 2. Orta Çözünürlük 2x2 Karo (1024px)
            g_sq, g_v, (gx0, gy0, gw, gh) = smart_letterbox_to_square(img, target_size=input_size)
            med_img, tiles = _extract_2x2_tiles(img, med_long_side=1024, tile_size=input_size)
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
            out_5 = model(x_b, valid_mask=v_b)
            dl_5, prob_5, anom_5 = _score_outputs(out_5, v_b, k5)

            s_global = float(dl_5[0])
            tile_scores = dl_5[1:]
            s_tile_max = float(np.max(tile_scores))
            s_tile_top2 = float(np.mean(np.sort(tile_scores)[-2:]))

            # 4 karoyu 1024px tuvalinde birleştir -> en şüpheli noktayı bul
            stitched_anom = np.zeros((mh, mw), dtype=np.float32)
            stitched_prob = np.zeros((mh, mw), dtype=np.float32)
            for t_i, (_, _, (tx0, ty0, tw, th)) in enumerate(tiles):
                # Karo sol-üstten başlar (smart_letterbox sadece <512 ise padding ekler)
                p_crop = prob_5[t_i + 1][:th, :tw]
                a_crop = anom_5[t_i + 1][:th, :tw]
                stitched_prob[ty0 : ty0 + th, tx0 : tx0 + tw] = np.maximum(
                    stitched_prob[ty0 : ty0 + th, tx0 : tx0 + tw], p_crop
                )
                stitched_anom[ty0 : ty0 + th, tx0 : tx0 + tw] = np.maximum(
                    stitched_anom[ty0 : ty0 + th, tx0 : tx0 + tw], a_crop
                )

            # 3. 1:1 Doğal Çözünürlük ROI (0x küçültme!)
            if skip_native_roi:
                s_native_roi = s_tile_max
            else:
                peak_idx = int(np.argmax(stitched_anom))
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
                s_native_roi = float(dl_roi[0])

            # Piksel yerelleştirme (Global %40 + 2x2 Karo %60 birleşimi, med boyutta)
            if it.manip_type in ("copy_move", "splicing") and it.mask_path is not None:
                gt_raw = safe_imread(it.mask_path, cv2.IMREAD_GRAYSCALE)
                if gt_raw is not None:
                    g_valid = prob_5[0][gy0 : gy0 + gh, gx0 : gx0 + gw]
                    g_up = cv2.resize(g_valid, (mw, mh), interpolation=cv2.INTER_LINEAR)
                    comb_prob = 0.40 * g_up + 0.60 * stitched_prob
                    pred_bin = (comb_prob >= 0.50).astype(np.float32)

                    gt_med = cv2.resize(gt_raw, (mw, mh), interpolation=cv2.INTER_NEAREST)
                    gt_bin = (gt_med > 127).astype(np.float32)

                    tp_v = float((pred_bin * gt_bin).sum())
                    p_v = float(pred_bin.sum())
                    g_v_sum = float(gt_bin.sum())
                    union_v = p_v + g_v_sum - tp_v
                    px_stats[it.manip_type]["iou"].append(tp_v / (union_v + 1e-6))
                    px_stats[it.manip_type]["dice"].append((2.0 * tp_v) / (p_v + g_v_sum + 1e-6))
                    px_stats[it.manip_type]["precision"].append(tp_v / (p_v + 1e-6) if p_v > 0 else 0.0)
                    px_stats[it.manip_type]["recall"].append(tp_v / (g_v_sum + 1e-6) if g_v_sum > 0 else 0.0)

            records.append(
                {
                    "sample_id": it.sample_id,
                    "filename": it.filename,
                    "manip_type": it.manip_type,
                    "is_tampered": it.is_tampered,
                    "s_global": round(s_global, 5),
                    "s_tile_max": round(s_tile_max, 5),
                    "s_tile_top2": round(s_tile_top2, 5),
                    "s_native_roi": round(s_native_roi, 5),
                }
            )

            if (idx + 1) % 30 == 0 or (idx + 1) == len(items):
                print(f"   ⏳ İlerleme: {idx + 1}/{len(items)} ({time.time() - t0:.1f} sn)", flush=True)

    # Ölçek birleştirme varyantlarını değerlendir ve sonuç raporunu JSON olarak kaydet
    y_true = np.array([r["is_tampered"] for r in records], dtype=np.int32)
    mtypes = np.array([r["manip_type"] for r in records])
    s_g = np.array([r["s_global"] for r in records], dtype=np.float64)
    s_tm = np.array([r["s_tile_max"] for r in records], dtype=np.float64)
    s_roi = np.array([r["s_native_roi"] for r in records], dtype=np.float64)

    variants = {
        "1_global_only": _summarize_variant(y_true, s_g, mtypes, cal_th),
        "2_multiscale_weighted_global_plus_2x2": _summarize_variant(y_true, 0.45 * s_g + 0.55 * s_tm, mtypes, cal_th),
        "3_multiscale_max_global_or_2x2": _summarize_variant(y_true, np.maximum(s_g, s_tm), mtypes, cal_th),
        "4_full_3scale_global_2x2_native_roi": _summarize_variant(
            y_true, 0.35 * s_g + 0.40 * s_tm + 0.25 * s_roi, mtypes, cal_th
        ),
    }

    report = {
        "dataset_summary": {
            "total_evaluated": len(records),
            "authentic_count": int((mtypes == "authentic").sum()),
            "copy_move_count": int((mtypes == "copy_move").sum()),
            "splicing_count": int((mtypes == "splicing").sum()),
            "elapsed_seconds": round(time.time() - t0, 2),
        },
        "fusion_variants": variants,
        "pixel_localization_multiscale": {
            "copy_move": {k: round(float(np.mean(v)), 4) for k, v in px_stats["copy_move"].items()},
            "splicing": {k: round(float(np.mean(v)), 4) for k, v in px_stats["splicing"].items()},
        },
    }

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main() -> None:
    """Komut satırı argümanlarını ayrıştırır ve çok-ölçekli gerçek dünya değerlendirmesini başlatır."""
    parser = argparse.ArgumentParser(description="ForensiVision V3 Çok-Ölçekli Gerçek Dünya Testi")
    parser.add_argument("--base-dir", type=Path, default=Path("data/real_world_test"))
    parser.add_argument("--weights", type=Path, default=Path("models/v3_trained/forensivision_v3_best.pt"))
    parser.add_argument("--calibration", type=Path, default=Path("models/v3_trained/forensivision_v3_calibration.json"))
    parser.add_argument("--output-json", type=Path, default=Path("data/output/real_world_multiscale_v3_report.json"))
    parser.add_argument("--skip-native-roi", action="store_true")
    args = parser.parse_args()

    items, _ = prepare_real_world_dataset(args.base_dir, seed=42, regenerate=False)
    report = run_multiscale_evaluation(
        items=items,
        weights_path=args.weights,
        calibration_json=args.calibration,
        output_json=args.output_json,
        skip_native_roi=args.skip_native_roi,
    )
    print("\n✅ Çok-Ölçekli Değerlendirme Tamamlandı! Özet:", flush=True)
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
