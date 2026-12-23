"""
ForensiVision v3 — Aşama 1: Sıfır-Yanlış-Alarmlı Yüksek Çözünürlüklü
Geometrik Copy-Move Doğrulayıcısı (RootSIFT + Sıkı Lowe + RANSAC Affine)
+ Çok-Ölçekli V3 (Global + 2x2 Karo) Birleşimi Test Betiği.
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
    _extract_2x2_tiles,
    _score_outputs,
    _to_tensors,
    smart_letterbox_to_square,
)
from run_real_world_test import (
    EvalItem,
    _compute_binary_metrics,
    prepare_real_world_dataset,
    safe_imread,
)


def strict_rootsift_copymove_check(img_bgr: np.ndarray) -> tuple[int, float]:
    """Çok sıkı geometrik ve uzamsal korumalara sahip RootSIFT + RANSAC Affine Copy-Move doğrulayıcısı.

    Doğal tekrarlı dokularda (yaprak, fayans, yan yana iki şişe) sıfıra yakın yanlış alarm
    üretmek için ölçek [0.55, 1.85], 2B standart sapma >= 8px ve merkez uzaklığı >= 45px şartı arar.
    """
    h, w = img_bgr.shape[:2]
    max_side = 1280
    if max(h, w) > max_side:
        sc = float(max_side) / float(max(h, w))
        work = cv2.resize(img_bgr, (int(round(w * sc)), int(round(h * sc))), interpolation=cv2.INTER_AREA)
    else:
        work = img_bgr

    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    try:
        sift = cv2.SIFT_create(nfeatures=2500, contrastThreshold=0.03, edgeThreshold=10)
        kps, descs = sift.detectAndCompute(gray, None)
    except Exception:
        return 0, 0.0

    if descs is None or kps is None or len(kps) < 12:
        return 0, 0.0

    # RootSIFT: L1 normalizasyonu -> karekök -> L2 normalizasyonu
    descs_f = descs.astype(np.float32)
    descs_f /= (descs_f.sum(axis=1, keepdims=True) + 1e-7)
    descs_f = np.sqrt(descs_f)
    descs_f /= (np.linalg.norm(descs_f, axis=1, keepdims=True) + 1e-7)

    # Uzamsal mesafe filtresi ve sıkı Lowe oran testi (0.65) ile aday eşleşmeleri seç
    matcher = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
    raw_matches = matcher.knnMatch(descs_f, descs_f, k=4)

    pts_xy = np.array([kp.pt for kp in kps], dtype=np.float32)
    seen_pairs: set[tuple[int, int]] = set()
    src_pts, dst_pts = [], []

    for m_list in raw_matches:
        if len(m_list) < 3:
            continue
        q_idx = m_list[0].queryIdx
        p_q = pts_xy[q_idx]
        distant_cands = []
        for cand in m_list:
            t_idx = cand.trainIdx
            if t_idx == q_idx:
                continue
            p_t = pts_xy[t_idx]
            if float(np.linalg.norm(p_q - p_t)) >= 35.0:
                distant_cands.append(cand)
        if len(distant_cands) >= 2 and distant_cands[0].distance < 0.65 * distant_cands[1].distance:
            t_best = distant_cands[0].trainIdx
            pair_key = (min(q_idx, t_best), max(q_idx, t_best))
            if pair_key not in seen_pairs:
                seen_pairs.add(pair_key)
                src_pts.append(p_q)
                dst_pts.append(pts_xy[t_best])

    if len(src_pts) < 8:
        return 0, 0.0

    # Aday eşleşmeler üzerinde kısmi afin RANSAC doğrulaması çalıştır
    src_arr = np.array(src_pts, dtype=np.float32)
    dst_arr = np.array(dst_pts, dtype=np.float32)
    try:
        M, inliers = cv2.estimateAffinePartial2D(
            src_arr, dst_arr, method=cv2.RANSAC, ransacReprojThreshold=3.5, maxIters=2000, confidence=0.995
        )
    except Exception:
        return 0, 0.0

    if M is None or inliers is None:
        return 0, 0.0

    inl_mask = inliers.ravel().astype(bool)
    n_in = int(inl_mask.sum())
    if n_in < 8:
        return 0, 0.0

    # Ölçek koruması
    scale = float(np.hypot(M[0, 0], M[0, 1]))
    if not (0.55 <= scale <= 1.85):
        return 0, 0.0

    # 2B uzamsal yayılım ve ayrım koruması (1B çizgi/kenar tekrarlarını eler)
    s_in = src_arr[inl_mask]
    d_in = dst_arr[inl_mask]
    if (
        float(s_in[:, 0].std()) < 8.0
        or float(s_in[:, 1].std()) < 8.0
        or float(d_in[:, 0].std()) < 8.0
        or float(d_in[:, 1].std()) < 8.0
    ):
        return 0, 0.0

    centroid_dist = float(np.linalg.norm(s_in.mean(axis=0) - d_in.mean(axis=0)))
    if centroid_dist < 45.0:
        return 0, 0.0

    geom_score = float(min(1.0, n_in / 16.0)) if n_in >= 10 else 0.0
    return n_in, geom_score


def _evaluate_with_counts(
    y_true: np.ndarray,
    y_score: np.ndarray,
    mtypes: np.ndarray,
) -> dict[str, Any]:
    """%90, %92 ve %95 temiz özgüllük hedeflerinde sınıf bazlı yakalama sayılarını ve metrikleri hesaplar."""
    au_m = mtypes == "authentic"
    cm_m = mtypes == "copy_move"
    sp_m = mtypes == "splicing"
    tp_m = y_true == 1

    results: dict[str, Any] = {}
    for target_spec in (0.90, 0.92, 0.95):
        th = float(np.quantile(y_score[au_m], target_spec)) + 1e-6
        m = _compute_binary_metrics(y_true, y_score, th)
        n_au_ok = int((y_score[au_m] < th).sum())
        n_cm_ok = int((y_score[cm_m] >= th).sum())
        n_sp_ok = int((y_score[sp_m] >= th).sum())
        n_tp_ok = int((y_score[tp_m] >= th).sum())
        m["counts"] = {
            "clean_ok": f"{n_au_ok}/{int(au_m.sum())}",
            "copy_move_ok": f"{n_cm_ok}/{int(cm_m.sum())}",
            "splicing_ok": f"{n_sp_ok}/{int(sp_m.sum())}",
            "total_tampered_ok": f"{n_tp_ok}/{int(tp_m.sum())}",
        }
        m["per_class"] = {
            "clean_specificity": round(n_au_ok / float(au_m.sum()), 4),
            "copy_move_recall": round(n_cm_ok / float(cm_m.sum()), 4),
            "splicing_recall": round(n_sp_ok / float(sp_m.sum()), 4),
        }
        results[f"target_clean_spec_{int(target_spec * 100)}"] = m
    return results


def main() -> None:
    """RootSIFT geometrik doğrulama ve 5-geçişli V3 çıkarımını birleştirerek Aşama 1 hibrit testini yürütür."""
    parser = argparse.ArgumentParser(description="ForensiVision V3 Aşama 1: RootSIFT+RANSAC + Çok-Ölçekli Test")
    parser.add_argument("--base-dir", type=Path, default=Path("data/real_world_test"))
    parser.add_argument("--weights", type=Path, default=Path("models/v3_trained/forensivision_v3_best.pt"))
    parser.add_argument("--cache-json", type=Path, default=Path("data/output/real_world_v3_stage1_cache.json"))
    parser.add_argument("--output-json", type=Path, default=Path("data/output/real_world_stage1_hybrid_report.json"))
    args = parser.parse_args()

    items, _ = prepare_real_world_dataset(args.base_dir, seed=42, regenerate=False)

    # Faz A: Sıkı Geometrik Copy-Move Doğrulayıcı (~45 sn)
    print("\n🔍 [FAZ A] Sıkı RootSIFT + RANSAC Copy-Move Doğrulayıcı çalıştırılıyor...", flush=True)
    t_a = time.time()
    geom_records: dict[str, dict[str, Any]] = {}
    for idx, it in enumerate(items):
        img = safe_imread(it.image_path, cv2.IMREAD_COLOR)
        if img is None:
            n_in, g_sc = 0, 0.0
        else:
            n_in, g_sc = strict_rootsift_copymove_check(img)
        geom_records[it.sample_id] = {"verified_inliers": n_in, "geom_score": round(g_sc, 5)}

    au_inliers = [geom_records[it.sample_id]["verified_inliers"] for it in items if it.manip_type == "authentic"]
    cm_inliers = [geom_records[it.sample_id]["verified_inliers"] for it in items if it.manip_type == "copy_move"]
    sp_inliers = [geom_records[it.sample_id]["verified_inliers"] for it in items if it.manip_type == "splicing"]
    print(f"⚡ Faz A tamamlandı ({time.time() - t_a:.1f} sn). Tek başına Geometrik Doğrulayıcı:", flush=True)
    for k_thr in (8, 10, 12):
        fp_au = sum(1 for v in au_inliers if v >= k_thr)
        tp_cm = sum(1 for v in cm_inliers if v >= k_thr)
        tp_sp = sum(1 for v in sp_inliers if v >= k_thr)
        print(
            f"   • min_inliers>={k_thr:2d} -> Temiz Yanlış Alarm: {fp_au}/{len(au_inliers)} (%{fp_au/len(au_inliers)*100:.1f}) | "
            f"Copy-Move Yakalama: {tp_cm}/{len(cm_inliers)} (%{tp_cm/len(cm_inliers)*100:.1f}) | "
            f"Splicing: {tp_sp}/{len(sp_inliers)}",
            flush=True,
        )

    # Faz B: 5-Geçişli Çok-Ölçekli V3 (Önbellekten veya CPU üzerinden)
    cached_rows: dict[str, dict[str, Any]] = {}
    if args.cache_json.is_file():
        try:
            loaded = json.loads(args.cache_json.read_text(encoding="utf-8"))
            if isinstance(loaded, list) and len(loaded) == len(items):
                cached_rows = {r["sample_id"]: r for r in loaded}
                print(f"\n📦 [FAZ B] Önbellekten {len(cached_rows)} V3 Çok-Ölçekli skoru yüklendi.", flush=True)
        except Exception:
            cached_rows = {}

    if not cached_rows:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"\n🧠 [FAZ B] 5-Geçişli Çok-Ölçekli V3 çıkarımı başlatılıyor ({device})...", flush=True)
        model = ForensiVisionV2Net(pretrained_backbone=False).to(device)
        st = torch.load(args.weights, map_location=device)
        if isinstance(st, dict) and "model_state" in st:
            st = st["model_state"]
        model.load_state_dict(st, strict=True)
        model.eval()

        input_size = 512
        k5 = max(1, (input_size * input_size) // 20)
        t_b = time.time()
        rows_to_cache = []
        with torch.no_grad():
            for idx, it in enumerate(items):
                img = safe_imread(it.image_path, cv2.IMREAD_COLOR)
                if img is None:
                    s_g, s_tm = 0.0, 0.0
                else:
                    g_sq, g_v, _ = smart_letterbox_to_square(img, target_size=input_size)
                    _, tiles = _extract_2x2_tiles(img, med_long_side=1024, tile_size=input_size)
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
                    dl_5, _, _ = _score_outputs(out_5, v_b, k5)
                    s_g = float(dl_5[0])
                    s_tm = float(np.max(dl_5[1:]))

                row = {
                    "sample_id": it.sample_id,
                    "filename": it.filename,
                    "manip_type": it.manip_type,
                    "is_tampered": it.is_tampered,
                    "s_global": round(s_g, 5),
                    "s_tile_max": round(s_tm, 5),
                    **geom_records[it.sample_id],
                }
                rows_to_cache.append(row)
                cached_rows[it.sample_id] = row
                if (idx + 1) % 30 == 0 or (idx + 1) == len(items):
                    print(f"   ⏳ İlerleme: {idx + 1}/{len(items)} ({time.time() - t_b:.1f} sn)", flush=True)

        args.cache_json.parent.mkdir(parents=True, exist_ok=True)
        args.cache_json.write_text(json.dumps(rows_to_cache, indent=2, ensure_ascii=False), encoding="utf-8")

    # Faz C: Birleşim Değerlendirmesi
    y_true = np.array([it.is_tampered for it in items], dtype=np.int32)
    mtypes = np.array([it.manip_type for it in items])
    s_g = np.array([cached_rows[it.sample_id]["s_global"] for it in items], dtype=np.float64)
    s_tm = np.array([cached_rows[it.sample_id]["s_tile_max"] for it in items], dtype=np.float64)
    g_sc = np.array([geom_records[it.sample_id]["geom_score"] for it in items], dtype=np.float64)

    s_ms = np.maximum(s_g, s_tm)
    s_hybrid = np.maximum(s_ms, g_sc)

    report = {
        "standalone_geometric_verifier": {
            f"min_inliers_{k}": {
                "clean_fp": f"{sum(1 for v in au_inliers if v >= k)}/{len(au_inliers)}",
                "copy_move_tp": f"{sum(1 for v in cm_inliers if v >= k)}/{len(cm_inliers)}",
                "splicing_tp": f"{sum(1 for v in sp_inliers if v >= k)}/{len(sp_inliers)}",
            }
            for k in (8, 10, 12)
        },
        "multiscale_v3_alone": _evaluate_with_counts(y_true, s_ms, mtypes),
        "stage1_hybrid_v3_plus_rootsift": _evaluate_with_counts(y_true, s_hybrid, mtypes),
    }

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n✅ Aşama 1 Raporu Tamamlandı:", flush=True)
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
