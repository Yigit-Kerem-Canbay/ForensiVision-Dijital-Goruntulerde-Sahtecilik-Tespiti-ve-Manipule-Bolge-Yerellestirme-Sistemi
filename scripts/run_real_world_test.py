"""
ForensiVision v2 — Gerçek Dünya Telefon Fotoğrafları Manipülasyon Üretimi ve Değerlendirme Motoru.

Kullanıcının `data/real_world_test/raw_clean/` klasöründeki dokunulmamış gerçek telefon
fotoğraflarını kullanarak:
1. Orijinal fotoğraflara dokunmadan dengeli Copy-Move (68) ve Splicing (67) manipülasyonları
   ile doğruluk maskelerini üretir.
2. Eğitilmiş Saf Derin Öğrenme modelini (`models/v2_trained/forensivision_v2_best.pt`)
   kalibre edilmiş eşik (`dl_only_threshold = 0.4227`) ve yatay çevirme TTA ile çalıştırır.
3. Görüntü seviyesi ve piksel seviyesi (valid_mask içi) tüm adli metrikleri hesaplar ve
   `data/output/real_world_test_report.json` dosyasına kaydeder.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR / "src") not in sys.path:
    sys.path.insert(0, str(ROOT_DIR / "src"))

from forensivision.datasets.degradation import SyntheticCopyMoveGenerator
from forensivision.models import ForensiVisionV2Net


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


@dataclass(frozen=True)
class EvalItem:
    """Değerlendirme kümesindeki tek bir görsel örneği."""

    sample_id: str
    filename: str
    image_path: Path
    mask_path: Path | None
    is_tampered: int
    manip_type: str  # 'authentic' | 'copy_move' | 'splicing'


def safe_imread(path: Path, flags: int = cv2.IMREAD_COLOR) -> np.ndarray | None:
    """Türkçe karakter içeren Windows yollarında güvenli görüntü okuma."""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        if data.size == 0:
            return None
        return cv2.imdecode(data, flags)
    except Exception:
        return None


def safe_imwrite(path: Path, img: np.ndarray, params: list[int] | None = None) -> bool:
    """Türkçe karakter içeren Windows yollarında güvenli görüntü yazma."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        ext = path.suffix.lower() or ".jpg"
        ok, buf = cv2.imencode(ext, img, params or [])
        if not ok:
            return False
        buf.tofile(str(path))
        return True
    except Exception:
        return False


def letterbox_to_square(
    img: np.ndarray,
    mask: np.ndarray,
    target_size: int = 512,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """8x8 JPEG/DCT blok ızgarasına hizalı sabit gri (128) letterbox boyutlandırma."""
    h, w = img.shape[:2]
    if h == target_size and w == target_size:
        valid_full = np.full((target_size, target_size), 255, dtype=np.uint8)
        return img, mask, valid_full

    scale = float(target_size) / float(max(h, w))
    new_w = max(8, min(target_size, int(round(w * scale))))
    new_h = max(8, min(target_size, int(round(h * scale))))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR

    img_r = cv2.resize(img, (new_w, new_h), interpolation=interp)
    mask_r = cv2.resize(mask, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
    valid_r = np.full((new_h, new_w), 255, dtype=np.uint8)

    pad_h = target_size - new_h
    pad_w = target_size - new_w
    top = ((pad_h // 2) // 8) * 8
    bottom = pad_h - top
    left = ((pad_w // 2) // 8) * 8
    right = pad_w - left

    img_sq = cv2.copyMakeBorder(img_r, top, bottom, left, right, borderType=cv2.BORDER_CONSTANT, value=(128, 128, 128))
    mask_sq = cv2.copyMakeBorder(mask_r, top, bottom, left, right, borderType=cv2.BORDER_CONSTANT, value=0)
    valid_sq = cv2.copyMakeBorder(valid_r, top, bottom, left, right, borderType=cv2.BORDER_CONSTANT, value=0)
    return img_sq, mask_sq, valid_sq


def _create_irregular_polygon_mask(h: int, w: int, rng: random.Random) -> np.ndarray:
    """7-12 köşeli organik düzensiz çokgen maske üretir."""
    mask = np.zeros((h, w), dtype=np.uint8)
    cx, cy = w // 2, h // 2
    base_r = min(h, w) * 0.40
    num_pts = rng.randint(7, 12)
    pts = []
    for i in range(num_pts):
        angle = (2.0 * np.pi * i) / num_pts + rng.uniform(-0.18, 0.18)
        radius = base_r * rng.uniform(0.70, 1.05)
        px = int(np.clip(cx + radius * np.cos(angle), 2, w - 3))
        py = int(np.clip(cy + radius * np.sin(angle), 2, h - 3))
        pts.append([px, py])
    cv2.fillPoly(mask, np.array([pts], dtype=np.int32), 255)
    return mask


def _pick_textured_patch(donor_bgr: np.ndarray, patch_h: int, patch_w: int, rng: random.Random) -> tuple[int, int]:
    """Verici görselden yüksek gradyan enerjili (dokulu) bir yama konumu seçer."""
    dh, dw = donor_bgr.shape[:2]
    gray = cv2.cvtColor(donor_bgr, cv2.COLOR_BGR2GRAY)
    best_x, best_y = rng.randint(4, max(4, dw - patch_w - 4)), rng.randint(4, max(4, dh - patch_h - 4))
    best_score = -1.0

    for _ in range(12):
        cx = rng.randint(4, max(4, dw - patch_w - 4))
        cy = rng.randint(4, max(4, dh - patch_h - 4))
        roi = gray[cy : cy + patch_h, cx : cx + patch_w]
        small = cv2.resize(roi, (min(128, patch_w), min(128, patch_h)), interpolation=cv2.INTER_AREA)
        gx = cv2.Sobel(small, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(small, cv2.CV_32F, 0, 1, ksize=3)
        score = float(np.mean(np.abs(gx) + np.abs(gy)))
        if score > best_score:
            best_score = score
            best_x, best_y = cx, cy
    return best_x, best_y


def _generate_splicing_sample(
    target_bgr: np.ndarray,
    donor_bgr: np.ndarray,
    rng: random.Random,
) -> tuple[np.ndarray, np.ndarray]:
    """Farklı bir sahneden dokulu nesne yaması alıp kısmi renk uyumu + yumuşak kenarla hedefe monte eder."""
    th, tw = target_bgr.shape[:2]
    dh, dw = donor_bgr.shape[:2]

    area_ratio = rng.uniform(0.02, 0.12)
    patch_side = int(round(np.sqrt(th * tw * area_ratio)))
    patch_w = int(np.clip(patch_side * rng.uniform(0.80, 1.25), 64, min(tw, dw) // 2 - 8))
    patch_h = int(np.clip(patch_side * rng.uniform(0.80, 1.25), 64, min(th, dh) // 2 - 8))

    dx, dy = _pick_textured_patch(donor_bgr, patch_h, patch_w, rng)
    src_patch = donor_bgr[dy : dy + patch_h, dx : dx + patch_w].copy()
    poly_mask = _create_irregular_polygon_mask(patch_h, patch_w, rng)

    angle = rng.uniform(-20.0, 20.0)
    scale = rng.uniform(0.85, 1.15)
    if rng.random() < 0.25:
        src_patch = cv2.flip(src_patch, 1)
        poly_mask = cv2.flip(poly_mask, 1)

    rot_mat = cv2.getRotationMatrix2D((patch_w / 2.0, patch_h / 2.0), angle, scale)
    warped_patch = cv2.warpAffine(
        src_patch, rot_mat, (patch_w, patch_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
    )
    warped_mask = cv2.warpAffine(
        poly_mask, rot_mat, (patch_w, patch_h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0
    )

    tx = rng.randint(4, max(4, tw - patch_w - 4))
    ty = rng.randint(4, max(4, th - patch_h - 4))
    target_roi = target_bgr[ty : ty + patch_h, tx : tx + patch_w].astype(np.float32)

    # Kısmi renk/parlaklık aktarımı (0.35 oranında hedef ROI istatistiğine yaklaştır)
    wp_f = warped_patch.astype(np.float32)
    fg_bool = warped_mask > 127
    if int(fg_bool.sum()) > 32:
        src_mean = wp_f[fg_bool].mean(axis=0)
        src_std = wp_f[fg_bool].std(axis=0) + 1e-4
        tgt_mean = target_roi.mean(axis=(0, 1))
        tgt_std = target_roi.std(axis=(0, 1)) + 1e-4
        adapted = ((wp_f - src_mean) / src_std) * tgt_std + tgt_mean
        wp_f = np.clip(0.65 * wp_f + 0.35 * adapted, 0.0, 255.0)

    # Çözünürlüğe göre ölçeklenmiş Gaussian alpha feathering
    k_raw = max(5, int(round(max(th, tw) / 220.0)))
    feather_k = k_raw if (k_raw % 2 == 1) else (k_raw + 1)
    feather_k = int(np.clip(feather_k, 5, 25))
    alpha = cv2.GaussianBlur(warped_mask.astype(np.float32) / 255.0, (feather_k, feather_k), 0)
    alpha_3c = alpha[:, :, None]

    forged = target_bgr.copy()
    blended = wp_f * alpha_3c + target_roi * (1.0 - alpha_3c)
    forged[ty : ty + patch_h, tx : tx + patch_w] = np.clip(blended, 0, 255).astype(np.uint8)

    full_mask = np.zeros((th, tw), dtype=np.uint8)
    full_mask[ty : ty + patch_h, tx : tx + patch_w] = ((warped_mask > 127).astype(np.uint8) * 255)
    return forged, full_mask


def _date_prefix(path: Path) -> str:
    """Dosya adından tarih önekini (farklı gün kontrolü için) çıkarır."""
    stem = path.name
    return stem.split("_")[0] if "_" in stem else stem[:8]


def prepare_real_world_dataset(
    base_dir: Path,
    seed: int = 42,
    regenerate: bool = False,
) -> tuple[list[EvalItem], int]:
    """135 temiz fotoğraftan 68 Copy-Move ve 67 Splicing örneği üretir; temizleri kesinlikle ayrı tutar."""
    raw_clean_dir = base_dir / "raw_clean"
    cm_dir = base_dir / "manipulated" / "copy_move"
    sp_dir = base_dir / "manipulated" / "splicing"
    cm_mask_dir = base_dir / "masks" / "copy_move"
    sp_mask_dir = base_dir / "masks" / "splicing"

    for d in (cm_dir, sp_dir, cm_mask_dir, sp_mask_dir):
        d.mkdir(parents=True, exist_ok=True)

    clean_paths = sorted([p for p in raw_clean_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS])
    if not clean_paths:
        raise FileNotFoundError(f"Temiz fotoğraf bulunamadı: {raw_clean_dir}")

    rng = random.Random(seed)
    shuffled = list(clean_paths)
    rng.shuffle(shuffled)

    n_cm = (len(shuffled) + 1) // 2  # 135 -> 68 Copy-Move, 67 Splicing
    cm_sources = shuffled[:n_cm]
    sp_targets = shuffled[n_cm:]

    cm_gen = SyntheticCopyMoveGenerator(seed=seed)
    items: list[EvalItem] = []
    read_failures = 0

    for p in clean_paths:
        items.append(
            EvalItem(
                sample_id=f"clean_{p.stem}",
                filename=p.name,
                image_path=p,
                mask_path=None,
                is_tampered=0,
                manip_type="authentic",
            )
        )

    print(f"🛠️ Copy-Move üretiliyor ({len(cm_sources)} görsel)...", flush=True)
    for idx, src_p in enumerate(cm_sources):
        out_img_p = cm_dir / f"cm_{src_p.stem}.jpg"
        out_msk_p = cm_mask_dir / f"cm_{src_p.stem}.png"
        if regenerate or not (out_img_p.exists() and out_msk_p.exists()):
            img = safe_imread(src_p, cv2.IMREAD_COLOR)
            if img is None:
                read_failures += 1
                continue
            sample = cm_gen.generate(img, min_area_ratio=0.02, max_area_ratio=0.10)
            q = rng.randint(88, 95)
            safe_imwrite(out_img_p, sample.forged_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), q])
            safe_imwrite(out_msk_p, sample.combined_mask)
        items.append(
            EvalItem(
                sample_id=f"cm_{src_p.stem}",
                filename=out_img_p.name,
                image_path=out_img_p,
                mask_path=out_msk_p,
                is_tampered=1,
                manip_type="copy_move",
            )
        )
        if (idx + 1) % 25 == 0:
            print(f"   Copy-Move ilerleme: {idx + 1}/{len(cm_sources)}", flush=True)

    print(f"🛠️ Splicing (Montaj) üretiliyor ({len(sp_targets)} görsel)...", flush=True)
    for idx, tgt_p in enumerate(sp_targets):
        out_img_p = sp_dir / f"sp_{tgt_p.stem}.jpg"
        out_msk_p = sp_mask_dir / f"sp_{tgt_p.stem}.png"
        if regenerate or not (out_img_p.exists() and out_msk_p.exists()):
            tgt_img = safe_imread(tgt_p, cv2.IMREAD_COLOR)
            if tgt_img is None:
                read_failures += 1
                continue
            tgt_pref = _date_prefix(tgt_p)
            diff_day_cands = [p for p in clean_paths if p != tgt_p and _date_prefix(p) != tgt_pref]
            donor_pool = diff_day_cands if diff_day_cands else [p for p in clean_paths if p != tgt_p]
            donor_p = rng.choice(donor_pool)
            donor_img = safe_imread(donor_p, cv2.IMREAD_COLOR)
            if donor_img is None:
                read_failures += 1
                continue
            forged_bgr, gt_mask = _generate_splicing_sample(tgt_img, donor_img, rng)
            q = rng.randint(88, 95)
            safe_imwrite(out_img_p, forged_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), q])
            safe_imwrite(out_msk_p, gt_mask)
        items.append(
            EvalItem(
                sample_id=f"sp_{tgt_p.stem}",
                filename=out_img_p.name,
                image_path=out_img_p,
                mask_path=out_msk_p,
                is_tampered=1,
                manip_type="splicing",
            )
        )
        if (idx + 1) % 25 == 0:
            print(f"   Splicing ilerleme: {idx + 1}/{len(sp_targets)}", flush=True)

    return items, read_failures


def _compute_binary_metrics(y_true: np.ndarray, y_score: np.ndarray, threshold: float) -> dict[str, Any]:
    """Belirli bir karar eşiği için ikili sınıflandırma metriklerini ve karmaşıklık matrisini hesaplar."""
    y_pred = (y_score >= threshold).astype(np.int32)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    fpr = float(fp / (tn + fp)) if (tn + fp) > 0 else 0.0
    return {
        "threshold": round(float(threshold), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "specificity_clean": round(spec, 4),
        "false_positive_rate_clean": round(fpr, 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_score)), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def run_evaluation(
    items: list[EvalItem],
    weights_path: Path,
    calibration_json: Path,
    output_json: Path,
    batch_size: int = 4,
    input_size: int = 512,
) -> dict[str, Any]:
    """Hazırlanan 270 görsel üzerinde Saf DL + TTA çıkarımı yapar ve tüm metrikleri raporlar."""
    cal_data = json.loads(calibration_json.read_text(encoding="utf-8"))
    dl_threshold = float(cal_data.get("dl_only_threshold", 0.4227))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🧠 Model yükleniyor ({device}): {weights_path}", flush=True)
    model = ForensiVisionV2Net(pretrained_backbone=False).to(device)
    state = torch.load(weights_path, map_location=device)
    if isinstance(state, dict) and "model_state" in state:
        state = state["model_state"]
    model.load_state_dict(state, strict=True)
    model.eval()

    records: list[dict[str, Any]] = []
    px_stats: dict[str, dict[str, list[float]]] = {
        "copy_move": {"iou": [], "dice": [], "precision": [], "recall": []},
        "splicing": {"iou": [], "dice": [], "precision": [], "recall": []},
        "authentic": {"raw_pos_ratio": []},
    }
    k5 = max(1, (input_size * input_size) // 20)
    t_inf0 = time.time()

    with torch.no_grad():
        for start in range(0, len(items), batch_size):
            batch_items = items[start : start + batch_size]
            x_list, m_list, v_list, valid_items = [], [], [], []

            for it in batch_items:
                img = safe_imread(it.image_path, cv2.IMREAD_COLOR)
                if img is None:
                    continue
                if it.is_tampered == 1 and it.mask_path is not None:
                    msk = safe_imread(it.mask_path, cv2.IMREAD_GRAYSCALE)
                    if msk is None:
                        msk = np.zeros(img.shape[:2], dtype=np.uint8)
                    elif msk.shape[:2] != img.shape[:2]:
                        msk = cv2.resize(msk, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
                else:
                    msk = np.zeros(img.shape[:2], dtype=np.uint8)

                img_sq, msk_sq, val_sq = letterbox_to_square(img, msk, target_size=input_size)
                rgb = cv2.cvtColor(img_sq, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
                x_list.append(torch.from_numpy(rgb).permute(2, 0, 1))
                m_list.append(torch.from_numpy((msk_sq > 127).astype(np.float32)).unsqueeze(0))
                v_list.append(torch.from_numpy((val_sq > 127).astype(np.float32)).unsqueeze(0))
                valid_items.append(it)

            if not valid_items:
                continue

            x_b = torch.stack(x_list, dim=0).to(device)
            m_b = torch.stack(m_list, dim=0).to(device)
            v_b = torch.stack(v_list, dim=0).to(device)

            out = model(x_b, valid_mask=v_b)
            out_flip = model(torch.flip(x_b, dims=[3]), valid_mask=torch.flip(v_b, dims=[3]))

            prob_m = 0.5 * (torch.sigmoid(out.mask_logits) + torch.flip(torch.sigmoid(out_flip.mask_logits), dims=[3])) * v_b
            conf_m = 0.5 * (torch.sigmoid(out.confidence_logits) + torch.flip(torch.sigmoid(out_flip.confidence_logits), dims=[3])) * v_b
            cls_p_tta = 0.5 * (torch.sigmoid(out.cls_logits).view(-1) + torch.sigmoid(out_flip.cls_logits).view(-1))

            w_anom = prob_m * conf_m
            top5 = torch.topk(w_anom.view(x_b.shape[0], -1), k=k5, dim=1)[0].mean(dim=1)
            dl_scores = (0.55 * cls_p_tta + 0.45 * top5).cpu().numpy()

            pred_bin = (prob_m >= 0.5).float() * v_b
            gt_bin = m_b * v_b

            tp_px = (pred_bin * gt_bin).sum(dim=(1, 2, 3)).cpu().numpy()
            pred_sum = pred_bin.sum(dim=(1, 2, 3)).cpu().numpy()
            gt_sum = gt_bin.sum(dim=(1, 2, 3)).cpu().numpy()
            valid_sum = v_b.sum(dim=(1, 2, 3)).cpu().numpy()

            for i, it in enumerate(valid_items):
                sc = float(dl_scores[i])
                records.append(
                    {
                        "sample_id": it.sample_id,
                        "filename": it.filename,
                        "manip_type": it.manip_type,
                        "is_tampered": it.is_tampered,
                        "dl_score": round(sc, 5),
                        "cls_tta": round(float(cls_p_tta[i].cpu()), 5),
                        "top5_anom": round(float(top5[i].cpu()), 5),
                        "pred_calibrated": int(sc >= dl_threshold),
                        "pred_default_050": int(sc >= 0.50),
                    }
                )
                if it.manip_type in ("copy_move", "splicing"):
                    tp_v = float(tp_px[i])
                    p_v = float(pred_sum[i])
                    g_v = float(gt_sum[i])
                    union_v = p_v + g_v - tp_v
                    px_stats[it.manip_type]["iou"].append(tp_v / (union_v + 1e-6))
                    px_stats[it.manip_type]["dice"].append((2.0 * tp_v) / (p_v + g_v + 1e-6))
                    px_stats[it.manip_type]["precision"].append(tp_v / (p_v + 1e-6) if p_v > 0 else 0.0)
                    px_stats[it.manip_type]["recall"].append(tp_v / (g_v + 1e-6) if g_v > 0 else 0.0)
                else:
                    px_stats["authentic"]["raw_pos_ratio"].append(float(pred_sum[i] / max(valid_sum[i], 1.0)))

            done = min(start + batch_size, len(items))
            if done % 40 == 0 or done == len(items):
                print(f"   Çıkarım ilerleme: {done}/{len(items)} ({time.time() - t_inf0:.1f} sn)", flush=True)

    y_true = np.array([r["is_tampered"] for r in records], dtype=np.int32)
    y_score = np.array([r["dl_score"] for r in records], dtype=np.float64)
    mtypes = np.array([r["manip_type"] for r in records])

    cal_metrics = _compute_binary_metrics(y_true, y_score, dl_threshold)
    def_metrics = _compute_binary_metrics(y_true, y_score, 0.50)

    def _per_class_recall(th: float) -> dict[str, float]:
        cm_m = mtypes == "copy_move"
        sp_m = mtypes == "splicing"
        au_m = mtypes == "authentic"
        return {
            "clean_specificity": round(float((y_score[au_m] < th).mean()), 4),
            "copy_move_recall": round(float((y_score[cm_m] >= th).mean()), 4),
            "splicing_recall": round(float((y_score[sp_m] >= th).mean()), 4),
        }

    pixel_localization = {
        "copy_move": {k: round(float(np.mean(v)), 4) for k, v in px_stats["copy_move"].items()},
        "splicing": {k: round(float(np.mean(v)), 4) for k, v in px_stats["splicing"].items()},
        "clean_raw_positive_pixel_ratio": round(float(np.mean(px_stats["authentic"]["raw_pos_ratio"])), 5),
    }

    clean_recs = sorted([r for r in records if r["is_tampered"] == 0], key=lambda x: x["dl_score"], reverse=True)
    tamp_recs = sorted([r for r in records if r["is_tampered"] == 1], key=lambda x: x["dl_score"])

    report = {
        "dataset_summary": {
            "total_evaluated": len(records),
            "authentic_count": int((mtypes == "authentic").sum()),
            "copy_move_count": int((mtypes == "copy_move").sum()),
            "splicing_count": int((mtypes == "splicing").sum()),
            "inference_seconds": round(time.time() - t_inf0, 2),
        },
        "calibrated_threshold_0_4227": {**cal_metrics, "per_class": _per_class_recall(dl_threshold)},
        "default_threshold_0_50": {**def_metrics, "per_class": _per_class_recall(0.50)},
        "pixel_localization": pixel_localization,
        "hardest_clean_top5": clean_recs[:5],
        "missed_tampered_top5": tamp_recs[:5],
    }

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main() -> None:
    """Komut satırı argümanlarını okur, gerçek dünya test kümesini hazırlar ve değerlendirmeyi çalıştırır."""
    parser = argparse.ArgumentParser(description="ForensiVision V2 Gerçek Dünya Telefon Fotoğrafları Değerlendirmesi")
    parser.add_argument("--base-dir", type=Path, default=Path("data/real_world_test"))
    parser.add_argument("--weights", type=Path, default=Path("models/v2_trained/forensivision_v2_best.pt"))
    parser.add_argument("--calibration", type=Path, default=Path("models/v2_trained/forensivision_v2_calibration.json"))
    parser.add_argument("--output-json", type=Path, default=Path("data/output/real_world_test_report.json"))
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--regenerate", action="store_true")
    args = parser.parse_args()

    items, read_failures = prepare_real_world_dataset(args.base_dir, seed=42, regenerate=args.regenerate)
    if read_failures > 0:
        print(f"⚠️ Okunamayan dosya sayısı: {read_failures}", flush=True)

    report = run_evaluation(
        items=items,
        weights_path=args.weights,
        calibration_json=args.calibration,
        output_json=args.output_json,
        batch_size=args.batch_size,
    )
    print("\n✅ Değerlendirme tamamlandı! Özet:", flush=True)
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
