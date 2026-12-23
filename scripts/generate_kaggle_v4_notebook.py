"""
ForensiVision v4 — Sınıflandırma-Öncelikli (Focal + Pairwise AUC Kaybı),
Çok-Ölçekli Kırpma Hizalı (Global + 1024px + 1:1) ve Genişletilmiş Kanal Dayanıklılıklı
Kaggle Eğitim Motoru Üreticisi.

Bu betik çalıştırıldığında `notebooks/forensivision_v4_kaggle_training.ipynb` dosyasını üretir.
Eğitim, `forensivision_v3_best.pt` ağırlıklarından `strict=True` ile Warm-Start alır;
V3'ün CASIA (%95.1 AUC) ve DEFACTO (%93.5 AUC) bilgisini koruyarak üzerine koyar.
"""

from __future__ import annotations

import json
from pathlib import Path


CELL_1_MD = """# 🛡️ ForensiVision v4 — Sınıflandırma-Öncelikli (Temiz vs. Sahte %90+ Odaklı) Eğitim Motoru

Bu notebook, başarılı **V3** (`forensivision_v3_best.pt`) ağırlıklarından **Warm-Start** yaparak hiçbir kazanımı kaybetmeden Temiz/Sahte karar gücünü en üst seviyeye taşımak için 4 temel yeniliği uygular:
1. **Sınıflandırma-Öncelikli Kayıp (`ForensiVisionV4Loss`):** Görüntü seviyesi karar ağırlığı **`w_cls = 2.5`** (3 kat artış) + **Focal Loss** (`gamma=1.5`, zor temiz ve zor Copy-Move örneklerine ekstra ceza) + **Pairwise AUC Sıralama Kaybı (`w_auc = 1.0`)**.
2. **Çok-Ölçekli Çıkarım İle Tam Uyumlu Eğitim (`Global + 1024px Karo + 1:1 Doğal Kırpma`):** Büyük görsellerde %40 Global, %30 `1024px` orta-ölçek karo ve %30 `1:1` doğal kırpma uygulanarak yüksek çözünürlüklü telefon kameralarında bile keskin karar üretilir.
3. **Genişletilmiş Kanal Zinciri:** Kamera, ekran görüntüsü/PNG (%18), tekli JPEG (%20), çiftli JPEG (%18), WhatsApp (%20), WebP (%12) ve ISO gürültü+keskinleştirme/bulanıklaştırma (%12).
4. **Çift Alanlı Doğrulama & Çok-Formatlı Kalibrasyon:** Her epoch sonunda **CASIA v2** ve **DEFACTO+COCO+CoMoFoD** başarısı ayrı ölçülür; en iyi model `forensivision_v4_best.pt` olarak kaydedilir."""


CELL_2_SETUP = """# 1. Donanım, Ortam ve Kütüphane Kurulumu
import os
import re
import json
import time
import random
import hashlib
from pathlib import Path
from dataclasses import dataclass
from typing import Any, List, Tuple, Optional, Dict

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision.models import swin_v2_t, Swin_V2_T_Weights
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

IS_KAGGLE = Path('/kaggle/input').exists()
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
USE_AMP = (DEVICE.type == 'cuda')
NUM_GPUS = torch.cuda.device_count() if USE_AMP else 0

OUTPUT_DIR = Path('/kaggle/working/forensivision_v4_outputs') if IS_KAGGLE else Path('models/v4_smoke')
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print(f'🚀 Ortam        : {"Kaggle Cloud" if IS_KAGGLE else "Yerel Bilgisayar (Duman Testi)"}', flush=True)
print(f'🚀 Cihaz        : {DEVICE} (GPU Sayısı: {NUM_GPUS}, AMP: {USE_AMP})', flush=True)
if USE_AMP:
    for g_idx in range(NUM_GPUS):
        print(f'   GPU [{g_idx}]      : {torch.cuda.get_device_name(g_idx)}', flush=True)
    torch.backends.cudnn.benchmark = True
"""


CELL_3_INDEXER = """# 2. Çok-Kaynaklı Sıfır-Sızıntılı (CASIA + CoMoFoD + DEFACTO + COCO) Veri Tarayıcısı
@dataclass
class V4Sample:
    image_path: str
    mask_path: Optional[str]
    source_mask_path: Optional[str]
    is_tampered: int          # 0: Temiz, 1: Kirli
    manip_type: str           # 'authentic' | 'copy_move' | 'splicing'
    dataset_name: str         # 'CASIA_v2' | 'CoMoFoD' | 'DEFACTO' | 'COCO_Clean'
    canonical_scene_id: str
    split: str                # 'train' | 'val' | 'calibration' | 'test'

COCO_12_RE = re.compile(r'(\\d{12})')
COMOFOD_MASK_RE = re.compile(r'^(\\d+)_([BM])$', re.IGNORECASE)
COMOFOD_IMG_RE = re.compile(r'^(\\d+)_([OF])(?:_([A-Z]{2}\\d*))?$', re.IGNORECASE)
CASIA_SCENE_RE = re.compile(r'([a-z]{3})_?(\\d{5})')
IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.tif', '.tiff', '.bmp'}

def deterministic_split(scene_id: str, seed: int = 42) -> str:
    digest = hashlib.sha256(f'{seed}:{scene_id}'.encode('utf-8')).hexdigest()
    u = int(digest[:12], 16) / float(0xFFFFFFFFFFFF + 1)
    if u < 0.75:
        return 'train'
    elif u < 0.85:
        return 'val'
    elif u < 0.90:
        return 'calibration'
    return 'test'

def extract_casia_scene_id(stem_lower: str) -> str:
    m = CASIA_SCENE_RE.search(stem_lower)
    if m:
        return f'casia_{m.group(1)}_{m.group(2)}'
    return f'casia_{stem_lower}'

def scan_all_datasets(search_roots: List[Path]) -> List[V4Sample]:
    t0 = time.time()
    samples: List[V4Sample] = []

    target_dirs = []
    for base_root in search_roots:
        if not base_root.exists():
            continue
        for child in base_root.iterdir():
            target_dirs.append(child)

    def _is_weight_dir(name_l: str) -> bool:
        return any(tag in name_l for tag in ('forensivision-v2', 'forensivision-v3', 'forensivision-v4'))

    # 1. Geçiş: CASIA GT maskelerini önden topla
    casia_gt_map: Dict[str, str] = {}
    for root_dir in target_dirs:
        if _is_weight_dir(root_dir.name.lower()):
            continue
        for root, _, files in os.walk(str(root_dir)):
            if not files:
                continue
            rl = root.lower()
            folder_l = Path(root).name.lower()
            if 'casia' in rl and any(k in folder_l for k in ('gt', 'groundtruth', 'mask')):
                for fn in files:
                    if os.path.splitext(fn)[1].lower() not in IMAGE_EXTS:
                        continue
                    stem_l = os.path.splitext(fn)[0].lower()
                    clean_k = re.sub(r'_gt$', '', stem_l)
                    casia_gt_map[clean_k] = os.path.join(root, fn)

    # 2. Geçiş: Tüm veri setlerini tara
    for root_dir in target_dirs:
        if _is_weight_dir(root_dir.name.lower()):
            continue
        for root, _, files in os.walk(str(root_dir)):
            if not files:
                continue
            rl = root.lower()
            folder_l = Path(root).name.lower()

            # A. CoMoFoD
            if 'comofod' in rl and any(f.lower().endswith(('.png', '.jpg', '.jpeg', '.tif', '.bmp')) for f in files[:10]):
                b_masks = {}
                for fn in files:
                    st = os.path.splitext(fn)[0]
                    mm = COMOFOD_MASK_RE.match(st)
                    if mm and mm.group(2).upper() == 'B':
                        b_masks[mm.group(1)] = os.path.join(root, fn)

                for fn in files:
                    ext = os.path.splitext(fn)[1].lower()
                    if ext not in IMAGE_EXTS:
                        continue
                    st = os.path.splitext(fn)[0]
                    if COMOFOD_MASK_RE.match(st):
                        continue
                    im_m = COMOFOD_IMG_RE.match(st)
                    if not im_m:
                        continue
                    gid = im_m.group(1)
                    tcode = im_m.group(2).upper()
                    scene_id = f'comofod_{gid}'
                    sp = deterministic_split(scene_id)
                    img_p = os.path.join(root, fn)

                    if tcode == 'O':
                        samples.append(V4Sample(img_p, None, None, 0, 'authentic', 'CoMoFoD', scene_id, sp))
                    else:
                        mp = b_masks.get(gid)
                        if mp:
                            samples.append(V4Sample(img_p, mp, None, 1, 'copy_move', 'CoMoFoD', scene_id, sp))

            # B. DEFACTO Copy-Move & Splicing
            elif ('copymove_img' in rl or 'splicing_' in rl) and rl.endswith('img'):
                is_cm = 'copymove' in rl
                m_type = 'copy_move' if is_cm else 'splicing'
                parent_dir = Path(root).parent.parent
                if is_cm:
                    annot_dir = parent_dir / 'copymove_annotations'
                else:
                    part_prefix = Path(root).parent.name.replace('_img', '')
                    annot_dir = parent_dir / f'{part_prefix}_annotations'

                probe_dir = annot_dir / 'probe_mask'
                donor_dir = annot_dir / 'donor_mask'
                if not probe_dir.exists():
                    continue

                for fn in files:
                    if not fn.lower().endswith(('.tif', '.png', '.jpg', '.jpeg')):
                        continue
                    st = os.path.splitext(fn)[0]
                    parts = st.split('_', 1)
                    coco_id = parts[1] if len(parts) > 1 else st
                    scene_id = f'coco_{coco_id}'
                    sp = deterministic_split(scene_id)

                    pm_path = None
                    for m_ext in ('.jpg', '.png', '.tif'):
                        cand = probe_dir / f'{st}{m_ext}'
                        if cand.exists():
                            pm_path = str(cand)
                            break
                    if not pm_path:
                        continue

                    dm_path = None
                    if is_cm and donor_dir.exists():
                        for m_ext in ('.tif', '.png', '.jpg'):
                            cand_d = donor_dir / f'{st}{m_ext}'
                            if cand_d.exists():
                                dm_path = str(cand_d)
                                break

                    samples.append(V4Sample(os.path.join(root, fn), pm_path, dm_path, 1, m_type, 'DEFACTO', scene_id, sp))

            # C. CASIA v2 (Kaynak Sahne Kilitli & GT Maskeli)
            elif 'casia' in rl and not any(k in folder_l for k in ('gt', 'groundtruth', 'mask')):
                is_au_dir = (folder_l == 'au' or 'authentic' in folder_l)
                is_tp_dir = (folder_l == 'tp' or 'tampered' in folder_l)
                if not (is_au_dir or is_tp_dir):
                    continue
                for fn in files:
                    if os.path.splitext(fn)[1].lower() not in IMAGE_EXTS:
                        continue
                    st_l = os.path.splitext(fn)[0].lower()
                    img_p = os.path.join(root, fn)
                    scene_id = extract_casia_scene_id(st_l)
                    sp = deterministic_split(scene_id)

                    if is_au_dir or st_l.startswith('au_'):
                        samples.append(V4Sample(img_p, None, None, 0, 'authentic', 'CASIA_v2', scene_id, sp))
                    elif is_tp_dir or st_l.startswith('tp_'):
                        gt_p = casia_gt_map.get(st_l)
                        if not gt_p:
                            continue
                        m_type = 'splicing' if '_d_' in st_l else 'copy_move'
                        samples.append(V4Sample(img_p, gt_p, None, 1, m_type, 'CASIA_v2', scene_id, sp))

            # D. MS-COCO Temiz Havuz
            elif ('train2017' in rl or 'val2017' in rl or 'test2017' in rl) and 'defacto' not in rl and 'annot' not in rl:
                for fn in files:
                    if not fn.lower().endswith(('.jpg', '.jpeg', '.png')):
                        continue
                    st = os.path.splitext(fn)[0]
                    cm = COCO_12_RE.search(st)
                    scene_id = f'coco_{cm.group(1)}' if cm else f'clean_{st}'
                    sp = deterministic_split(scene_id)
                    samples.append(V4Sample(os.path.join(root, fn), None, None, 0, 'authentic', 'COCO_Clean', scene_id, sp))

    rng_shuf = random.Random(SEED + 101)
    rng_shuf.shuffle(samples)

    scenes = {k: set() for k in ('train', 'val', 'calibration', 'test')}
    ds_counts: Dict[str, int] = {}
    for s in samples:
        scenes[s.split].add(s.canonical_scene_id)
        ds_counts[s.dataset_name] = ds_counts.get(s.dataset_name, 0) + 1

    for k1 in scenes:
        for k2 in scenes:
            if k1 < k2:
                inter = len(scenes[k1].intersection(scenes[k2]))
                assert inter == 0, f'SAHNE SIZINTISI TESPİT EDİLDİ: {k1} vs {k2} = {inter}'

    print(f'✅ Tarama tamamlandı ({time.time() - t0:.2f} sn) — Toplam: {len(samples)} örnek, Bölmeler Arası Sahne Sızıntısı: 0', flush=True)
    print(f'📊 Veri Seti Dağılımı: {ds_counts}', flush=True)
    return samples

if IS_KAGGLE:
    SEARCH_ROOTS = [Path('/kaggle/input')]
else:
    SEARCH_ROOTS = [Path('data/clean_coco_200'), Path('data/real_world_test/raw_clean')]

ALL_SAMPLES = scan_all_datasets(SEARCH_ROOTS)
for sp_name in ('train', 'val', 'calibration', 'test'):
    sub = [s for s in ALL_SAMPLES if s.split == sp_name]
    by_ds: Dict[str, int] = {}
    for x in sub:
        by_ds[x.dataset_name] = by_ds.get(x.dataset_name, 0) + 1
    print(f'  [{sp_name.upper():11s}] Toplam: {len(sub):6d} | Kaynaklar: {by_ds}', flush=True)
"""


CELL_4_AUGMENT = """# 3. Çok-Ölçekli Kırpma Hizalı Geometri + Genişletilmiş Kanal Zinciri + Çok-Kaynaklı Dataset
def safe_imread_color(path: str) -> Optional[np.ndarray]:
    try:
        data = np.fromfile(path, dtype=np.uint8)
        if data.size == 0:
            return None
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception:
        return None

def safe_imread_gray(path: str) -> Optional[np.ndarray]:
    try:
        data = np.fromfile(path, dtype=np.uint8)
        if data.size == 0:
            return None
        return cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    except Exception:
        return None

def generate_dynamic_copymove(clean_bgr: np.ndarray, rng: random.Random) -> Tuple[np.ndarray, np.ndarray]:
    h, w = clean_bgr.shape[:2]
    area_ratio = rng.uniform(0.015, 0.09)
    patch_side = int(round(np.sqrt(h * w * area_ratio)))
    pw = int(np.clip(patch_side * rng.uniform(0.8, 1.25), 32, max(36, w // 2 - 8)))
    ph = int(np.clip(patch_side * rng.uniform(0.8, 1.25), 32, max(36, h // 2 - 8)))

    sx = rng.randint(4, max(4, w - pw - 4))
    sy = rng.randint(4, max(4, h - ph - 4))
    src_patch = clean_bgr[sy:sy+ph, sx:sx+pw].copy()

    poly_m = np.zeros((ph, pw), dtype=np.uint8)
    cx, cy = pw // 2, ph // 2
    base_r = min(ph, pw) * 0.40
    pts = []
    n_pts = rng.randint(7, 12)
    for i in range(n_pts):
        ang = (2.0 * np.pi * i) / n_pts + rng.uniform(-0.18, 0.18)
        rad = base_r * rng.uniform(0.70, 1.05)
        pts.append([int(np.clip(cx + rad * np.cos(ang), 2, pw - 3)), int(np.clip(cy + rad * np.sin(ang), 2, ph - 3))])
    cv2.fillPoly(poly_m, np.array([pts], dtype=np.int32), 255)

    src_full = np.zeros((h, w), dtype=np.uint8)
    src_full[sy:sy+ph, sx:sx+pw] = poly_m

    angle = rng.uniform(-25.0, 25.0) if rng.random() < 0.75 else 0.0
    scale = rng.uniform(0.85, 1.18) if rng.random() < 0.75 else 1.0
    if rng.random() < 0.25:
        src_patch = cv2.flip(src_patch, 1)
        poly_m = cv2.flip(poly_m, 1)

    rot_mat = cv2.getRotationMatrix2D((pw / 2.0, ph / 2.0), angle, scale)
    t_patch = cv2.warpAffine(src_patch, rot_mat, (pw, ph), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    t_mask = cv2.warpAffine(poly_m, rot_mat, (pw, ph), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    best_tx, best_ty, max_dist = 4, 4, -1.0
    for _ in range(25):
        cand_tx = rng.randint(4, max(4, w - pw - 4))
        cand_ty = rng.randint(4, max(4, h - ph - 4))
        dist = float(np.hypot(cand_tx - sx, cand_ty - sy))
        if dist > max(pw, ph) * 1.15:
            best_tx, best_ty = cand_tx, cand_ty
            break
        if dist > max_dist:
            max_dist, best_tx, best_ty = dist, cand_tx, cand_ty

    if rng.random() < 0.5:
        gain = rng.uniform(0.94, 1.06)
        bias = rng.uniform(-6.0, 6.0)
        t_patch = np.clip(t_patch.astype(np.float32) * gain + bias, 0, 255).astype(np.uint8)

    fk = rng.choice([3, 5, 7])
    alpha = cv2.GaussianBlur(t_mask.astype(np.float32) / 255.0, (fk, fk), 0)[:, :, None]
    forged = clean_bgr.copy()
    roi = forged[best_ty:best_ty+ph, best_tx:best_tx+pw].astype(np.float32)
    forged[best_ty:best_ty+ph, best_tx:best_tx+pw] = np.clip(t_patch.astype(np.float32) * alpha + roi * (1.0 - alpha), 0, 255).astype(np.uint8)

    tgt_full = np.zeros((h, w), dtype=np.uint8)
    tgt_full[best_ty:best_ty+ph, best_tx:best_tx+pw] = ((t_mask > 127).astype(np.uint8) * 255)
    return forged, np.maximum(src_full, tgt_full)

def smart_letterbox_to_square(
    img: np.ndarray,
    mask: np.ndarray,
    target_size: int = 512,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    \"\"\"BÜYÜTMESİZ (No-Upscale) Akıllı Letterbox.\"\"\"
    h, w = img.shape[:2]
    if max(h, w) > target_size:
        scale = float(target_size) / float(max(h, w))
        new_w = max(8, min(target_size, int(round(w * scale))))
        new_h = max(8, min(target_size, int(round(h * scale))))
        img_r = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
        mask_r = cv2.resize(mask, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
    else:
        new_w, new_h = w, h
        img_r = img
        mask_r = mask

    if new_h == target_size and new_w == target_size:
        return img_r, mask_r, np.full((target_size, target_size), 255, dtype=np.uint8)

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

def standardize_geometry_v4(
    img: np.ndarray,
    mask: np.ndarray,
    target_size: int,
    rng: random.Random,
    is_train: bool,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    \"\"\"Çok-Ölçekli Çıkarım İle Uyumlu Eğitim Geometrisi:
    - Eval: Daima büyütmesiz `smart_letterbox_to_square`.
    - Train (büyük görsellerde): %40 Global, %30 Orta-Ölçek (1024px karo), %30 Doğal 1:1 kırpma.
    \"\"\"
    h, w = img.shape[:2]
    if is_train:
        if rng.random() < 0.35:
            rot_k = rng.choice([1, 2, 3])
            img = np.rot90(img, rot_k).copy()
            mask = np.rot90(mask, rot_k).copy()
            h, w = img.shape[:2]

        if max(h, w) > target_size:
            choice = rng.random()
            if choice >= 0.40:
                if choice < 0.70 and max(h, w) > 768:
                    # Orta ölçek: 1024px uzun kenara ölçekle -> rastgele 512x512 karo al (2x2 çıkarımla %100 uyumlu!)
                    sc = 1024.0 / float(max(h, w))
                    mh, mw = max(target_size, int(round(h * sc))), max(target_size, int(round(w * sc)))
                    work_img = cv2.resize(img, (mw, mh), interpolation=cv2.INTER_AREA)
                    work_mask = cv2.resize(mask, (mw, mh), interpolation=cv2.INTER_NEAREST)
                else:
                    work_img, work_mask = img, mask
                    mh, mw = h, w

                min_dim = min(mh, mw)
                if min_dim >= 256:
                    crop_side = min(target_size, min_dim)
                    y0 = rng.randint(0, max(0, mh - crop_side))
                    x0 = rng.randint(0, max(0, mw - crop_side))
                    cand_m = work_mask[y0:y0+crop_side, x0:x0+crop_side]
                    fg_total = int((work_mask > 127).sum())
                    if fg_total == 0 or int((cand_m > 127).sum()) >= max(16, int(0.30 * fg_total)):
                        return smart_letterbox_to_square(
                            work_img[y0:y0+crop_side, x0:x0+crop_side],
                            cand_m,
                            target_size=target_size,
                        )

    return smart_letterbox_to_square(img, mask, target_size=target_size)

def normalize_eval_format(img_bgr: np.ndarray, mode: str = 'jpeg_q90') -> np.ndarray:
    out = img_bgr
    h, w = out.shape[:2]
    if mode == 'png':
        ok, buf = cv2.imencode('.png', out)
        if ok:
            out = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    elif mode == 'jpeg_q90':
        ok, buf = cv2.imencode('.jpg', out, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        if ok:
            out = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    elif mode == 'jpeg_q75':
        ok, buf = cv2.imencode('.jpg', out, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
        if ok:
            out = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    elif mode == 'whatsapp':
        wa_w, wa_h = max(64, int(w * 0.80)), max(64, int(h * 0.80))
        small = cv2.resize(out, (wa_w, wa_h), interpolation=cv2.INTER_AREA)
        out = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
        ok, buf = cv2.imencode('.jpg', out, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
        if ok:
            out = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return out

def apply_format_agnostic_chain_v4(img_bgr: np.ndarray, rng: random.Random) -> np.ndarray:
    \"\"\"Kamera, Ekran Görüntüsü (PNG), Sosyal Medya (WhatsApp/WebP), Çift JPEG ve ISO Gürültü simülasyonu.\"\"\"
    mode = rng.choices(
        ['lossless_png', 'single_jpeg', 'double_jpeg', 'whatsapp', 'webp', 'noise_jpeg'],
        weights=[0.18, 0.20, 0.18, 0.20, 0.12, 0.12],
        k=1,
    )[0]
    out = img_bgr
    h, w = out.shape[:2]
    if mode == 'lossless_png':
        ok, buf = cv2.imencode('.png', out)
        if ok:
            out = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    elif mode == 'single_jpeg':
        q = rng.randint(60, 98)
        ok, buf = cv2.imencode('.jpg', out, [int(cv2.IMWRITE_JPEG_QUALITY), q])
        if ok:
            out = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    elif mode == 'double_jpeg':
        for q in (rng.randint(68, 96), rng.randint(62, 95)):
            ok, buf = cv2.imencode('.jpg', out, [int(cv2.IMWRITE_JPEG_QUALITY), q])
            if ok:
                out = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    elif mode == 'whatsapp':
        scale_wa = rng.uniform(0.65, 0.90)
        wa_w, wa_h = max(64, int(w * scale_wa)), max(64, int(h * scale_wa))
        small = cv2.resize(out, (wa_w, wa_h), interpolation=cv2.INTER_AREA)
        out = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
        q = rng.randint(68, 83)
        ok, buf = cv2.imencode('.jpg', out, [int(cv2.IMWRITE_JPEG_QUALITY), q])
        if ok:
            out = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    elif mode == 'webp':
        q = rng.randint(68, 95)
        ok, buf = cv2.imencode('.webp', out, [int(cv2.IMWRITE_WEBP_QUALITY), q])
        if ok:
            out = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    elif mode == 'noise_jpeg':
        sigma = rng.uniform(0.8, 3.5)
        noise = np.random.normal(0.0, sigma, size=out.shape).astype(np.float32)
        out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        if rng.random() < 0.35:
            out = cv2.GaussianBlur(out, (3, 3), 0.55)
        q = rng.randint(68, 94)
        ok, buf = cv2.imencode('.jpg', out, [int(cv2.IMWRITE_JPEG_QUALITY), q])
        if ok:
            out = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return out

class MultiSourceBalancedDataset(Dataset):
    def __init__(
        self,
        samples: List[V4Sample],
        input_size: int = 512,
        is_train: bool = True,
        epoch_size: int = 42000,
        eval_format_mode: str = 'jpeg_q90',
    ):
        self.input_size = input_size
        self.is_train = is_train
        self.eval_format_mode = eval_format_mode
        self.all_samples = list(samples)
        self.current_epoch = 0

        deck_rng = random.Random(SEED + (777 if is_train else 999) + len(samples))
        self.pools: Dict[str, List[V4Sample]] = {
            'casia_clean': [s for s in samples if s.dataset_name == 'CASIA_v2' and s.is_tampered == 0],
            'coco_clean': [s for s in samples if s.dataset_name == 'COCO_Clean' and s.is_tampered == 0],
            'comofod_clean': [s for s in samples if s.dataset_name == 'CoMoFoD' and s.is_tampered == 0],
            'casia_cm': [s for s in samples if s.dataset_name == 'CASIA_v2' and s.manip_type == 'copy_move'],
            'casia_sp': [s for s in samples if s.dataset_name == 'CASIA_v2' and s.manip_type == 'splicing'],
            'comofod_cm': [s for s in samples if s.dataset_name == 'CoMoFoD' and s.manip_type == 'copy_move'],
            'defacto_cm': [s for s in samples if s.dataset_name == 'DEFACTO' and s.manip_type == 'copy_move'],
            'defacto_sp': [s for s in samples if s.dataset_name == 'DEFACTO' and s.manip_type == 'splicing'],
        }
        for k_p in self.pools:
            deck_rng.shuffle(self.pools[k_p])
        deck_rng.shuffle(self.all_samples)

        self.all_clean = self.pools['casia_clean'] + self.pools['coco_clean'] + self.pools['comofod_clean']
        self.all_cm = self.pools['casia_cm'] + self.pools['comofod_cm'] + self.pools['defacto_cm']
        self.all_sp = self.pools['casia_sp'] + self.pools['defacto_sp']
        self.all_tamp = self.all_cm + self.all_sp
        deck_rng.shuffle(self.all_clean)
        deck_rng.shuffle(self.all_cm)
        deck_rng.shuffle(self.all_sp)
        deck_rng.shuffle(self.all_tamp)

        self.eval_deck: List[V4Sample] = []
        if not self.is_train:
            non_empty = [len(p) for p in (self.all_clean, self.all_cm, self.all_sp) if len(p) > 0]
            if len(non_empty) == 3:
                per_b = min(max(1, epoch_size // 3), min(non_empty))
                for i in range(per_b):
                    self.eval_deck.append(self.all_clean[i])
                    self.eval_deck.append(self.all_cm[i])
                    self.eval_deck.append(self.all_sp[i])
            elif self.all_clean and self.all_tamp:
                per_b = min(max(1, epoch_size // 2), len(self.all_clean), len(self.all_tamp))
                for i in range(per_b):
                    self.eval_deck.append(self.all_clean[i])
                    self.eval_deck.append(self.all_tamp[i])
            else:
                self.eval_deck = self.all_samples[:min(epoch_size, len(self.all_samples))]
            self.epoch_size = len(self.eval_deck)
        else:
            self.epoch_size = epoch_size

    def set_epoch(self, epoch: int) -> None:
        self.current_epoch = int(epoch)

    def __len__(self) -> int:
        return self.epoch_size

    def _pick_from_weighted(self, choices: List[Tuple[str, float]], rng: random.Random, cursor: int) -> Optional[V4Sample]:
        avail = [(k, w) for k, w in choices if len(self.pools[k]) > 0]
        if not avail:
            return None
        chosen_k = rng.choices([k for k, _ in avail], weights=[w for _, w in avail], k=1)[0]
        pool = self.pools[chosen_k]
        return pool[(cursor + rng.randint(0, len(pool) - 1)) % len(pool)]

    def _pick_sample(self, idx: int, rng: random.Random) -> Tuple[V4Sample, bool]:
        if not self.is_train:
            return self.eval_deck[idx], False

        cursor = self.current_epoch * self.epoch_size + idx
        if idx % 2 == 0:
            picked = self._pick_from_weighted(
                [('casia_clean', 0.45), ('coco_clean', 0.35), ('comofod_clean', 0.20)],
                rng,
                cursor,
            )
            if picked is not None:
                return picked, False
        else:
            if rng.random() < 0.10 and self.all_clean:
                synth_pool = (self.pools['casia_clean'] + self.pools['coco_clean']) or self.all_clean
                return synth_pool[cursor % len(synth_pool)], True
            picked = self._pick_from_weighted(
                [
                    ('casia_cm', 0.250),
                    ('casia_sp', 0.200),
                    ('comofod_cm', 0.200),
                    ('defacto_cm', 0.125),
                    ('defacto_sp', 0.125),
                ],
                rng,
                cursor,
            )
            if picked is not None:
                return picked, False

        return self.all_samples[cursor % len(self.all_samples)], False

    def __getitem__(self, idx: int):
        rng = random.Random(SEED + self.current_epoch * 100003 + idx)
        sample, make_synth_cm = self._pick_sample(idx, rng)

        img = safe_imread_color(sample.image_path)
        if img is None:
            img = np.full((self.input_size, self.input_size, 3), 128, dtype=np.uint8)
            mask = np.zeros((self.input_size, self.input_size), dtype=np.uint8)
            is_tamp = 0.0
            manip_code = 0
        else:
            if make_synth_cm and img.shape[0] >= 128 and img.shape[1] >= 128:
                img, mask = generate_dynamic_copymove(img, rng)
                is_tamp = 1.0
                manip_code = 1
            else:
                is_tamp = float(sample.is_tampered)
                manip_code = 0 if sample.is_tampered == 0 else (1 if sample.manip_type == 'copy_move' else 2)
                if sample.is_tampered == 0 or not sample.mask_path:
                    mask = np.zeros(img.shape[:2], dtype=np.uint8)
                else:
                    m_tgt = safe_imread_gray(sample.mask_path)
                    if m_tgt is None:
                        mask = np.zeros(img.shape[:2], dtype=np.uint8)
                    else:
                        bin_t = (m_tgt > 127) if m_tgt.max() > 127 else (m_tgt > 0)
                        if sample.source_mask_path:
                            m_src = safe_imread_gray(sample.source_mask_path)
                            if m_src is not None and m_src.shape == m_tgt.shape:
                                bin_s = (m_src > 127) if m_src.max() > 127 else (m_src > 0)
                                bin_t = bin_t | bin_s
                        mask = bin_t.astype(np.uint8) * 255
                        if mask.shape[:2] != img.shape[:2]:
                            mask = cv2.resize(mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)

        img_sq, mask_sq, valid_sq = standardize_geometry_v4(
            img, mask, target_size=self.input_size, rng=rng, is_train=self.is_train
        )

        if self.is_train:
            if rng.random() < 0.5:
                img_sq = cv2.flip(img_sq, 1)
                mask_sq = cv2.flip(mask_sq, 1)
                valid_sq = cv2.flip(valid_sq, 1)
            if rng.random() < 0.25:
                img_sq = cv2.flip(img_sq, 0)
                mask_sq = cv2.flip(mask_sq, 0)
                valid_sq = cv2.flip(valid_sq, 0)
            img_sq = apply_format_agnostic_chain_v4(img_sq, rng)
        elif self.eval_format_mode:
            img_sq = normalize_eval_format(img_sq, mode=self.eval_format_mode)

        if (valid_sq == 0).any():
            img_sq[valid_sq == 0] = 128

        rgb = cv2.cvtColor(img_sq, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        x_t = torch.from_numpy(rgb).permute(2, 0, 1).contiguous()
        m_t = torch.from_numpy((mask_sq > 127).astype(np.float32)).unsqueeze(0).contiguous()
        v_t = torch.from_numpy((valid_sq > 127).astype(np.float32)).unsqueeze(0).contiguous()
        y_t = torch.tensor(is_tamp, dtype=torch.float32)
        mc_t = torch.tensor(manip_code, dtype=torch.long)
        return x_t, m_t, v_t, y_t, mc_t
"""


V4_LOSS_CODE = """def extract_boundary_target(mask_target: torch.Tensor, kernel_size: int = 5) -> torch.Tensor:
    pad = kernel_size // 2
    dilated = F.max_pool2d(mask_target, kernel_size=kernel_size, stride=1, padding=pad)
    eroded = -F.max_pool2d(-mask_target, kernel_size=kernel_size, stride=1, padding=pad)
    return (dilated - eroded).clamp(0.0, 1.0)


class ForensiVisionV4Loss(nn.Module):
    \"\"\"Sınıflandırma-Öncelikli (Focal BCE + Pairwise AUC Sıralama + Piksel Segmentasyon) V4 Kayıp Fonksiyonu.\"\"\"

    def __init__(
        self,
        w_cls: float = 2.5,
        w_auc: float = 1.0,
        w_seg: float = 0.7,
        w_edge: float = 0.3,
        w_conf: float = 0.25,
        clean_fp_penalty: float = 0.6,
        focal_gamma: float = 1.5,
        label_smoothing: float = 0.02,
    ) -> None:
        super().__init__()
        self.w_cls = w_cls
        self.w_auc = w_auc
        self.w_seg = w_seg
        self.w_edge = w_edge
        self.w_conf = w_conf
        self.clean_fp_penalty = clean_fp_penalty
        self.focal_gamma = focal_gamma
        self.label_smoothing = label_smoothing

    @staticmethod
    def _soft_dice_loss(
        logits: torch.Tensor,
        targets: torch.Tensor,
        valid_mask: torch.Tensor,
        eps: float = 1.0,
    ) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        b = probs.shape[0]
        probs_flat = probs.view(b, -1)
        targets_flat = targets.view(b, -1)
        intersection = (probs_flat * targets_flat).sum(dim=1)
        union = probs_flat.sum(dim=1) + targets_flat.sum(dim=1)
        dice_per_sample = 1.0 - (2.0 * intersection + eps) / (union + eps)
        if valid_mask.sum() > 0:
            return (dice_per_sample * valid_mask).sum() / valid_mask.sum().clamp(min=1.0)
        return dice_per_sample.mean()

    def forward(
        self,
        outputs: ForensiVisionV2Output,
        mask_target: torch.Tensor,
        cls_target: torch.Tensor,
        has_valid_mask: torch.Tensor | None = None,
        pixel_valid_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        b = mask_target.shape[0]
        cls_target_2d = cls_target.view(b, 1).float()
        valid_vec = (
            torch.ones(b, device=mask_target.device, dtype=torch.float32)
            if has_valid_mask is None
            else has_valid_mask.view(b).float()
        )
        p_mask = (
            torch.ones_like(mask_target, dtype=torch.float32)
            if pixel_valid_mask is None
            else (pixel_valid_mask >= 0.5).float()
        )
        p_denom = p_mask.sum(dim=(1, 2, 3)).clamp(min=1.0)

        # 1. Piksel Segmentasyon + Temiz FP Cezası
        bce_px = F.binary_cross_entropy_with_logits(outputs.mask_logits, mask_target, reduction="none") * p_mask
        bce_map = bce_px.sum(dim=(1, 2, 3)) / p_denom
        loss_bce = (bce_map * valid_vec).sum() / valid_vec.sum().clamp(min=1.0)

        tampered_vec = (cls_target_2d.view(b) > 0.5).float() * valid_vec
        loss_dice = self._soft_dice_loss(outputs.mask_logits, mask_target * p_mask, tampered_vec)

        clean_vec = (cls_target_2d.view(b) < 0.5).float() * valid_vec
        probs = torch.sigmoid(outputs.mask_logits) * p_mask
        probs_flat = probs.view(b, -1)
        k_hard = max(1, probs_flat.shape[1] // 50)
        hard_fp_peaks = torch.topk(probs_flat, k=k_hard, dim=1)[0]
        focal_fp_per_sample = (probs.sum(dim=(1, 2, 3)) / p_denom) + 1.5 * ((hard_fp_peaks ** 2).mean(dim=1))
        loss_clean_fp = (
            (focal_fp_per_sample * clean_vec).sum() / clean_vec.sum()
            if clean_vec.sum() > 0
            else torch.tensor(0.0, device=mask_target.device)
        )
        loss_seg = loss_bce + loss_dice + self.clean_fp_penalty * loss_clean_fp

        # 2. Sınır (Edge) ve Güvenilirlik (Confidence) Kaybı
        edge_target = extract_boundary_target(mask_target) * p_mask
        edge_bce_px = F.binary_cross_entropy_with_logits(
            outputs.edge_logits, edge_target, pos_weight=torch.tensor(4.0, device=mask_target.device), reduction="none"
        ) * p_mask
        loss_edge = ((edge_bce_px.sum(dim=(1, 2, 3)) / p_denom) * valid_vec).sum() / valid_vec.sum().clamp(min=1.0)

        with torch.no_grad():
            conf_target = (1.0 - (probs.detach() - mask_target).abs()).clamp(0.0, 1.0) * p_mask
        conf_bce_px = F.binary_cross_entropy_with_logits(outputs.confidence_logits, conf_target, reduction="none") * p_mask
        loss_conf = ((conf_bce_px.sum(dim=(1, 2, 3)) / p_denom) * valid_vec).sum() / valid_vec.sum().clamp(min=1.0)

        # 3. Sınıflandırma-Öncelikli Focal BCE Kaybı (Temiz vs Kirli)
        smooth_tgt = cls_target_2d * (1.0 - self.label_smoothing) + 0.5 * self.label_smoothing
        bce_cls = F.binary_cross_entropy_with_logits(outputs.cls_logits, smooth_tgt, reduction="none")
        p_cls = torch.sigmoid(outputs.cls_logits).detach()
        pt = cls_target_2d * p_cls + (1.0 - cls_target_2d) * (1.0 - p_cls)
        focal_w = (1.0 - pt).clamp(min=1e-4) ** self.focal_gamma
        loss_cls = (focal_w * bce_cls).mean()

        # 4. Batch Pairwise AUC Sıralama Kaybı (Temiz ile Kirli arasındaki skor marjını doğrudan açar)
        s_vec = outputs.cls_logits.view(-1)
        is_pos = cls_target_2d.view(-1) > 0.5
        is_neg = ~is_pos
        if is_pos.any() and is_neg.any():
            s_pos = s_vec[is_pos]
            s_neg = s_vec[is_neg]
            diff = (s_pos[:, None] - s_neg[None, :]).clamp(-15.0, 15.0)
            loss_auc = F.softplus(-diff * 3.0).mean()
        else:
            loss_auc = torch.tensor(0.0, device=mask_target.device)

        total_loss = (
            self.w_cls * loss_cls
            + self.w_auc * loss_auc
            + self.w_seg * loss_seg
            + self.w_edge * loss_edge
            + self.w_conf * loss_conf
        )
        metrics = {
            "loss_total": float(total_loss.detach().cpu()),
            "loss_cls": float(loss_cls.detach().cpu()),
            "loss_auc": float(loss_auc.detach().cpu()),
            "loss_seg": float(loss_seg.detach().cpu()),
        }
        return total_loss, metrics
"""


def _read_model_and_v4_loss_source() -> str:
    m_path = Path("src/forensivision/models/forensivision_v2.py")
    m_code = m_path.read_text(encoding="utf-8").replace("from __future__ import annotations", "")
    return f"# 4. ForensiVisionV2Net Mimarisi ve Sınıflandırma-Öncelikli ForensiVisionV4Loss\n{m_code}\n\n{V4_LOSS_CODE}"


CELL_6_TRAIN = """# 5. V4 Eğitim Döngüsü (V3 Warm-Start + Taze Takvim + Çift Alanlı Doğrulama + 10.8 Saat Sigortası)
def find_warm_start_weights_v4() -> Optional[Path]:
    if not IS_KAGGLE:
        for cand in (Path('models/v3_trained/forensivision_v3_best.pt'), Path('models/v2_trained/forensivision_v2_best.pt')):
            if cand.exists():
                return cand
        return None

    v3_cands, v2_cands = [], []
    for r_root, _, r_files in os.walk('/kaggle/input'):
        if 'forensivision_v3_best.pt' in r_files:
            v3_cands.append(Path(r_root) / 'forensivision_v3_best.pt')
        if 'forensivision_v2_best.pt' in r_files:
            v2_cands.append(Path(r_root) / 'forensivision_v2_best.pt')
    if v3_cands:
        return v3_cands[0]
    if v2_cands:
        non_pilot = [p for p in v2_cands if 'pilot' not in str(p).lower()]
        return non_pilot[0] if non_pilot else v2_cands[0]
    return None

@torch.no_grad()
def evaluate_validation_domain_v4(model: nn.Module, loader: DataLoader, domain_name: str) -> Dict[str, float]:
    model.eval()
    preds, targets, mtypes = [], [], []
    cm_ious, sp_ious = [], []

    for x_b, m_b, v_b, y_b, mc_b in loader:
        x_b = x_b.to(DEVICE, non_blocking=True)
        m_b = m_b.to(DEVICE, non_blocking=True)
        v_b = v_b.to(DEVICE, non_blocking=True)
        with torch.amp.autocast('cuda', enabled=USE_AMP):
            out = model(x_b, valid_mask=v_b)
        probs_cls = torch.sigmoid(out.cls_logits).view(-1).cpu().numpy()
        preds.extend(probs_cls.tolist())
        targets.extend(y_b.numpy().tolist())
        mtypes.extend(mc_b.numpy().tolist())

        probs_m = (torch.sigmoid(out.mask_logits) >= 0.5).float() * v_b
        inter = (probs_m * m_b).sum(dim=(1, 2, 3))
        union = (probs_m + m_b).clamp(0, 1).sum(dim=(1, 2, 3))
        for u_v, i_v, mc_v in zip(union.cpu().numpy(), inter.cpu().numpy(), mc_b.numpy()):
            if mc_v == 1 and u_v > 0:
                cm_ious.append(float(i_v / (u_v + 1e-6)))
            elif mc_v == 2 and u_v > 0:
                sp_ious.append(float(i_v / (u_v + 1e-6)))

    preds_arr = np.array(preds, dtype=np.float64)
    targets_arr = np.array(targets, dtype=np.int32)
    mtypes_arr = np.array(mtypes, dtype=np.int32)

    clean_m = (mtypes_arr == 0)
    cm_m = (mtypes_arr == 1)
    sp_m = (mtypes_arr == 2)
    tamp_m = (mtypes_arr > 0)

    clean_spec = float((preds_arr[clean_m] < 0.5).mean()) if clean_m.any() else 0.0
    cm_rec = float((preds_arr[cm_m] >= 0.5).mean()) if cm_m.any() else 0.0
    sp_rec = float((preds_arr[sp_m] >= 0.5).mean()) if sp_m.any() else 0.0
    tamp_rec = float((preds_arr[tamp_m] >= 0.5).mean()) if tamp_m.any() else 0.0
    mean_iou = float(np.mean(cm_ious + sp_ious)) if (cm_ious or sp_ious) else 0.0
    auc = float(roc_auc_score(targets_arr, preds_arr)) if len(np.unique(targets_arr)) == 2 else 0.5

    # Sınıflandırma-öncelikli doğrulama skoru (%90 sınıflandırma/AUC + %10 IoU)
    domain_score = 0.30 * clean_spec + 0.35 * tamp_rec + 0.25 * auc + 0.10 * mean_iou
    print(
        f'   🔎 [{domain_name:18s}] Spec:%{clean_spec*100:5.1f} | CM:%{cm_rec*100:5.1f} | '
        f'Splice:%{sp_rec*100:5.1f} | Tamper:%{tamp_rec*100:5.1f} | IoU:{mean_iou:.3f} | AUC:{auc:.3f} | Skor:{domain_score:.4f}',
        flush=True,
    )
    return {'clean_spec': clean_spec, 'tamp_rec': tamp_rec, 'roc_auc': auc, 'domain_score': domain_score}

def run_v4_training(
    train_samples: List[V4Sample],
    val_samples: List[V4Sample],
    input_size: int = 512,
    epochs: int = 8,
    batch_size: int = 12,
    train_epoch_size: int = 42000,
    val_max_samples: int = 1200,
    lr: float = 6e-5,
    pretrained: bool = False,
    max_session_hours: float = 10.8,
    early_stopping_patience: int = 4,
) -> nn.Module:
    session_start_time = time.time()
    max_session_seconds = max_session_hours * 3600.0
    num_workers = 2 if IS_KAGGLE else 0

    train_ds = MultiSourceBalancedDataset(train_samples, input_size=input_size, is_train=True, epoch_size=train_epoch_size)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=False, drop_last=True)

    val_casia = [s for s in val_samples if s.dataset_name == 'CASIA_v2']
    val_main = [s for s in val_samples if s.dataset_name != 'CASIA_v2']

    val_casia_loader = DataLoader(
        MultiSourceBalancedDataset(val_casia, input_size=input_size, is_train=False, epoch_size=min(val_max_samples, len(val_casia)), eval_format_mode='jpeg_q90'),
        batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=False
    ) if val_casia else None

    val_main_loader = DataLoader(
        MultiSourceBalancedDataset(val_main, input_size=input_size, is_train=False, epoch_size=min(val_max_samples, len(val_main)), eval_format_mode='jpeg_q90'),
        batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=False
    ) if val_main else None

    model = ForensiVisionV2Net(pretrained_backbone=pretrained).to(DEVICE)
    warm_path = find_warm_start_weights_v4()
    if warm_path is not None:
        size_mb = warm_path.stat().st_size / (1024.0 * 1024.0)
        print(f'⚡ [WARM-START] Önceki model ağırlıkları yükleniyor: {warm_path} ({size_mb:.2f} MB)', flush=True)
        ckpt_obj = torch.load(warm_path, map_location=DEVICE)
        st = ckpt_obj['model_state'] if (isinstance(ckpt_obj, dict) and 'model_state' in ckpt_obj) else ckpt_obj
        model.load_state_dict(st, strict=True)
        print('✅ Warm-start strict=True ile yüklendi! V4 için taze optimizer ve scheduler başlatılıyor.', flush=True)
    else:
        print('ℹ️ Warm-start bulunamadı, mevcut ağırlıklarla devam ediliyor.', flush=True)

    criterion = ForensiVisionV4Loss().to(DEVICE)
    backbone_params = list(model.rgb_features.parameters())
    backbone_ids = {id(p) for p in backbone_params}
    head_params = [p for p in model.parameters() if id(p) not in backbone_ids]

    optimizer = torch.optim.AdamW(
        [
            {'params': backbone_params, 'lr': lr * 0.2},
            {'params': head_params, 'lr': lr},
        ],
        weight_decay=1e-4,
    )

    if epochs > 1:
        warmup_sched = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.15, end_factor=1.0, total_iters=1)
        cosine_sched = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs - 1), eta_min=1e-6)
        scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer, schedulers=[warmup_sched, cosine_sched], milestones=[1])
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=1, eta_min=1e-6)

    scaler = torch.amp.GradScaler('cuda', enabled=USE_AMP)
    ckpt_path = OUTPUT_DIR / 'forensivision_v4_checkpoint.pt'
    best_path = OUTPUT_DIR / 'forensivision_v4_best.pt'
    start_epoch = 0
    best_val_score = -1.0
    epochs_without_improvement = 0

    if ckpt_path.exists():
        print(f'🔄 Mevcut V4 oturum checkpoint’i bulundu, devam ediliyor: {ckpt_path}', flush=True)
        ckpt = torch.load(ckpt_path, map_location=DEVICE)
        model.load_state_dict(ckpt['model_state'])
        optimizer.load_state_dict(ckpt['optimizer_state'])
        scheduler.load_state_dict(ckpt['scheduler_state'])
        start_epoch = ckpt['epoch'] + 1
        best_val_score = ckpt.get('best_val_score', -1.0)
        epochs_without_improvement = ckpt.get('epochs_without_improvement', 0)

    for epoch in range(start_epoch, epochs):
        train_ds.set_epoch(epoch)
        if (time.time() - session_start_time) >= max_session_seconds:
            print('⏱️ 10.8 Saatlik Güvenlik Sigortası devreye girdi, final teste geçiliyor...', flush=True)
            break

        t_ep = time.time()
        model.train()
        running_loss = 0.0
        steps = 0
        early_session_stop = False

        for step_idx, (x_b, m_b, v_b, y_b, _) in enumerate(train_loader):
            x_b = x_b.to(DEVICE, non_blocking=True)
            m_b = m_b.to(DEVICE, non_blocking=True)
            v_b = v_b.to(DEVICE, non_blocking=True)
            y_b = y_b.to(DEVICE, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', enabled=USE_AMP):
                out = model(x_b, valid_mask=v_b)
                loss, _ = criterion(out, m_b, y_b, pixel_valid_mask=v_b)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

            running_loss += float(loss.detach().cpu())
            steps += 1
            if (step_idx + 1) % max(1, len(train_loader) // 5) == 0:
                el_h = (time.time() - session_start_time) / 3600.0
                cur_lr = optimizer.param_groups[-1]['lr']
                print(
                    f'  Epoch [{epoch+1}/{epochs}] Adım [{step_idx+1}/{len(train_loader)}] '
                    f'Ort. Kayıp: {running_loss/steps:.4f} | LR: {cur_lr:.2e} | Süre: {el_h:.2f} sa',
                    flush=True,
                )

            if (time.time() - session_start_time) >= max_session_seconds:
                print('⏱️ Adım ortasında oturum süre sınırına ulaşıldı, doğrulama ve kayıt aşamasına geçiliyor...', flush=True)
                early_session_stop = True
                break

        scheduler.step()
        print(f'🏁 Epoch [{epoch+1}/{epochs}] ({time.time()-t_ep:.1f}s) Çift Alanlı Doğrulama:', flush=True)
        scores = []
        if val_casia_loader is not None:
            res_c = evaluate_validation_domain_v4(model, val_casia_loader, 'CASIA v2 (Gerçek)')
            scores.append(res_c['domain_score'])
        if val_main_loader is not None:
            res_m = evaluate_validation_domain_v4(model, val_main_loader, 'DEFACTO+COCO+CoMoFoD')
            scores.append(res_m['domain_score'])
        composite_score = float(np.mean(scores)) if scores else 0.0
        print(f'   ⚖️ Birleşik V4 Doğrulama Skoru: {composite_score:.4f}', flush=True)

        if composite_score > best_val_score + 1e-4:
            best_val_score = composite_score
            epochs_without_improvement = 0
            torch.save(model.state_dict(), best_path)
            print(f'   ⭐ Yeni en iyi V4 model kaydedildi: {best_path} (Skor: {best_val_score:.4f})', flush=True)
        else:
            epochs_without_improvement += 1
            print(f'   ℹ️ İyileşme olmayan ardışık epoch: {epochs_without_improvement}/{early_stopping_patience}', flush=True)

        torch.save({
            'epoch': epoch,
            'model_state': model.state_dict(),
            'optimizer_state': optimizer.state_dict(),
            'scheduler_state': scheduler.state_dict(),
            'best_val_score': best_val_score,
            'epochs_without_improvement': epochs_without_improvement,
        }, ckpt_path)

        if epoch >= 4 and epochs_without_improvement >= early_stopping_patience:
            print(f'🛑 Erken Durdurma: {early_stopping_patience} epoch gelişme olmadı.', flush=True)
            break
        if early_session_stop:
            break

    if best_path.exists():
        model.load_state_dict(torch.load(best_path, map_location=DEVICE))
    return model
"""


CELL_7_RUN = """# 6. ForensiVision V4 Eğitimini Başlat
TARGET_EPOCHS = 8

TRAIN_SAMPLES = [s for s in ALL_SAMPLES if s.split == 'train']
VAL_SAMPLES = [s for s in ALL_SAMPLES if s.split == 'val']
CAL_SAMPLES = [s for s in ALL_SAMPLES if s.split == 'calibration']
TEST_SAMPLES = [s for s in ALL_SAMPLES if s.split == 'test']

if IS_KAGGLE:
    trained_model = run_v4_training(
        TRAIN_SAMPLES,
        VAL_SAMPLES,
        input_size=512,
        epochs=TARGET_EPOCHS,
        batch_size=12,
        train_epoch_size=42000,
        val_max_samples=1200,
        lr=6e-5,
        pretrained=False,
        max_session_hours=10.8,
        early_stopping_patience=4,
    )
else:
    trained_model = run_v4_training(
        TRAIN_SAMPLES,
        VAL_SAMPLES,
        input_size=256,
        epochs=1,
        batch_size=4,
        train_epoch_size=12,
        val_max_samples=8,
        lr=6e-5,
        pretrained=False,
        max_session_hours=1.0,
        early_stopping_patience=4,
    )
"""


CELL_8_CALIBRATE = """# 7. Çok-Formatlı Kalibrasyon & Ayrı Kaynaklı Bağımsız Test Raporu (Saf DL + TTA)
def load_best_v4_model() -> nn.Module:
    if 'trained_model' in globals() and isinstance(globals()['trained_model'], nn.Module):
        return globals()['trained_model']
    best_p = OUTPUT_DIR / 'forensivision_v4_best.pt'
    m = ForensiVisionV2Net(pretrained_backbone=False).to(DEVICE)
    m.load_state_dict(torch.load(best_p, map_location=DEVICE), strict=True)
    return m

@torch.no_grad()
def evaluate_dl_tta_on_samples(
    model: nn.Module,
    samples: List[V4Sample],
    max_count: int = 2400,
    input_size: int = 512,
    eval_format_mode: Optional[str] = 'jpeg_q90',
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, float]]:
    model.eval()
    ds = MultiSourceBalancedDataset(
        samples,
        input_size=input_size,
        is_train=False,
        epoch_size=min(max_count, len(samples)),
        eval_format_mode=eval_format_mode or '',
    )
    loader = DataLoader(ds, batch_size=16 if IS_KAGGLE else 4, shuffle=False, num_workers=2 if IS_KAGGLE else 0)
    scores, targets, mtypes = [], [], []
    cm_ious, sp_ious, cm_dices, sp_dices = [], [], [], []
    k5 = max(1, (input_size * input_size) // 20)

    for x_b, m_b, v_b, y_b, mc_b in loader:
        x_b = x_b.to(DEVICE, non_blocking=True)
        m_b = m_b.to(DEVICE, non_blocking=True)
        v_b = v_b.to(DEVICE, non_blocking=True)
        with torch.amp.autocast('cuda', enabled=USE_AMP):
            out = model(x_b, valid_mask=v_b)
            out_flip = model(torch.flip(x_b, dims=[3]), valid_mask=torch.flip(v_b, dims=[3]))

        prob_m = 0.5 * (torch.sigmoid(out.mask_logits) + torch.flip(torch.sigmoid(out_flip.mask_logits), dims=[3])) * v_b
        conf_m = 0.5 * (torch.sigmoid(out.confidence_logits) + torch.flip(torch.sigmoid(out_flip.confidence_logits), dims=[3])) * v_b
        cls_p_tta = 0.5 * (torch.sigmoid(out.cls_logits).view(-1) + torch.sigmoid(out_flip.cls_logits).view(-1))

        w_anom = prob_m * conf_m
        top5 = torch.topk(w_anom.view(x_b.shape[0], -1), k=k5, dim=1)[0].mean(dim=1)
        dl_sc = (0.55 * cls_p_tta + 0.45 * top5).cpu().numpy()

        scores.extend(dl_sc.tolist())
        targets.extend(y_b.numpy().tolist())
        mtypes.extend(mc_b.numpy().tolist())

        pred_bin = (prob_m >= 0.5).float() * v_b
        inter = (pred_bin * m_b).sum(dim=(1, 2, 3))
        union = (pred_bin + m_b).clamp(0, 1).sum(dim=(1, 2, 3))
        card = pred_bin.sum(dim=(1, 2, 3)) + m_b.sum(dim=(1, 2, 3))
        for u_v, i_v, c_v, mc_v in zip(union.cpu().numpy(), inter.cpu().numpy(), card.cpu().numpy(), mc_b.numpy()):
            if mc_v == 1 and u_v > 0:
                cm_ious.append(float(i_v / (u_v + 1e-6)))
                cm_dices.append(float((2.0 * i_v) / (c_v + 1e-6)))
            elif mc_v == 2 and u_v > 0:
                sp_ious.append(float(i_v / (u_v + 1e-6)))
                sp_dices.append(float((2.0 * i_v) / (c_v + 1e-6)))

    loc = {
        'copy_move_iou': round(float(np.mean(cm_ious)), 4) if cm_ious else 0.0,
        'copy_move_dice': round(float(np.mean(cm_dices)), 4) if cm_dices else 0.0,
        'splicing_iou': round(float(np.mean(sp_ious)), 4) if sp_ious else 0.0,
        'splicing_dice': round(float(np.mean(sp_dices)), 4) if sp_dices else 0.0,
    }
    return np.array(scores, dtype=np.float64), np.array(targets, dtype=np.int32), np.array(mtypes, dtype=np.int32), loc

def summarize_scores(y_true: np.ndarray, y_score: np.ndarray, mtypes: np.ndarray, th: float, label: str) -> Dict[str, Any]:
    y_pred = (y_score >= th).astype(np.int32)
    au_m = (mtypes == 0)
    cm_m = (mtypes == 1)
    sp_m = (mtypes == 2)
    spec = float((y_pred[au_m] == 0).mean()) if au_m.any() else 0.0
    cm_r = float((y_pred[cm_m] == 1).mean()) if cm_m.any() else 0.0
    sp_r = float((y_pred[sp_m] == 1).mean()) if sp_m.any() else 0.0
    auc = float(roc_auc_score(y_true, y_score)) if len(np.unique(y_true)) == 2 else 0.5
    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))

    print(
        f'  📌 {label:38s} -> Spec:%{spec*100:5.1f} | CM:%{cm_r*100:5.1f} | Splice:%{sp_r*100:5.1f} | '
        f'Tamper:%{rec*100:5.1f} | Acc:%{acc*100:5.1f} | Prec:%{prec*100:5.1f} | F1:{f1:.3f} | AUC:{auc:.4f}',
        flush=True,
    )
    return {
        'threshold': round(float(th), 4),
        'clean_specificity': round(spec, 4),
        'copy_move_recall': round(cm_r, 4),
        'splicing_recall': round(sp_r, 4),
        'tampered_recall': round(rec, 4),
        'accuracy': round(acc, 4),
        'precision': round(prec, 4),
        'f1_score': round(f1, 4),
        'roc_auc': round(auc, 4),
    }

eval_model = load_best_v4_model()
inp_sz = 512 if IS_KAGGLE else 256
cal_per_fmt = 600 if IS_KAGGLE else 8
test_max = 2400 if IS_KAGGLE else 16

print('🎯 Çok-Formatlı Kalibrasyon (PNG + JPEG Q90 + JPEG Q75 + WhatsApp -> Hedef Temiz Özgüllük >= %92)...', flush=True)
cal_clean_scores = []
for fmt in ('jpeg_q90', 'png', 'jpeg_q75', 'whatsapp'):
    sc_c, y_c, _, _ = evaluate_dl_tta_on_samples(eval_model, CAL_SAMPLES, max_count=cal_per_fmt, input_size=inp_sz, eval_format_mode=fmt)
    clean_part = sc_c[y_c == 0]
    if clean_part.size > 0:
        cal_clean_scores.append(clean_part)

all_cal_clean = np.concatenate(cal_clean_scores) if cal_clean_scores else np.array([0.5])
dl_threshold = float(np.clip(np.quantile(all_cal_clean, 0.92) + 1e-4, 0.20, 0.90))
print(f'✅ Seçilen Çok-Formatlı Optimal Eşik (dl_only_threshold): {dl_threshold:.4f}', flush=True)

CASIA_TEST = [s for s in TEST_SAMPLES if s.dataset_name == 'CASIA_v2']
MAIN_TEST = [s for s in TEST_SAMPLES if s.dataset_name != 'CASIA_v2']

print('\\n📊 [V4 BAĞIMSIZ TEST RAPORU — KAYNAKLARA GÖRE AYRI]', flush=True)
report_out: Dict[str, Any] = {'dl_only_threshold': round(dl_threshold, 4)}

if CASIA_TEST:
    sc_casia, y_casia, mt_casia, loc_casia = evaluate_dl_tta_on_samples(eval_model, CASIA_TEST, max_count=test_max, input_size=inp_sz, eval_format_mode='jpeg_q90')
    report_out['casia_v2_test_jpeg_q90'] = {**summarize_scores(y_casia, sc_casia, mt_casia, dl_threshold, 'CASIA v2 Test (JPEG Q90)'), 'localization': loc_casia}
    sc_casia_raw, y_casia_r, mt_casia_r, loc_casia_r = evaluate_dl_tta_on_samples(eval_model, CASIA_TEST, max_count=test_max, input_size=inp_sz, eval_format_mode=None)
    report_out['casia_v2_test_raw'] = {**summarize_scores(y_casia_r, sc_casia_raw, mt_casia_r, dl_threshold, 'CASIA v2 Test (Doğal Ham)'), 'localization': loc_casia_r}

if MAIN_TEST:
    sc_main, y_main, mt_main, loc_main = evaluate_dl_tta_on_samples(eval_model, MAIN_TEST, max_count=test_max, input_size=inp_sz, eval_format_mode='jpeg_q90')
    report_out['main_test_jpeg_q90'] = {**summarize_scores(y_main, sc_main, mt_main, dl_threshold, 'DEFACTO+COCO+CoMoFoD (Q90)'), 'localization': loc_main}

print('\\n🛡️ [ÇOKLU FORMAT DAYANIKLILIK TESTİ]', flush=True)
fmt_res = {}
fmt_count = 600 if IS_KAGGLE else 12
for fmt_mode, fmt_label in [('png', 'Format: Kayıpsız PNG'), ('jpeg_q75', 'Format: JPEG Q75'), ('whatsapp', 'Format: WhatsApp (0.8x+Q75)')]:
    sc_f, y_f, mt_f, _ = evaluate_dl_tta_on_samples(eval_model, TEST_SAMPLES, max_count=fmt_count, input_size=inp_sz, eval_format_mode=fmt_mode)
    fmt_res[fmt_mode] = summarize_scores(y_f, sc_f, mt_f, dl_threshold, fmt_label)
report_out['multi_format_robustness'] = fmt_res

cal_json_path = OUTPUT_DIR / 'forensivision_v4_calibration.json'
cal_json_path.write_text(json.dumps(report_out, indent=2, ensure_ascii=False), encoding='utf-8')
print(f'\\n💾 ForensiVision V4 Raporu kaydedildi: {cal_json_path}', flush=True)
"""


def build_v4_notebook_file(out_path: str | Path = "notebooks/forensivision_v4_kaggle_training.ipynb") -> Path:
    """Hücre bloklarını ve V4 kayıp/model kaynağını birleştirerek V4 Kaggle eğitim notebook'unu (.ipynb) üretir."""
    cell_5_full = _read_model_and_v4_loss_source()

    def make_code_cell(src: str) -> dict:
        """Ham Python kaynak metnini Jupyter kod hücresi sözlüğüne dönüştürür."""
        lines = [line + "\n" for line in src.strip().splitlines()]
        if lines:
            lines[-1] = lines[-1].rstrip("\n")
        return {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": lines,
        }

    def make_md_cell(src: str) -> dict:
        """Markdown metnini Jupyter açıklama hücresi sözlüğüne dönüştürür."""
        lines = [line + "\n" for line in src.strip().splitlines()]
        if lines:
            lines[-1] = lines[-1].rstrip("\n")
        return {
            "cell_type": "markdown",
            "metadata": {},
            "source": lines,
        }

    nb = {
        "cells": [
            make_md_cell(CELL_1_MD),
            make_code_cell(CELL_2_SETUP),
            make_code_cell(CELL_3_INDEXER),
            make_code_cell(CELL_4_AUGMENT),
            make_code_cell(cell_5_full),
            make_code_cell(CELL_6_TRAIN),
            make_code_cell(CELL_7_RUN),
            make_code_cell(CELL_8_CALIBRATE),
        ],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.11.0",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }

    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2, ensure_ascii=False)
    return p


if __name__ == "__main__":
    saved = build_v4_notebook_file()
    print(f"Created Kaggle v4 notebook at: {saved}")
