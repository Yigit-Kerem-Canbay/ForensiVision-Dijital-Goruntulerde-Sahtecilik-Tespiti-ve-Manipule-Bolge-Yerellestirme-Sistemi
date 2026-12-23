"""
ForensiVision v5 — Sıfır-Gerilemeli (Anti-Forgetting) Modern Photoshop + Döndürülmüş Copy-Move
ve Yumuşak Kenarlı Montaj İnce Ayar (Fine-Tuning) Kaggle Notebook Üreticisi.

Bu betik çalıştırıldığında `notebooks/forensivision_v5_kaggle_training.ipynb` dosyasını üretir.
- `forensivision_v4_best.pt` ağırlıklarından `strict=True` ile Warm-Start alır.
- Epoch 0'da V4 taban skorunu ölçüp ilk `forensivision_v5_best.pt` olarak kilitler;
  yalnızca temiz özgüllüğünü koruyup birleşik skoru artıran epoch'lar üzerine yazabilir.
- `Columbia`, `COVERAGE` ve `MICC-F2000` eğitim/doğrulamaya ASLA girmez (saf Zero-Shot hakem).
"""

from __future__ import annotations

import json
from pathlib import Path


CELL_1_MD = """# 🛡️ ForensiVision v5 — Sıfır-Gerilemeli Modern Photoshop & Zorlu Copy-Move İnce Ayar Motoru

Bu notebook, başarılı **V4** (`forensivision_v4_best.pt`) ağırlıklarından **Warm-Start** alarak önceki hiçbir başarımı geriye düşürmeden dış dünya Photoshop ve zorlu Copy-Move açıklarını kapatmak için tasarlanmıştır:

1. **Epoch 0 Taban Koruması (Zero-Regression Gate):** Eğitime başlamadan önce V4 modelinin `CASIA v2`, `DEFACTO+COCO+CoMoFoD` ve `IMD2020` doğrulama skorları ölçülüp ilk `forensivision_v5_best.pt` olarak kaydedilir. Yeni bir epoch **hem** birleşik skoru artırmaz **hem de** CASIA/Ana Temiz Özgüllüğünü (`>= %80`) korumazsa ağırlık güncellenmez.
2. **10 Epochluk (~9.5–10 saat, 40.000 görsel/epoch) Ezber-Karşıtı Kapsamlı Eğitim:** `IMD2020` (%70 sahne kilitli) ve `Flickr30k` (%80 temiz koruma) eklenirken ağırlıklar ezberlemeyi önleyecek şekilde (`weight_decay=2e-4`, dinamik üretim oranı %34) dengelenir.
3. **3 Zorlu Dinamik Üretici:** Döndürülmüş (`±15°–180°`) + ölçeklenmiş (`0.75×–1.35×`) + tüylü kenarlı **Hard Copy-Move**, renk-tonu eşlemeli **Soft Splice** ve `cv2.inpaint` (Telea/NS) tabanlı **Nesne Silme (Inpainting)** üreticileri.
4. **Saf Dış Hakemler (Eğitime Asla Girmez):** `Columbia`, `COVERAGE`, `MICC-F2000` + `IMD2020_TEST` (%20) + `Flickr30k_TEST` (%20) + mevcut 4 setin hiç görülmemiş `TEST` bölmesi *(hem tek-ölçekli hem de yüksek çözünürlüklü 6-geçişli merkez örtüşmeli değerlendirme ile)*."""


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

OUTPUT_DIR = Path('/kaggle/working/forensivision_v5_outputs') if IS_KAGGLE else Path('models/v5_smoke')
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print(f'🚀 Ortam        : {"Kaggle Cloud" if IS_KAGGLE else "Yerel Bilgisayar (Duman Testi)"}', flush=True)
print(f'🚀 Cihaz        : {DEVICE} (GPU Sayısı: {NUM_GPUS}, AMP: {USE_AMP})', flush=True)
if USE_AMP:
    for g_idx in range(NUM_GPUS):
        print(f'   GPU [{g_idx}]      : {torch.cuda.get_device_name(g_idx)}', flush=True)
    torch.backends.cudnn.benchmark = True
"""


CELL_3_INDEXER = """# 2. Çok-Kaynaklı Sıfır-Sızıntılı Tarayıcı (Mevcut 4 Set + IMD2020 + Flickr30k + Saf Zero-Shot Hakemler)
@dataclass
class V5Sample:
    image_path: str
    mask_path: Optional[str]
    source_mask_path: Optional[str]
    is_tampered: int          # 0: Temiz, 1: Kirli
    manip_type: str           # 'authentic' | 'copy_move' | 'splicing'
    dataset_name: str         # 'CASIA_v2' | 'CoMoFoD' | 'DEFACTO' | 'COCO_Clean' | 'IMD2020' | 'Flickr30k' | ...
    canonical_scene_id: str
    split: str                # 'train' | 'val' | 'calibration' | 'test' | 'zeroshot'

COCO_12_RE = re.compile(r'(\\d{12})')
COMOFOD_MASK_RE = re.compile(r'^(\\d+)_([BM])$', re.IGNORECASE)
COMOFOD_IMG_RE = re.compile(r'^(\\d+)_([OF])(?:_([A-Z]{2}\\d*))?$', re.IGNORECASE)
CASIA_SCENE_RE = re.compile(r'([a-z]{3})_?(\\d{5})')
IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.tif', '.tiff', '.bmp', '.webp'}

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

def deterministic_split_custom(scene_id: str, train_p: float, val_p: float, seed: int = 42) -> str:
    digest = hashlib.sha256(f'{seed}:{scene_id}'.encode('utf-8')).hexdigest()
    u = int(digest[:12], 16) / float(0xFFFFFFFFFFFF + 1)
    if u < train_p:
        return 'train'
    elif u < train_p + val_p:
        return 'val'
    return 'test'

def extract_casia_scene_id(stem_lower: str) -> str:
    m = CASIA_SCENE_RE.search(stem_lower)
    if m:
        return f'casia_{m.group(1)}_{m.group(2)}'
    return f'casia_{stem_lower}'

def find_dataset_root(base: Path, slug_candidates: List[str]) -> Optional[Path]:
    for cand in slug_candidates:
        p1 = base / 'datasets' / cand
        if p1.exists() and p1.is_dir():
            return p1
        slug_only = cand.split('/')[-1]
        p2 = base / slug_only
        if p2.exists() and p2.is_dir():
            return p2
    return None

def scan_all_v5_datasets(input_base: Path) -> Tuple[List[V5Sample], Dict[str, List[V5Sample]]]:
    t0 = time.time()
    samples: List[V5Sample] = []
    zeroshot_judges: Dict[str, List[V5Sample]] = {}

    if IS_KAGGLE:
        existing_roots: List[Path] = []
        for cands in (
            ['ytkeremcanbay/forensivision-data', 'forensivision-data'],
            ['awsaf49/coco-2017-dataset', 'coco-2017-dataset'],
            ['divg07/casia-20-image-tampering-detection-dataset', 'casia-20-image-tampering-detection-dataset'],
        ):
            r = find_dataset_root(input_base, cands)
            if r is not None:
                existing_roots.append(r)

        # 1. CASIA GT maskeleri
        casia_gt_map: Dict[str, str] = {}
        for root_dir in existing_roots:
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
                        casia_gt_map[re.sub(r'_gt$', '', stem_l)] = os.path.join(root, fn)

        # 2. Mevcut 4 set (V4 ile birebir deterministik sahne bölmesi)
        for root_dir in existing_roots:
            for root, _, files in os.walk(str(root_dir)):
                if not files:
                    continue
                rl = root.lower()
                folder_l = Path(root).name.lower()

                if 'comofod' in rl and any(f.lower().endswith(('.png', '.jpg', '.jpeg', '.tif', '.bmp')) for f in files[:10]):
                    b_masks = {}
                    for fn in files:
                        st = os.path.splitext(fn)[0]
                        mm = COMOFOD_MASK_RE.match(st)
                        if mm and mm.group(2).upper() == 'B':
                            b_masks[mm.group(1)] = os.path.join(root, fn)
                    for fn in files:
                        if os.path.splitext(fn)[1].lower() not in IMAGE_EXTS:
                            continue
                        st = os.path.splitext(fn)[0]
                        if COMOFOD_MASK_RE.match(st):
                            continue
                        im_m = COMOFOD_IMG_RE.match(st)
                        if not im_m:
                            continue
                        gid, tcode = im_m.group(1), im_m.group(2).upper()
                        scene_id = f'comofod_{gid}'
                        sp = deterministic_split(scene_id)
                        img_p = os.path.join(root, fn)
                        if tcode == 'O':
                            samples.append(V5Sample(img_p, None, None, 0, 'authentic', 'CoMoFoD', scene_id, sp))
                        else:
                            mp = b_masks.get(gid)
                            if mp:
                                samples.append(V5Sample(img_p, mp, None, 1, 'copy_move', 'CoMoFoD', scene_id, sp))

                elif ('copymove_img' in rl or 'splicing_' in rl) and rl.endswith('img'):
                    is_cm = 'copymove' in rl
                    m_type = 'copy_move' if is_cm else 'splicing'
                    parent_dir = Path(root).parent.parent
                    annot_dir = (parent_dir / 'copymove_annotations') if is_cm else (parent_dir / f"{Path(root).parent.name.replace('_img', '')}_annotations")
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
                        samples.append(V5Sample(os.path.join(root, fn), pm_path, dm_path, 1, m_type, 'DEFACTO', scene_id, sp))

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
                            samples.append(V5Sample(img_p, None, None, 0, 'authentic', 'CASIA_v2', scene_id, sp))
                        elif is_tp_dir or st_l.startswith('tp_'):
                            gt_p = casia_gt_map.get(st_l)
                            if not gt_p:
                                continue
                            m_type = 'splicing' if '_d_' in st_l else 'copy_move'
                            samples.append(V5Sample(img_p, gt_p, None, 1, m_type, 'CASIA_v2', scene_id, sp))

                elif ('train2017' in rl or 'val2017' in rl or 'test2017' in rl) and 'defacto' not in rl and 'annot' not in rl:
                    for fn in files:
                        if not fn.lower().endswith(('.jpg', '.jpeg', '.png')):
                            continue
                        st = os.path.splitext(fn)[0]
                        cm = COCO_12_RE.search(st)
                        scene_id = f'coco_{cm.group(1)}' if cm else f'clean_{st}'
                        sp = deterministic_split(scene_id)
                        samples.append(V5Sample(os.path.join(root, fn), None, None, 0, 'authentic', 'COCO_Clean', scene_id, sp))

        # 3. IMD2020 (70% train / 10% val / 20% test — Sahne ID bazlı kilitli!)
        r_imd = find_dataset_root(input_base, ['saikotahmed/imd2020', 'imd2020'])
        if r_imd is not None:
            imd_base = r_imd / 'IMD2020' if (r_imd / 'IMD2020').exists() else r_imd
            imd_mask_map: Dict[str, str] = {}
            mask_dir = imd_base / 'mask'
            if mask_dir.exists():
                for fn in os.listdir(str(mask_dir)):
                    if os.path.splitext(fn)[1].lower() in IMAGE_EXTS:
                        stem_l = os.path.splitext(fn)[0].lower()
                        imd_mask_map[re.sub(r'_mask$', '', stem_l)] = str(mask_dir / fn)
            auth_dir = imd_base / 'Authentic'
            if auth_dir.exists():
                for fn in sorted(os.listdir(str(auth_dir))):
                    if os.path.splitext(fn)[1].lower() in IMAGE_EXTS:
                        stem_l = os.path.splitext(fn)[0].lower()
                        m = re.match(r'^(\\d+)', stem_l)
                        scene_id = f'imd_{m.group(1)}' if m else f'imd_{stem_l}'
                        sp = deterministic_split_custom(scene_id, train_p=0.70, val_p=0.10)
                        samples.append(V5Sample(str(auth_dir / fn), None, None, 0, 'authentic', 'IMD2020', scene_id, sp))
            fake_dir = imd_base / 'img'
            if fake_dir.exists():
                for fn in sorted(os.listdir(str(fake_dir))):
                    if os.path.splitext(fn)[1].lower() in IMAGE_EXTS:
                        stem_l = os.path.splitext(fn)[0].lower()
                        m = re.match(r'^(\\d+)', stem_l)
                        scene_id = f'imd_{m.group(1)}' if m else f'imd_{stem_l}'
                        sp = deterministic_split_custom(scene_id, train_p=0.70, val_p=0.10)
                        mp = imd_mask_map.get(stem_l) or imd_mask_map.get(re.sub(r'_fake$', '', stem_l))
                        samples.append(V5Sample(str(fake_dir / fn), mp, None, 1, 'splicing', 'IMD2020', scene_id, sp))

        # 4. Flickr30k (SADECE `Images/flickr30k_images/` — %80 train / %20 test)
        r_flk = find_dataset_root(input_base, ['adityajn105/flickr30k', 'flickr30k'])
        if r_flk is not None:
            flk_dir = r_flk / 'Images' / 'flickr30k_images'
            if not flk_dir.exists():
                flk_dir = r_flk / 'flickr30k_images'
            if flk_dir.exists():
                for fn in sorted(os.listdir(str(flk_dir))):
                    if os.path.splitext(fn)[1].lower() in IMAGE_EXTS:
                        stem_l = os.path.splitext(fn)[0].lower()
                        scene_id = f'flickr_{stem_l}'
                        sp = deterministic_split_custom(scene_id, train_p=0.80, val_p=0.0)
                        samples.append(V5Sample(str(flk_dir / fn), None, None, 0, 'authentic', 'Flickr30k', scene_id, sp))

        # 5. Saf Zero-Shot Dış Hakemler (Eğitime ve Doğrulamaya ASLA girmezler!)
        r_col = find_dataset_root(input_base, ['shriya0/columbia', 'columbia'])
        if r_col is not None:
            col_items: List[V5Sample] = []
            for root, dirs, files in os.walk(str(r_col)):
                dirs[:] = [d for d in dirs if 'edgemask' not in d.lower()]
                if 'edgemask' in root.lower():
                    continue
                fl = Path(root).name.lower()
                if fl == '4cam_auth':
                    for fn in sorted(files):
                        if os.path.splitext(fn)[1].lower() in IMAGE_EXTS:
                            col_items.append(V5Sample(os.path.join(root, fn), None, None, 0, 'authentic', 'Columbia', f'col_{fn}', 'zeroshot'))
                elif fl == '4cam_splc':
                    for fn in sorted(files):
                        if os.path.splitext(fn)[1].lower() in IMAGE_EXTS:
                            col_items.append(V5Sample(os.path.join(root, fn), None, None, 1, 'splicing', 'Columbia', f'col_{fn}', 'zeroshot'))
            if col_items:
                zeroshot_judges['Columbia'] = col_items

        r_cov = find_dataset_root(input_base, ['ma7moud3tef/coverage', 'coverage'])
        if r_cov is not None:
            cov_items: List[V5Sample] = []
            for fn in sorted(os.listdir(str(r_cov))):
                if os.path.splitext(fn)[1].lower() not in IMAGE_EXTS:
                    continue
                st_l = os.path.splitext(fn)[0].lower()
                is_t = 1 if st_l.endswith('t') else 0
                cov_items.append(V5Sample(str(r_cov / fn), None, None, is_t, 'copy_move' if is_t else 'authentic', 'COVERAGE', f'cov_{st_l}', 'zeroshot'))
            if cov_items:
                zeroshot_judges['COVERAGE'] = cov_items

        r_micc = find_dataset_root(input_base, ['manas29/micc-f2000', 'micc-f2000'])
        if r_micc is not None:
            micc_dir = r_micc / 'MICC-F2000' if (r_micc / 'MICC-F2000').exists() else r_micc
            gt_txt = micc_dir / 'groundtruthDB_2000.txt'
            micc_items: List[V5Sample] = []
            if gt_txt.exists():
                for line in gt_txt.read_text(encoding='utf-8', errors='ignore').splitlines():
                    parts = re.split(r'[\\s,;]+', line.strip())
                    if len(parts) < 2 or parts[1] not in ('0', '1'):
                        continue
                    fp = micc_dir / parts[0]
                    if fp.exists():
                        lbl = int(parts[1])
                        micc_items.append(V5Sample(str(fp), None, None, lbl, 'copy_move' if lbl else 'authentic', 'MICC-F2000', f'micc_{parts[0]}', 'zeroshot'))
            if micc_items:
                zeroshot_judges['MICC-F2000'] = micc_items
    else:
        # Yerel duman testi
        clean_dir = Path('data/real_world_test/raw_clean')
        sp_dir = Path('data/real_world_test/manipulated/splicing')
        cm_dir = Path('data/real_world_test/manipulated/copy_move')
        sp_m_dir = Path('data/real_world_test/masks/splicing')
        cm_m_dir = Path('data/real_world_test/masks/copy_move')
        if clean_dir.exists():
            for idx_c, p in enumerate(sorted(clean_dir.glob('*'))[:10]):
                if p.suffix.lower() in IMAGE_EXTS:
                    sp = 'train' if idx_c < 6 else ('val' if idx_c < 8 else ('calibration' if idx_c < 9 else 'test'))
                    ds_n = 'COCO_Clean' if idx_c % 2 == 0 else 'Flickr30k'
                    samples.append(V5Sample(str(p), None, None, 0, 'authentic', ds_n, f'loc_c_{p.stem}', sp))
        if sp_dir.exists():
            for idx_s, p in enumerate(sorted(sp_dir.glob('*'))[:8]):
                if p.suffix.lower() in IMAGE_EXTS:
                    mp = str(sp_m_dir / f'{p.stem}.png') if (sp_m_dir / f'{p.stem}.png').exists() else None
                    sp = 'train' if idx_s < 4 else ('val' if idx_s < 6 else ('calibration' if idx_s < 7 else 'test'))
                    ds_n = 'IMD2020' if idx_s % 2 == 0 else 'CASIA_v2'
                    samples.append(V5Sample(str(p), mp, None, 1, 'splicing', ds_n, f'loc_s_{p.stem}', sp))
        if cm_dir.exists():
            for idx_m, p in enumerate(sorted(cm_dir.glob('*'))[:6]):
                if p.suffix.lower() in IMAGE_EXTS:
                    mp = str(cm_m_dir / f'{p.stem}.png') if (cm_m_dir / f'{p.stem}.png').exists() else None
                    sp = 'train' if idx_m < 3 else ('val' if idx_m < 5 else 'test')
                    samples.append(V5Sample(str(p), mp, None, 1, 'copy_move', 'CoMoFoD', f'loc_m_{p.stem}', sp))

    rng_shuf = random.Random(SEED + 505)
    rng_shuf.shuffle(samples)

    scenes = {k: set() for k in ('train', 'val', 'calibration', 'test')}
    ds_counts: Dict[str, int] = {}
    for s in samples:
        if s.split in scenes:
            scenes[s.split].add(s.canonical_scene_id)
        ds_counts[s.dataset_name] = ds_counts.get(s.dataset_name, 0) + 1

    for k1 in scenes:
        for k2 in scenes:
            if k1 < k2:
                inter = len(scenes[k1].intersection(scenes[k2]))
                assert inter == 0, f'SAHNE SIZINTISI TESPİT EDİLDİ: {k1} vs {k2} = {inter}'

    print(f'✅ V5 Tarama tamamlandı ({time.time() - t0:.2f} sn) — Toplam: {len(samples):,} örnek, Sahne Sızıntısı: 0', flush=True)
    print(f'📊 Eğitim/Test Veri Seti Dağılımı: {ds_counts}', flush=True)
    if zeroshot_judges:
        print(f'⚖️  Saf Zero-Shot Hakemler (Eğitime GİRMEDİ): { {k: len(v) for k, v in zeroshot_judges.items()} }', flush=True)
    return samples, zeroshot_judges

ALL_SAMPLES, ZEROSHOT_JUDGES = scan_all_v5_datasets(Path('/kaggle/input'))
for sp_name in ('train', 'val', 'calibration', 'test'):
    sub = [s for s in ALL_SAMPLES if s.split == sp_name]
    by_ds: Dict[str, int] = {}
    for x in sub:
        by_ds[x.dataset_name] = by_ds.get(x.dataset_name, 0) + 1
    print(f'  [{sp_name.upper():11s}] Toplam: {len(sub):6,d} | Kaynaklar: {by_ds}', flush=True)
"""


CELL_4_AUGMENT = """# 3. Zorlu Döndürülmüş/Ölçeklenmiş Copy-Move + Renk-Eşlemeli Yumuşak Montaj + V5 Dengeli Dataset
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

def _random_irregular_mask(h: int, w: int, area_range: Tuple[float, float], rng: random.Random) -> Tuple[np.ndarray, int, int, int, int]:
    \"\"\"Rastgele elips veya düzensiz çokgen maskesi ve sınırlayıcı kutusunu üretir.\"\"\"
    area_ratio = rng.uniform(*area_range)
    side = int(round(np.sqrt(h * w * area_ratio)))
    pw = int(np.clip(side * rng.uniform(0.75, 1.30), 28, max(32, int(w * 0.48))))
    ph = int(np.clip(side * rng.uniform(0.75, 1.30), 28, max(32, int(h * 0.48))))
    sx = rng.randint(0, max(0, w - pw))
    sy = rng.randint(0, max(0, h - ph))

    local_m = np.zeros((ph, pw), dtype=np.uint8)
    if rng.random() < 0.55:
        n_pts = rng.randint(5, 8)
        angles = sorted([rng.uniform(0, 2 * np.pi) for _ in range(n_pts)])
        pts = []
        for a in angles:
            rx = pw * rng.uniform(0.28, 0.48)
            ry = ph * rng.uniform(0.28, 0.48)
            pts.append([int(pw * 0.5 + rx * np.cos(a)), int(ph * 0.5 + ry * np.sin(a))])
        cv2.fillPoly(local_m, [np.array(pts, dtype=np.int32)], 255)
    else:
        cv2.ellipse(local_m, (pw // 2, ph // 2), (max(8, int(pw * 0.44)), max(8, int(ph * 0.44))), rng.uniform(0, 180), 0, 360, 255, -1)
    return local_m, sx, sy, pw, ph

def generate_hard_copymove_v5(clean_bgr: np.ndarray, rng: random.Random) -> Tuple[np.ndarray, np.ndarray]:
    \"\"\"Döndürme (±15°..180°), ölçekleme (0.75x..1.35x) ve tüylü kenar harmanlamalı zorlu Copy-Move.\"\"\"
    h, w = clean_bgr.shape[:2]
    local_m, sx, sy, pw, ph = _random_irregular_mask(h, w, (0.015, 0.095), rng)
    src_patch = clean_bgr[sy:sy + ph, sx:sx + pw].copy()

    # %75 olasılıkla döndürme ve ölçekleme (MICC-F2000 & gerçek telefon klonları için)
    angle = rng.choice([-1, 1]) * rng.uniform(15.0, 180.0) if rng.random() < 0.75 else 0.0
    scale = rng.uniform(0.75, 1.35) if rng.random() < 0.75 else 1.0
    if angle != 0.0 or scale != 1.0:
        M = cv2.getRotationMatrix2D((pw / 2.0, ph / 2.0), angle, scale)
        src_patch = cv2.warpAffine(src_patch, M, (pw, ph), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        local_m = cv2.warpAffine(local_m, M, (pw, ph), flags=cv2.INTER_NEAREST, borderValue=0)

    if int((local_m > 127).sum()) < 64:
        return clean_bgr, np.zeros((h, w), dtype=np.uint8)

    dx, dy = sx, sy
    for _ in range(15):
        cand_x = rng.randint(0, max(0, w - pw))
        cand_y = rng.randint(0, max(0, h - ph))
        if abs(cand_x - sx) > max(16, pw // 2) or abs(cand_y - sy) > max(16, ph // 2):
            dx, dy = cand_x, cand_y
            break

    k_blur = rng.choice([5, 7, 9, 11])
    alpha = cv2.GaussianBlur(local_m.astype(np.float32) / 255.0, (k_blur, k_blur), 0)[:, :, None]

    out = clean_bgr.copy().astype(np.float32)
    roi = out[dy:dy + ph, dx:dx + pw]
    out[dy:dy + ph, dx:dx + pw] = alpha * src_patch.astype(np.float32) + (1.0 - alpha) * roi

    mask = np.zeros((h, w), dtype=np.uint8)
    mask[dy:dy + ph, dx:dx + pw] = np.maximum(mask[dy:dy + ph, dx:dx + pw], (local_m > 127).astype(np.uint8) * 255)
    mask[sy:sy + ph, sx:sx + pw] = np.maximum(mask[sy:sy + ph, sx:sx + pw], (local_m > 127).astype(np.uint8) * 255)
    return np.clip(out, 0, 255).astype(np.uint8), mask

def generate_soft_splice_v5(target_bgr: np.ndarray, donor_bgr: np.ndarray, rng: random.Random) -> Tuple[np.ndarray, np.ndarray]:
    \"\"\"Renk-tonu eşlemeli ve tüylü kenarlı modern Photoshop tarzı yumuşak montaj.\"\"\"
    th, tw = target_bgr.shape[:2]
    dh, dw = donor_bgr.shape[:2]
    if dh < 96 or dw < 96:
        return generate_hard_copymove_v5(target_bgr, rng)

    local_m, sx, sy, pw, ph = _random_irregular_mask(dh, dw, (0.02, 0.12), rng)
    pw = min(pw, tw - 4)
    ph = min(ph, th - 4)
    if pw < 28 or ph < 28:
        return generate_hard_copymove_v5(target_bgr, rng)
    local_m = local_m[:ph, :pw]
    patch = donor_bgr[sy:sy + ph, sx:sx + pw].copy()

    dx = rng.randint(0, max(0, tw - pw))
    dy = rng.randint(0, max(0, th - ph))
    dest_roi = target_bgr[dy:dy + ph, dx:dx + pw]

    # %70 olasılıkla LAB renk tonu eşleme (dikiş izini gizler -> IMD2020 tarzı)
    if rng.random() < 0.70:
        p_lab = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB).astype(np.float32)
        d_lab = cv2.cvtColor(dest_roi, cv2.COLOR_BGR2LAB).astype(np.float32)
        for ch in range(3):
            p_m, p_s = float(p_lab[:, :, ch].mean()), max(1.0, float(p_lab[:, :, ch].std()))
            d_m, d_s = float(d_lab[:, :, ch].mean()), max(1.0, float(d_lab[:, :, ch].std()))
            p_lab[:, :, ch] = (p_lab[:, :, ch] - p_m) * (d_s / p_s) + d_m
        patch = cv2.cvtColor(np.clip(p_lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)

    k_blur = rng.choice([7, 9, 11, 15])
    alpha = cv2.GaussianBlur(local_m.astype(np.float32) / 255.0, (k_blur, k_blur), 0)[:, :, None]
    out = target_bgr.copy().astype(np.float32)
    out[dy:dy + ph, dx:dx + pw] = alpha * patch.astype(np.float32) + (1.0 - alpha) * dest_roi.astype(np.float32)

    mask = np.zeros((th, tw), dtype=np.uint8)
    mask[dy:dy + ph, dx:dx + pw] = (local_m > 127).astype(np.uint8) * 255
    return np.clip(out, 0, 255).astype(np.uint8), mask

def generate_inpaint_v5(clean_bgr: np.ndarray, rng: random.Random) -> Tuple[np.ndarray, np.ndarray]:
    \"\"\"Telea/NS algoritmalarıyla nesne silme (inpainting) manipülasyonu üretir (IMD2020 rötüşleri için).\"\"\"
    h, w = clean_bgr.shape[:2]
    local_m, sx, sy, pw, ph = _random_irregular_mask(h, w, (0.015, 0.08), rng)
    pad = 16
    x0, y0 = max(0, sx - pad), max(0, sy - pad)
    x1, y1 = min(w, sx + pw + pad), min(h, sy + ph + pad)

    roi_img = clean_bgr[y0:y1, x0:x1].copy()
    roi_m = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
    roi_m[sy - y0:sy - y0 + ph, sx - x0:sx - x0 + pw] = local_m

    radius = rng.randint(3, 7)
    flag = rng.choice([cv2.INPAINT_TELEA, cv2.INPAINT_NS])
    inpainted_roi = cv2.inpaint(roi_img, roi_m, radius, flag)

    out = clean_bgr.copy()
    out[y0:y1, x0:x1] = inpainted_roi
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[sy:sy + ph, sx:sx + pw] = (local_m > 127).astype(np.uint8) * 255
    return out, mask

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
        img_r, mask_r = img, mask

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
                    cand_m = work_mask[y0:y0 + crop_side, x0:x0 + crop_side]
                    fg_total = int((work_mask > 127).sum())
                    if fg_total == 0 or int((cand_m > 127).sum()) >= max(16, int(0.30 * fg_total)):
                        return smart_letterbox_to_square(
                            work_img[y0:y0 + crop_side, x0:x0 + crop_side],
                            cand_m,
                            target_size=target_size,
                        )
    return smart_letterbox_to_square(img, mask, target_size=target_size)

def normalize_eval_format(img_bgr: np.ndarray, mode: str = 'jpeg_q90') -> np.ndarray:
    out = img_bgr
    h, w = out.shape[:2]
    if mode == 'png':
        ok, buf = cv2.imencode('.png', out)
        if ok: out = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    elif mode == 'jpeg_q90':
        ok, buf = cv2.imencode('.jpg', out, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        if ok: out = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    elif mode == 'jpeg_q75':
        ok, buf = cv2.imencode('.jpg', out, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
        if ok: out = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    elif mode == 'whatsapp':
        wa_w, wa_h = max(64, int(w * 0.80)), max(64, int(h * 0.80))
        small = cv2.resize(out, (wa_w, wa_h), interpolation=cv2.INTER_AREA)
        out = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
        ok, buf = cv2.imencode('.jpg', out, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
        if ok: out = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return out

def apply_format_agnostic_chain_v4(img_bgr: np.ndarray, rng: random.Random) -> np.ndarray:
    mode = rng.choices(
        ['lossless_png', 'single_jpeg', 'double_jpeg', 'whatsapp', 'webp', 'noise_jpeg'],
        weights=[0.18, 0.20, 0.18, 0.20, 0.12, 0.12],
        k=1,
    )[0]
    out = img_bgr
    h, w = out.shape[:2]
    if mode == 'lossless_png':
        ok, buf = cv2.imencode('.png', out)
        if ok: out = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    elif mode == 'single_jpeg':
        ok, buf = cv2.imencode('.jpg', out, [int(cv2.IMWRITE_JPEG_QUALITY), rng.randint(60, 98)])
        if ok: out = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    elif mode == 'double_jpeg':
        for q in (rng.randint(68, 96), rng.randint(62, 95)):
            ok, buf = cv2.imencode('.jpg', out, [int(cv2.IMWRITE_JPEG_QUALITY), q])
            if ok: out = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    elif mode == 'whatsapp':
        sc = rng.uniform(0.65, 0.90)
        small = cv2.resize(out, (max(64, int(w * sc)), max(64, int(h * sc))), interpolation=cv2.INTER_AREA)
        out = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
        ok, buf = cv2.imencode('.jpg', out, [int(cv2.IMWRITE_JPEG_QUALITY), rng.randint(68, 83)])
        if ok: out = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    elif mode == 'webp':
        ok, buf = cv2.imencode('.webp', out, [int(cv2.IMWRITE_WEBP_QUALITY), rng.randint(68, 95)])
        if ok: out = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    elif mode == 'noise_jpeg':
        sigma = rng.uniform(0.8, 3.5)
        noise = np.random.normal(0.0, sigma, size=out.shape).astype(np.float32)
        out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        if rng.random() < 0.35:
            out = cv2.GaussianBlur(out, (3, 3), 0.55)
        ok, buf = cv2.imencode('.jpg', out, [int(cv2.IMWRITE_JPEG_QUALITY), rng.randint(68, 94)])
        if ok: out = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return out

class MultiSourceBalancedDatasetV5(Dataset):
    def __init__(
        self,
        samples: List[V5Sample],
        input_size: int = 512,
        is_train: bool = True,
        epoch_size: int = 40000,
        eval_format_mode: str = 'jpeg_q90',
    ):
        self.input_size = input_size
        self.is_train = is_train
        self.eval_format_mode = eval_format_mode
        self.all_samples = list(samples)
        self.current_epoch = 0

        deck_rng = random.Random(SEED + (777 if is_train else 999) + len(samples))
        self.pools: Dict[str, List[V5Sample]] = {
            'coco_clean': [s for s in samples if s.dataset_name == 'COCO_Clean' and s.is_tampered == 0],
            'flickr_clean': [s for s in samples if s.dataset_name == 'Flickr30k' and s.is_tampered == 0],
            'casia_clean': [s for s in samples if s.dataset_name == 'CASIA_v2' and s.is_tampered == 0],
            'imd_clean': [s for s in samples if s.dataset_name == 'IMD2020' and s.is_tampered == 0],
            'comofod_clean': [s for s in samples if s.dataset_name == 'CoMoFoD' and s.is_tampered == 0],
            'imd_fake': [s for s in samples if s.dataset_name == 'IMD2020' and s.is_tampered == 1],
            'casia_cm': [s for s in samples if s.dataset_name == 'CASIA_v2' and s.manip_type == 'copy_move'],
            'casia_sp': [s for s in samples if s.dataset_name == 'CASIA_v2' and s.manip_type == 'splicing'],
            'comofod_cm': [s for s in samples if s.dataset_name == 'CoMoFoD' and s.manip_type == 'copy_move'],
            'defacto_cm': [s for s in samples if s.dataset_name == 'DEFACTO' and s.manip_type == 'copy_move'],
            'defacto_sp': [s for s in samples if s.dataset_name == 'DEFACTO' and s.manip_type == 'splicing'],
        }
        for k_p in self.pools:
            deck_rng.shuffle(self.pools[k_p])
        deck_rng.shuffle(self.all_samples)

        self.all_clean = (
            self.pools['coco_clean']
            + self.pools['flickr_clean']
            + self.pools['casia_clean']
            + self.pools['imd_clean']
            + self.pools['comofod_clean']
        )
        self.all_cm = self.pools['casia_cm'] + self.pools['comofod_cm'] + self.pools['defacto_cm']
        self.all_sp = self.pools['casia_sp'] + self.pools['defacto_sp'] + self.pools['imd_fake']
        self.all_tamp = self.all_cm + self.all_sp
        deck_rng.shuffle(self.all_clean)
        deck_rng.shuffle(self.all_cm)
        deck_rng.shuffle(self.all_sp)
        deck_rng.shuffle(self.all_tamp)

        self.eval_deck: List[V5Sample] = []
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

    def _pick_from_weighted(self, choices: List[Tuple[str, float]], rng: random.Random, cursor: int) -> Optional[V5Sample]:
        avail = [(k, w) for k, w in choices if len(self.pools[k]) > 0]
        if not avail:
            return None
        chosen_k = rng.choices([k for k, _ in avail], weights=[w for _, w in avail], k=1)[0]
        pool = self.pools[chosen_k]
        return pool[(cursor + rng.randint(0, len(pool) - 1)) % len(pool)]

    def _pick_sample(self, idx: int, rng: random.Random) -> Tuple[V5Sample, str]:
        if not self.is_train:
            return self.eval_deck[idx], 'none'

        cursor = self.current_epoch * self.epoch_size + idx
        if idx % 2 == 0:
            picked = self._pick_from_weighted(
                [('coco_clean', 0.30), ('flickr_clean', 0.25), ('casia_clean', 0.25), ('imd_clean', 0.12), ('comofod_clean', 0.08)],
                rng,
                cursor,
            )
            if picked is not None:
                return picked, 'none'
        else:
            r_syn = rng.random()
            if r_syn < 0.16 and self.all_clean:
                return self.all_clean[cursor % len(self.all_clean)], 'hard_cm'
            if r_syn < 0.28 and len(self.all_clean) >= 2:
                return self.all_clean[cursor % len(self.all_clean)], 'soft_splice'
            if r_syn < 0.34 and self.all_clean:
                return self.all_clean[cursor % len(self.all_clean)], 'inpaint'
            picked = self._pick_from_weighted(
                [
                    ('imd_fake', 0.22),
                    ('casia_cm', 0.14),
                    ('casia_sp', 0.11),
                    ('comofod_cm', 0.07),
                    ('defacto_cm', 0.06),
                    ('defacto_sp', 0.06),
                ],
                rng,
                cursor,
            )
            if picked is not None:
                return picked, 'none'

        return self.all_samples[cursor % len(self.all_samples)], 'none'

    def __getitem__(self, idx: int):
        rng = random.Random(SEED + self.current_epoch * 100003 + idx)
        sample, synth_mode = self._pick_sample(idx, rng)

        img = safe_imread_color(sample.image_path)
        if img is None:
            img = np.full((self.input_size, self.input_size, 3), 128, dtype=np.uint8)
            mask = np.zeros((self.input_size, self.input_size), dtype=np.uint8)
            is_tamp = 0.0
            manip_code = 0
        else:
            if synth_mode == 'hard_cm' and img.shape[0] >= 128 and img.shape[1] >= 128:
                img, mask = generate_hard_copymove_v5(img, rng)
                is_tamp = 1.0
                manip_code = 1
            elif synth_mode == 'soft_splice' and img.shape[0] >= 128 and img.shape[1] >= 128 and len(self.all_clean) >= 2:
                donor_s = self.all_clean[rng.randint(0, len(self.all_clean) - 1)]
                donor_img = safe_imread_color(donor_s.image_path)
                if donor_img is not None:
                    img, mask = generate_soft_splice_v5(img, donor_img, rng)
                    is_tamp = 1.0
                    manip_code = 2
                else:
                    img, mask = generate_hard_copymove_v5(img, rng)
                    is_tamp = 1.0
                    manip_code = 1
            elif synth_mode == 'inpaint' and img.shape[0] >= 128 and img.shape[1] >= 128:
                img, mask = generate_inpaint_v5(img, rng)
                is_tamp = 1.0
                manip_code = 2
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


def _read_model_and_v4_loss_source() -> str:
    from generate_kaggle_v4_notebook import V4_LOSS_CODE

    m_path = Path("src/forensivision/models/forensivision_v2.py")
    m_code = m_path.read_text(encoding="utf-8").replace("from __future__ import annotations", "")
    return f"# 4. ForensiVisionV2Net Mimarisi ve ForensiVisionV4Loss\n{m_code}\n\n{V4_LOSS_CODE}"


CELL_6_TRAIN = """# 5. V5 Sıfır-Gerilemeli Eğitim Döngüsü (V4 Warm-Start + Epoch 0 Taban Koruması + Temiz Güvenlik Kilidi)
def find_warm_start_weights_v5() -> Optional[Path]:
    if not IS_KAGGLE:
        for cand in (
            Path('models/v4_trained/forensivision_v4_best.pt'),
            Path('models/v3_trained/forensivision_v3_best.pt'),
        ):
            if cand.exists():
                return cand
        return None

    for target_name in ('forensivision_v4_best.pt', 'forensivision_v3_best.pt', 'forensivision_v2_best.pt'):
        found = []
        for r_root, _, r_files in os.walk('/kaggle/input'):
            if target_name in r_files:
                found.append(Path(r_root) / target_name)
        if found:
            return found[0]
    return None

@torch.no_grad()
def evaluate_validation_domain_v5(model: nn.Module, loader: DataLoader, domain_name: str) -> Dict[str, float]:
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

    domain_score = 0.30 * clean_spec + 0.35 * tamp_rec + 0.25 * auc + 0.10 * mean_iou
    print(
        f'   🔎 [{domain_name:20s}] Spec:%{clean_spec*100:5.1f} | CM:%{cm_rec*100:5.1f} | '
        f'Splice:%{sp_rec*100:5.1f} | Tamper:%{tamp_rec*100:5.1f} | IoU:{mean_iou:.3f} | AUC:{auc:.3f} | Skor:{domain_score:.4f}',
        flush=True,
    )
    return {'clean_spec': clean_spec, 'tamp_rec': tamp_rec, 'roc_auc': auc, 'domain_score': domain_score}

def _run_3domain_val(
    model: nn.Module,
    val_casia_loader: Optional[DataLoader],
    val_main_loader: Optional[DataLoader],
    val_imd_loader: Optional[DataLoader],
) -> Tuple[float, Dict[str, Dict[str, float]]]:
    details: Dict[str, Dict[str, float]] = {}
    weighted_sum = 0.0
    weight_total = 0.0
    if val_casia_loader is not None:
        rc = evaluate_validation_domain_v5(model, val_casia_loader, 'CASIA v2 (Gerçek)')
        details['casia'] = rc
        weighted_sum += 0.35 * rc['domain_score']
        weight_total += 0.35
    if val_main_loader is not None:
        rm = evaluate_validation_domain_v5(model, val_main_loader, 'DEFACTO+COCO+CoMoFoD')
        details['main'] = rm
        weighted_sum += 0.30 * rm['domain_score']
        weight_total += 0.30
    if val_imd_loader is not None:
        ri = evaluate_validation_domain_v5(model, val_imd_loader, 'IMD2020 (Modern PS)')
        details['imd'] = ri
        weighted_sum += 0.35 * ri['domain_score']
        weight_total += 0.35
    comp = (weighted_sum / weight_total) if weight_total > 0 else 0.0
    return comp, details

def run_v5_training(
    train_samples: List[V5Sample],
    val_samples: List[V5Sample],
    input_size: int = 512,
    epochs: int = 10,
    batch_size: int = 12,
    train_epoch_size: int = 40000,
    val_max_samples: int = 1000,
    lr: float = 3.0e-5,
    pretrained: bool = False,
    max_session_hours: float = 10.6,
    early_stopping_patience: int = 4,
) -> nn.Module:
    session_start_time = time.time()
    max_session_seconds = max_session_hours * 3600.0
    num_workers = 2 if IS_KAGGLE else 0

    train_ds = MultiSourceBalancedDatasetV5(train_samples, input_size=input_size, is_train=True, epoch_size=train_epoch_size)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=False, drop_last=True)

    val_casia = [s for s in val_samples if s.dataset_name == 'CASIA_v2']
    val_imd = [s for s in val_samples if s.dataset_name == 'IMD2020']
    val_main = [s for s in val_samples if s.dataset_name not in ('CASIA_v2', 'IMD2020')]

    val_casia_loader = DataLoader(
        MultiSourceBalancedDatasetV5(val_casia, input_size=input_size, is_train=False, epoch_size=min(val_max_samples, len(val_casia)), eval_format_mode='jpeg_q90'),
        batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=False
    ) if val_casia else None
    val_main_loader = DataLoader(
        MultiSourceBalancedDatasetV5(val_main, input_size=input_size, is_train=False, epoch_size=min(val_max_samples, len(val_main)), eval_format_mode='jpeg_q90'),
        batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=False
    ) if val_main else None
    val_imd_loader = DataLoader(
        MultiSourceBalancedDatasetV5(val_imd, input_size=input_size, is_train=False, epoch_size=min(val_max_samples, len(val_imd)), eval_format_mode=''),
        batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=False
    ) if val_imd else None

    model = ForensiVisionV2Net(pretrained_backbone=pretrained).to(DEVICE)
    warm_path = find_warm_start_weights_v5()
    if warm_path is not None:
        size_mb = warm_path.stat().st_size / (1024.0 * 1024.0)
        print(f'⚡ [WARM-START] V4 model ağırlıkları yükleniyor: {warm_path} ({size_mb:.2f} MB)', flush=True)
        ckpt_obj = torch.load(warm_path, map_location=DEVICE)
        st = ckpt_obj['model_state'] if (isinstance(ckpt_obj, dict) and 'model_state' in ckpt_obj) else ckpt_obj
        model.load_state_dict(st, strict=True)
        print('✅ V4 ağırlıkları strict=True ile yüklendi!', flush=True)

    criterion = ForensiVisionV4Loss().to(DEVICE)
    backbone_params = list(model.rgb_features.parameters())
    backbone_ids = {id(p) for p in backbone_params}
    head_params = [p for p in model.parameters() if id(p) not in backbone_ids]

    optimizer = torch.optim.AdamW(
        [
            {'params': backbone_params, 'lr': lr * 0.2},
            {'params': head_params, 'lr': lr},
        ],
        weight_decay=2e-4,
    )

    if epochs > 1:
        warmup_sched = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.20, end_factor=1.0, total_iters=1)
        cosine_sched = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs - 1), eta_min=1e-6)
        scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer, schedulers=[warmup_sched, cosine_sched], milestones=[1])
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=1, eta_min=1e-6)

    scaler = torch.amp.GradScaler('cuda', enabled=USE_AMP)
    ckpt_path = OUTPUT_DIR / 'forensivision_v5_checkpoint.pt'
    best_path = OUTPUT_DIR / 'forensivision_v5_best.pt'
    start_epoch = 0
    best_val_score = -1.0
    epochs_without_improvement = 0

    if ckpt_path.exists():
        print(f'🔄 Mevcut V5 checkpoint’i bulundu, devam ediliyor: {ckpt_path}', flush=True)
        ckpt = torch.load(ckpt_path, map_location=DEVICE)
        model.load_state_dict(ckpt['model_state'])
        optimizer.load_state_dict(ckpt['optimizer_state'])
        scheduler.load_state_dict(ckpt['scheduler_state'])
        start_epoch = ckpt['epoch'] + 1
        best_val_score = ckpt.get('best_val_score', -1.0)
        epochs_without_improvement = ckpt.get('epochs_without_improvement', 0)
    else:
        print('🛡️ [EPOCH 0 TABAN ÖLÇÜMÜ] V4 başlangıç skoru kilitleniyor...', flush=True)
        ep0_score, _ = _run_3domain_val(model, val_casia_loader, val_main_loader, val_imd_loader)
        best_val_score = ep0_score
        torch.save(model.state_dict(), best_path)
        print(f'   🔒 V4 Taban Skoru Kilitlendi: {best_val_score:.4f} -> {best_path}', flush=True)

    for epoch in range(start_epoch, epochs):
        train_ds.set_epoch(epoch)
        if (time.time() - session_start_time) >= max_session_seconds:
            print('⏱️ Süre sınırı doldu, test aşamasına geçiliyor...', flush=True)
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
                early_session_stop = True
                break

        scheduler.step()
        print(f'🏁 Epoch [{epoch+1}/{epochs}] ({time.time()-t_ep:.1f}s) 3-Alanlı Doğrulama:', flush=True)
        composite_score, val_det = _run_3domain_val(model, val_casia_loader, val_main_loader, val_imd_loader)
        print(f'   ⚖️ Birleşik V5 Doğrulama Skoru: {composite_score:.4f} (Taban/En İyi: {best_val_score:.4f})', flush=True)

        casia_ok = (not IS_KAGGLE) or (val_det.get('casia', {}).get('clean_spec', 1.0) >= 0.80)
        main_ok = (not IS_KAGGLE) or (val_det.get('main', {}).get('clean_spec', 1.0) >= 0.80)

        if composite_score > best_val_score + 1e-4 and casia_ok and main_ok:
            best_val_score = composite_score
            epochs_without_improvement = 0
            torch.save(model.state_dict(), best_path)
            print(f'   🏆 YENİ EN İYİ V5 AĞIRLIĞI KAYDEDİLDİ (Temiz Koruması Geçti): {best_path}', flush=True)
        else:
            epochs_without_improvement += 1
            reason = 'Temiz özgüllüğü < %80!' if not (casia_ok and main_ok) else 'Taban skoru geçemedi'
            print(f'   🛡️ Koruma devrede ({reason}) — En iyi model korundu ({epochs_without_improvement}/{early_stopping_patience}).', flush=True)

        torch.save(
            {
                'epoch': epoch,
                'model_state': model.state_dict(),
                'optimizer_state': optimizer.state_dict(),
                'scheduler_state': scheduler.state_dict(),
                'best_val_score': best_val_score,
                'epochs_without_improvement': epochs_without_improvement,
            },
            ckpt_path,
        )

        if early_session_stop:
            break
        if epochs_without_improvement >= early_stopping_patience:
            print(f'🛑 Erken durdurma ({early_stopping_patience} epoch iyileşme olmadı).', flush=True)
            break

    if best_path.exists():
        model.load_state_dict(torch.load(best_path, map_location=DEVICE), strict=True)
    return model
"""


CELL_7_RUN = """# 6. Eğitimi Başlat
TRAIN_SAMPLES = [s for s in ALL_SAMPLES if s.split == 'train']
VAL_SAMPLES = [s for s in ALL_SAMPLES if s.split == 'val']
CAL_SAMPLES = [s for s in ALL_SAMPLES if s.split == 'calibration']
TEST_SAMPLES = [s for s in ALL_SAMPLES if s.split == 'test']

if IS_KAGGLE:
    trained_model = run_v5_training(
        TRAIN_SAMPLES,
        VAL_SAMPLES,
        input_size=512,
        epochs=10,
        batch_size=12,
        train_epoch_size=40000,
        val_max_samples=1000,
        lr=3.0e-5,
        pretrained=False,
        max_session_hours=10.6,
        early_stopping_patience=4,
    )
else:
    trained_model = run_v5_training(
        TRAIN_SAMPLES,
        VAL_SAMPLES,
        input_size=256,
        epochs=1,
        batch_size=4,
        train_epoch_size=12,
        val_max_samples=6,
        lr=3.0e-5,
        pretrained=False,
        max_session_hours=1.0,
        early_stopping_patience=4,
    )
"""


CELL_8_CALIBRATE = """# 7. Çok-Formatlı Kalibrasyon, Mevcut Testler & Saf Zero-Shot Hakem Değerlendirmesi
def load_best_v5_model() -> nn.Module:
    if 'trained_model' in globals() and isinstance(globals()['trained_model'], nn.Module):
        return globals()['trained_model']
    best_p = OUTPUT_DIR / 'forensivision_v5_best.pt'
    m = ForensiVisionV2Net(pretrained_backbone=False).to(DEVICE)
    m.load_state_dict(torch.load(best_p, map_location=DEVICE), strict=True)
    return m

@torch.no_grad()
def evaluate_dl_tta_on_samples(
    model: nn.Module,
    samples: List[V5Sample],
    max_count: int = 2400,
    input_size: int = 512,
    eval_format_mode: Optional[str] = 'jpeg_q90',
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    ds = MultiSourceBalancedDatasetV5(
        samples, input_size=input_size, is_train=False, epoch_size=min(max_count, len(samples)), eval_format_mode=eval_format_mode or ''
    )
    loader = DataLoader(ds, batch_size=16 if IS_KAGGLE else 4, shuffle=False, num_workers=2 if IS_KAGGLE else 0)
    scores, targets, mtypes = [], [], []
    k5 = max(1, (input_size * input_size) // 20)

    for x_b, _, v_b, y_b, mc_b in loader:
        x_b = x_b.to(DEVICE, non_blocking=True)
        v_b = v_b.to(DEVICE, non_blocking=True)
        with torch.amp.autocast('cuda', enabled=USE_AMP):
            out = model(x_b, valid_mask=v_b)
            out_flip = model(torch.flip(x_b, dims=[3]), valid_mask=torch.flip(v_b, dims=[3]))
        prob_m = 0.5 * (torch.sigmoid(out.mask_logits) + torch.flip(torch.sigmoid(out_flip.mask_logits), dims=[3])) * v_b
        conf_m = 0.5 * (torch.sigmoid(out.confidence_logits) + torch.flip(torch.sigmoid(out_flip.confidence_logits), dims=[3])) * v_b
        cls_p_tta = 0.5 * (torch.sigmoid(out.cls_logits).view(-1) + torch.sigmoid(out_flip.cls_logits).view(-1))
        top5 = torch.topk((prob_m * conf_m).view(x_b.shape[0], -1), k=k5, dim=1)[0].mean(dim=1)
        dl_sc = (0.55 * cls_p_tta + 0.45 * top5).cpu().numpy()
        scores.extend(dl_sc.tolist())
        targets.extend(y_b.numpy().tolist())
        mtypes.extend(mc_b.numpy().tolist())
    return np.array(scores, dtype=np.float64), np.array(targets, dtype=np.int32), np.array(mtypes, dtype=np.int32)

@torch.no_grad()
def evaluate_6pass_center_on_samples(
    model: nn.Module,
    samples: List[V5Sample],
    input_size: int = 512,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    \"\"\"Şampiyon 6-Geçişli Merkez Örtüşmeli Çıkarım (Global + 4 Köşe + 1 Merkez 1024px).\"\"\"
    model.eval()
    scores, targets, mtypes = [], [], []
    k5 = max(1, (input_size * input_size) // 20)
    empty_m = np.zeros((1, 1), dtype=np.uint8)

    for s in samples:
        img = safe_imread_color(s.image_path)
        if img is None:
            continue
        h, w = img.shape[:2]
        g_sq, g_v, _ = smart_letterbox_to_square(img, np.zeros((h, w), dtype=np.uint8), target_size=input_size)
        if max(h, w) > 1024:
            sc = 1024.0 / float(max(h, w))
            mh, mw = max(64, int(round(h * sc))), max(64, int(round(w * sc)))
            med_img = cv2.resize(img, (mw, mh), interpolation=cv2.INTER_AREA)
        else:
            med_img, mh, mw = img, h, w

        coords = [
            (0, 0),
            (max(0, mw - input_size), 0),
            (0, max(0, mh - input_size)),
            (max(0, mw - input_size), max(0, mh - input_size)),
            (max(0, (mw - input_size) // 2), max(0, (mh - input_size) // 2)),
        ]
        x_list, v_list = [], []
        for crop_bgr, val_arr in [(g_sq, g_v)] + [
            smart_letterbox_to_square(med_img[y0:min(mh, y0 + input_size), x0:min(mw, x0 + input_size)], empty_m, target_size=input_size)[:2]
            for x0, y0 in coords
        ]:
            rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            x_list.append(torch.from_numpy(rgb).permute(2, 0, 1).contiguous())
            v_list.append(torch.from_numpy((val_arr > 127).astype(np.float32)).unsqueeze(0).contiguous())

        x_b = torch.stack(x_list, dim=0).to(DEVICE)
        v_b = torch.stack(v_list, dim=0).to(DEVICE)
        with torch.amp.autocast('cuda', enabled=USE_AMP):
            out = model(x_b, valid_mask=v_b)
        prob_m = torch.sigmoid(out.mask_logits) * v_b
        conf_m = torch.sigmoid(out.confidence_logits) * v_b
        cls_p = torch.sigmoid(out.cls_logits).view(-1)
        top5 = torch.topk((prob_m * conf_m).view(x_b.shape[0], -1), k=k5, dim=1)[0].mean(dim=1)
        dl_6 = (0.55 * cls_p + 0.45 * top5).cpu().numpy()

        scores.append(float(np.max(dl_6)))
        targets.append(int(s.is_tampered))
        mtypes.append(0 if s.is_tampered == 0 else (1 if s.manip_type == 'copy_move' else 2))

    return np.array(scores, dtype=np.float64), np.array(targets, dtype=np.int32), np.array(mtypes, dtype=np.int32)

def summarize_scores(y_true: np.ndarray, y_score: np.ndarray, mtypes: np.ndarray, th: float, label: str) -> Dict[str, Any]:
    y_pred = (y_score >= th).astype(np.int32)
    au_m, cm_m, sp_m = (mtypes == 0), (mtypes == 1), (mtypes == 2)
    spec = float((y_pred[au_m] == 0).mean()) if au_m.any() else None
    cm_r = float((y_pred[cm_m] == 1).mean()) if cm_m.any() else None
    sp_r = float((y_pred[sp_m] == 1).mean()) if sp_m.any() else None
    tamp_m = (y_true == 1)
    rec = float((y_pred[tamp_m] == 1).mean()) if tamp_m.any() else None
    auc = float(roc_auc_score(y_true, y_score)) if len(np.unique(y_true)) == 2 else None
    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, zero_division=0)) if tamp_m.any() else None
    f1 = float(f1_score(y_true, y_pred, zero_division=0)) if tamp_m.any() else None

    c_s = f'%{spec*100:5.1f}' if spec is not None else '  -  '
    t_s = f'%{rec*100:5.1f}' if rec is not None else '  -  '
    a_s = f'{auc:.4f}' if auc is not None else '  -   '
    print(f'  📌 {label:38s} -> Temiz:{c_s} | Kirli:{t_s} | Acc:%{acc*100:5.1f} | AUC:{a_s}', flush=True)
    return {
        'threshold': round(float(th), 4),
        'n_total': int(len(y_true)),
        'clean_specificity': round(spec, 4) if spec is not None else None,
        'copy_move_recall': round(cm_r, 4) if cm_r is not None else None,
        'splicing_recall': round(sp_r, 4) if sp_r is not None else None,
        'tampered_recall': round(rec, 4) if rec is not None else None,
        'accuracy': round(acc, 4),
        'precision': round(prec, 4) if prec is not None else None,
        'f1_score': round(f1, 4) if f1 is not None else None,
        'roc_auc': round(auc, 4) if auc is not None else None,
    }

eval_model = load_best_v5_model()
inp_sz = 512 if IS_KAGGLE else 256
cal_per_fmt = 600 if IS_KAGGLE else 6
test_max = 2400 if IS_KAGGLE else 12

print('🎯 Çok-Formatlı Kalibrasyon (Hedef Temiz Özgüllüğü >= %92)...', flush=True)
cal_clean_scores = []
for fmt in ('jpeg_q90', 'png', 'jpeg_q75', 'whatsapp'):
    sc_c, y_c, _ = evaluate_dl_tta_on_samples(eval_model, CAL_SAMPLES, max_count=cal_per_fmt, input_size=inp_sz, eval_format_mode=fmt)
    clean_part = sc_c[y_c == 0]
    if clean_part.size > 0:
        cal_clean_scores.append(clean_part)

all_cal_clean = np.concatenate(cal_clean_scores) if cal_clean_scores else np.array([0.5])
dl_threshold = float(np.clip(np.quantile(all_cal_clean, 0.92) + 1e-4, 0.20, 0.90))
print(f'✅ Seçilen V5 Eşik (dl_only_threshold): {dl_threshold:.4f}', flush=True)

report_out: Dict[str, Any] = {'dl_only_threshold': round(dl_threshold, 4), 'zeroshot_judges': {}}

CASIA_TEST = [s for s in TEST_SAMPLES if s.dataset_name == 'CASIA_v2']
MAIN_TEST = [s for s in TEST_SAMPLES if s.dataset_name in ('DEFACTO', 'COCO_Clean', 'CoMoFoD')]
IMD_TEST = [s for s in TEST_SAMPLES if s.dataset_name == 'IMD2020']
FLICKR_TEST = [s for s in TEST_SAMPLES if s.dataset_name == 'Flickr30k']

print('\\n📊 [V5 BAĞIMSIZ TEST RAPORU]', flush=True)
if CASIA_TEST:
    sc_c, y_c, mt_c = evaluate_dl_tta_on_samples(eval_model, CASIA_TEST, max_count=test_max, input_size=inp_sz, eval_format_mode='jpeg_q90')
    report_out['casia_v2_test_jpeg_q90'] = summarize_scores(y_c, sc_c, mt_c, dl_threshold, 'CASIA v2 Test (JPEG Q90)')
    sc_cr, y_cr, mt_cr = evaluate_dl_tta_on_samples(eval_model, CASIA_TEST, max_count=test_max, input_size=inp_sz, eval_format_mode=None)
    report_out['casia_v2_test_raw'] = summarize_scores(y_cr, sc_cr, mt_cr, dl_threshold, 'CASIA v2 Test (Doğal Ham)')

if MAIN_TEST:
    sc_m, y_m, mt_m = evaluate_dl_tta_on_samples(eval_model, MAIN_TEST, max_count=test_max, input_size=inp_sz, eval_format_mode='jpeg_q90')
    report_out['main_test_jpeg_q90'] = summarize_scores(y_m, sc_m, mt_m, dl_threshold, 'DEFACTO+COCO+CoMoFoD (Q90)')

if IMD_TEST:
    sc_i, y_i, mt_i = evaluate_dl_tta_on_samples(eval_model, IMD_TEST, max_count=len(IMD_TEST), input_size=inp_sz, eval_format_mode=None)
    report_out['imd2020_test_single'] = summarize_scores(y_i, sc_i, mt_i, dl_threshold, 'IMD2020 Test (Tek 512)')
    if IS_KAGGLE:
        sc_i6, y_i6, mt_i6 = evaluate_6pass_center_on_samples(eval_model, IMD_TEST, input_size=inp_sz)
        report_out['imd2020_test_6pass'] = summarize_scores(y_i6, sc_i6, mt_i6, dl_threshold, 'IMD2020 Test (6-Geçiş Merkez)')

if FLICKR_TEST:
    sc_fl, y_fl, mt_fl = evaluate_dl_tta_on_samples(eval_model, FLICKR_TEST, max_count=min(2000, len(FLICKR_TEST)), input_size=inp_sz, eval_format_mode=None)
    report_out['flickr30k_test_clean'] = summarize_scores(y_fl, sc_fl, mt_fl, dl_threshold, 'Flickr30k Test (Temiz)')

if ZEROSHOT_JUDGES:
    print('\\n⚖️ [SAF ZERO-SHOT HAKEMLER — EĞİTİME HİÇ GİRMEDİ]', flush=True)
    for j_name, j_samples in ZEROSHOT_JUDGES.items():
        sc_j, y_j, mt_j = evaluate_dl_tta_on_samples(eval_model, j_samples, max_count=len(j_samples), input_size=inp_sz, eval_format_mode=None)
        j_rep = {'single_scale': summarize_scores(y_j, sc_j, mt_j, dl_threshold, f'{j_name} (Tek 512)')}
        if IS_KAGGLE:
            sc_j6, y_j6, mt_j6 = evaluate_6pass_center_on_samples(eval_model, j_samples, input_size=inp_sz)
            j_rep['6pass_center'] = summarize_scores(y_j6, sc_j6, mt_j6, dl_threshold, f'{j_name} (6-Geçiş Merkez)')
        report_out['zeroshot_judges'][j_name] = j_rep

cal_json_path = OUTPUT_DIR / 'forensivision_v5_calibration.json'
cal_json_path.write_text(json.dumps(report_out, indent=2, ensure_ascii=False), encoding='utf-8')
print(f'\\n💾 ForensiVision V5 Raporu kaydedildi: {cal_json_path}', flush=True)
"""


def build_v5_notebook_file(out_path: str | Path = "notebooks/forensivision_v5_kaggle_training.ipynb") -> Path:
    """Hücre bloklarını ve V4/V5 model kaynağını birleştirerek V5 Kaggle eğitim notebook'unu (.ipynb) üretir."""
    import sys
    if str(Path(__file__).resolve().parent) not in sys.path:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
    cell_5_full = _read_model_and_v4_loss_source()

    def make_cell(cell_type: str, src: str) -> dict:
        """Metni belirtilen türde ('code' veya 'markdown') Jupyter hücresine dönüştürür."""
        lines = [line + "\n" for line in src.strip().splitlines()]
        if lines:
            lines[-1] = lines[-1].rstrip("\n")
        cell: dict = {"cell_type": cell_type, "metadata": {}, "source": lines}
        if cell_type == "code":
            cell["execution_count"] = None
            cell["outputs"] = []
        return cell

    nb = {
        "cells": [
            make_cell("markdown", CELL_1_MD),
            make_cell("code", CELL_2_SETUP),
            make_cell("code", CELL_3_INDEXER),
            make_cell("code", CELL_4_AUGMENT),
            make_cell("code", cell_5_full),
            make_cell("code", CELL_6_TRAIN),
            make_cell("code", CELL_7_RUN),
            make_cell("code", CELL_8_CALIBRATE),
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11.0"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(nb, indent=2, ensure_ascii=False), encoding="utf-8")
    return p


if __name__ == "__main__":
    saved = build_v5_notebook_file()
    print(f"Created Kaggle v5 notebook at: {saved}")
