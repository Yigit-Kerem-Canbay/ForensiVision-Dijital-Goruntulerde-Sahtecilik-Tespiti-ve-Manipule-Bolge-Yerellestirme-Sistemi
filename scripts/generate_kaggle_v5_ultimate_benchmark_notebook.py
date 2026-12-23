"""
ForensiVision v5 — Gece Boyu (~49.447 Sıfır-Sızıntılı Değerlendirme) Nihai Üretim Stres Testi Üreticisi.

Bu betik çalıştırıldığında `notebooks/forensivision_v5_ultimate_benchmark.ipynb` dosyasını üretir.
Şampiyon `forensivision_v5_best.pt` modelini **6-Geçişli Merkez Örtüşmeli (`Global 512 + 4 Köşe + 1 Merkez 1024px`)
+ Hann Dikişsiz Harita Birleştirmeli** üretim motoruyla:
  - Bölüm A (~25.447 görsel): 9 farklı sıfır-sızıntılı veri seti (3 saf Zero-Shot hakem dahil),
  - Bölüm B (24.000 değerlendirme): 4.000 dengeli görsel × 6 gerçek dünya kanal/format varyasyonu
    (PNG, JPEG Q90, JPEG Q75, WhatsApp, WebP Q80, Masum Düzenleme/Kırpma)
üzerinde çift GPU (güvenli DataParallel + tek GPU geri dönüşlü) ile test eder.
"""

from __future__ import annotations

import json
from pathlib import Path


CELL_1_MD = """# 🏆 ForensiVision v5 — ~49.447 Sıfır-Sızıntılı Nihai Üretim & Stres Benchmarkı

Bu notebook, şampiyon **`forensivision_v5_best.pt`** modelini gerçek dünyadaki **üretim motoruyla (`6-Geçişli Merkez Örtüşmeli: Global 512 + 4 Köşe + 1 Merkez 1024px + Hann Dikişsiz Birleştirme`)** gece boyu kapsamlı sınava sokar:

- **Bölüm A (~25.447 Sıfır-Sızıntılı Tekil Görsel):**
  - *Saf Zero-Shot Hakemler (Eğitime hiç girmedi):* `Columbia` (`363`), `COVERAGE` (`200`), `MICC-F2000` (`2.000`).
  - *Yeni Setlerin Hiç Görülmemiş TEST Bölmesi:* `IMD2020_TEST` (`~426`), `Flickr30k_TEST` (`~6.337`).
  - *Mevcut 4 Setin Hiç Görülmemiş TEST Bölmesi:* `CASIA_v2_TEST` (`1.271`), `CoMoFoD_TEST` (`850`), `DEFACTO_TEST` (`6.000` katmanlı: `1.826 CM + 4.174 Splicing`), `COCO_Clean_TEST` (`8.000`).
- **Bölüm B (6 Gerçek Dünya Kanal / Format Stres Testi — `4.000` dengeli görsel × 6 = `24.000` değerlendirme):**
  - `Kayıpsız PNG`, `JPEG Q90`, `JPEG Q75`, `WhatsApp (0.8x + Q75)`, `Instagram/WebP Q80`, `Masum Düzenleme (Parlaklık/Kontrast + %10 Kırpma + Q88)`.
- **Çıktı & Güvenlik:** Her veri seti ve her kanal bittikçe `/kaggle/working/v5_ultimate_benchmark_report.json` artımlı kaydedilir (`10.8 saat` güvenlik sigortası)."""


def _read_model_source() -> str:
    """`src/forensivision/models/forensivision_v2.py` dosyasını bağımsız olarak gömmek üzere okur."""
    m_path = Path("src/forensivision/models/forensivision_v2.py")
    m_code = m_path.read_text(encoding="utf-8")
    return m_code.replace("from __future__ import annotations", "").strip()


def build_cell_2_setup() -> str:
    """Donanım kurulumu, üretim eşikleri ve ForensiVisionV2Net model kaynağını içeren 2. hücreyi oluşturur."""
    model_src = _read_model_source()
    header = """# 1. Donanım, Ortam, Eşikler ve ForensiVisionV2Net Mimarisi
import os
import re
import json
import time
import hashlib
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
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

OUTPUT_DIR = Path('/kaggle/working') if IS_KAGGLE else Path('data/output')
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_PATH = OUTPUT_DIR / 'v5_ultimate_benchmark_report.json'

TH_BALANCED = 0.4760   # V5 6-Geçişli @%92 Temiz Özgüllüğü eşiği
TH_STRICT = 0.5299     # V5 6-Geçişli @%95 Temiz Özgüllüğü sıkı eşiği
PRODUCTION_THRESHOLDS = [TH_BALANCED, TH_STRICT]
MAX_SESSION_HOURS = 10.8

print(f'🚀 Ortam        : {"Kaggle Cloud" if IS_KAGGLE else "Yerel Bilgisayar (Duman Testi)"}', flush=True)
print(f'🚀 Cihaz        : {DEVICE} (GPU Sayısı: {NUM_GPUS}, AMP: {USE_AMP})', flush=True)
if USE_AMP:
    for g_idx in range(NUM_GPUS):
        print(f'   GPU [{g_idx}]      : {torch.cuda.get_device_name(g_idx)}', flush=True)
    torch.backends.cudnn.benchmark = True
"""
    return f"{header}\n{model_src}"


CELL_3_SCANNER = """# 2. Ağırlık Bulucu & V5 Sıfır-Sızıntılı Envanter Tarayıcısı
@dataclass
class BenchSample:
    image_path: str
    mask_path: Optional[str]
    source_mask_path: Optional[str]
    is_tampered: int          # 0: Temiz, 1: Kirli
    manip_type: str           # 'authentic' | 'copy_move' | 'splicing' | 'photoshop_mixed'
    dataset_name: str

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

def find_v5_weights() -> Path:
    roots = [Path('/kaggle/input'), Path('/kaggle/working')] if IS_KAGGLE else [Path('models/v5_trained')]
    for r_base in roots:
        if not r_base.exists():
            continue
        for r_root, _, r_files in os.walk(str(r_base)):
            if 'forensivision_v5_best.pt' in r_files:
                chosen = Path(r_root) / 'forensivision_v5_best.pt'
                size_mb = chosen.stat().st_size / (1024.0 * 1024.0)
                print(f'📦 Seçilen V5 ağırlığı: {chosen} ({size_mb:.2f} MB)', flush=True)
                return chosen
    raise FileNotFoundError('❌ forensivision_v5_best.pt bulunamadı! V5 çıktı datasetini veya notebook çıktısını bağlayın.')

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

def scan_v5_ultimate_inventory(input_base: Path) -> Tuple[Dict[str, List[BenchSample]], List[BenchSample]]:
    t0 = time.time()
    ds_map: Dict[str, List[BenchSample]] = {}
    scenes = {k: set() for k in ('train', 'val', 'calibration', 'test')}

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

        casia_gt_map: Dict[str, str] = {}
        for root_dir in existing_roots:
            for root, _, files in os.walk(str(root_dir)):
                if not files:
                    continue
                rl = root.lower()
                folder_l = Path(root).name.lower()
                if 'casia' in rl and any(k in folder_l for k in ('gt', 'groundtruth', 'mask')):
                    for fn in files:
                        if os.path.splitext(fn)[1].lower() in IMAGE_EXTS:
                            stem_l = os.path.splitext(fn)[0].lower()
                            casia_gt_map[re.sub(r'_gt$', '', stem_l)] = os.path.join(root, fn)

        for name in ('CASIA_v2_TEST', 'CoMoFoD_TEST', 'DEFACTO_TEST', 'COCO_Clean_TEST'):
            ds_map[name] = []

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
                        scenes[sp].add(scene_id)
                        if sp != 'test':
                            continue
                        img_p = os.path.join(root, fn)
                        if tcode == 'O':
                            ds_map['CoMoFoD_TEST'].append(BenchSample(img_p, None, None, 0, 'authentic', 'CoMoFoD_TEST'))
                        else:
                            mp = b_masks.get(gid)
                            if mp:
                                ds_map['CoMoFoD_TEST'].append(BenchSample(img_p, mp, None, 1, 'copy_move', 'CoMoFoD_TEST'))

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
                        scenes[sp].add(scene_id)
                        if sp != 'test':
                            continue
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
                        ds_map['DEFACTO_TEST'].append(BenchSample(os.path.join(root, fn), pm_path, dm_path, 1, m_type, 'DEFACTO_TEST'))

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
                        scenes[sp].add(scene_id)
                        if sp != 'test':
                            continue
                        if is_au_dir or st_l.startswith('au_'):
                            ds_map['CASIA_v2_TEST'].append(BenchSample(img_p, None, None, 0, 'authentic', 'CASIA_v2_TEST'))
                        elif is_tp_dir or st_l.startswith('tp_'):
                            gt_p = casia_gt_map.get(st_l)
                            if not gt_p:
                                continue
                            m_type = 'splicing' if '_d_' in st_l else 'copy_move'
                            ds_map['CASIA_v2_TEST'].append(BenchSample(img_p, gt_p, None, 1, m_type, 'CASIA_v2_TEST'))

                elif ('train2017' in rl or 'val2017' in rl or 'test2017' in rl) and 'defacto' not in rl and 'annot' not in rl:
                    for fn in files:
                        if not fn.lower().endswith(('.jpg', '.jpeg', '.png')):
                            continue
                        st = os.path.splitext(fn)[0]
                        cm = COCO_12_RE.search(st)
                        scene_id = f'coco_{cm.group(1)}' if cm else f'clean_{st}'
                        sp = deterministic_split(scene_id)
                        scenes[sp].add(scene_id)
                        if sp != 'test':
                            continue
                        ds_map['COCO_Clean_TEST'].append(BenchSample(os.path.join(root, fn), None, None, 0, 'authentic', 'COCO_Clean_TEST'))

        # DEFACTO_TEST ve COCO_Clean_TEST katmanlı sınırlandırma (6.000 DEFACTO + 8.000 COCO)
        rng_cap = random.Random(SEED + 202)
        if ds_map['DEFACTO_TEST']:
            def_cm = [x for x in ds_map['DEFACTO_TEST'] if x.manip_type == 'copy_move']
            def_sp = [x for x in ds_map['DEFACTO_TEST'] if x.manip_type == 'splicing']
            rng_cap.shuffle(def_sp)
            ds_map['DEFACTO_TEST'] = def_cm + def_sp[:max(0, 6000 - len(def_cm))]
        if len(ds_map['COCO_Clean_TEST']) > 8000:
            rng_cap.shuffle(ds_map['COCO_Clean_TEST'])
            ds_map['COCO_Clean_TEST'] = ds_map['COCO_Clean_TEST'][:8000]

        # IMD2020_TEST (V5 ile birebir %70 train / %10 val / %20 test kilidi)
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
            imd_test: List[BenchSample] = []
            auth_dir = imd_base / 'Authentic'
            if auth_dir.exists():
                for fn in sorted(os.listdir(str(auth_dir))):
                    if os.path.splitext(fn)[1].lower() in IMAGE_EXTS:
                        stem_l = os.path.splitext(fn)[0].lower()
                        m = re.match(r'^(\\d+)', stem_l)
                        scene_id = f'imd_{m.group(1)}' if m else f'imd_{stem_l}'
                        sp = deterministic_split_custom(scene_id, 0.70, 0.10)
                        scenes[sp].add(scene_id)
                        if sp == 'test':
                            imd_test.append(BenchSample(str(auth_dir / fn), None, None, 0, 'authentic', 'IMD2020_TEST'))
            fake_dir = imd_base / 'img'
            if fake_dir.exists():
                for fn in sorted(os.listdir(str(fake_dir))):
                    if os.path.splitext(fn)[1].lower() in IMAGE_EXTS:
                        stem_l = os.path.splitext(fn)[0].lower()
                        m = re.match(r'^(\\d+)', stem_l)
                        scene_id = f'imd_{m.group(1)}' if m else f'imd_{stem_l}'
                        sp = deterministic_split_custom(scene_id, 0.70, 0.10)
                        scenes[sp].add(scene_id)
                        if sp == 'test':
                            mp = imd_mask_map.get(stem_l) or imd_mask_map.get(re.sub(r'_fake$', '', stem_l))
                            imd_test.append(BenchSample(str(fake_dir / fn), mp, None, 1, 'photoshop_mixed', 'IMD2020_TEST'))
            if imd_test:
                ds_map['IMD2020_TEST'] = imd_test

        # Flickr30k_TEST (%80 train / %20 test)
        r_flk = find_dataset_root(input_base, ['adityajn105/flickr30k', 'flickr30k'])
        if r_flk is not None:
            flk_dir = r_flk / 'Images' / 'flickr30k_images'
            if not flk_dir.exists():
                flk_dir = r_flk / 'flickr30k_images'
            if flk_dir.exists():
                flk_test: List[BenchSample] = []
                for fn in sorted(os.listdir(str(flk_dir))):
                    if os.path.splitext(fn)[1].lower() in IMAGE_EXTS:
                        stem_l = os.path.splitext(fn)[0].lower()
                        scene_id = f'flickr_{stem_l}'
                        sp = deterministic_split_custom(scene_id, 0.80, 0.0)
                        scenes[sp].add(scene_id)
                        if sp == 'test':
                            flk_test.append(BenchSample(str(flk_dir / fn), None, None, 0, 'authentic', 'Flickr30k_TEST'))
                if flk_test:
                    ds_map['Flickr30k_TEST'] = flk_test

        # Saf Zero-Shot Hakemler
        r_col = find_dataset_root(input_base, ['shriya0/columbia', 'columbia'])
        if r_col is not None:
            col_items: List[BenchSample] = []
            for root, dirs, files in os.walk(str(r_col)):
                dirs[:] = [d for d in dirs if 'edgemask' not in d.lower()]
                if 'edgemask' in root.lower():
                    continue
                fl = Path(root).name.lower()
                if fl == '4cam_auth':
                    for fn in sorted(files):
                        if os.path.splitext(fn)[1].lower() in IMAGE_EXTS:
                            col_items.append(BenchSample(os.path.join(root, fn), None, None, 0, 'authentic', 'Columbia'))
                elif fl == '4cam_splc':
                    for fn in sorted(files):
                        if os.path.splitext(fn)[1].lower() in IMAGE_EXTS:
                            col_items.append(BenchSample(os.path.join(root, fn), None, None, 1, 'splicing', 'Columbia'))
            if col_items:
                ds_map['Columbia'] = col_items

        r_cov = find_dataset_root(input_base, ['ma7moud3tef/coverage', 'coverage'])
        if r_cov is not None:
            cov_items: List[BenchSample] = []
            for fn in sorted(os.listdir(str(r_cov))):
                if os.path.splitext(fn)[1].lower() in IMAGE_EXTS:
                    st_l = os.path.splitext(fn)[0].lower()
                    is_t = 1 if st_l.endswith('t') else 0
                    cov_items.append(BenchSample(str(r_cov / fn), None, None, is_t, 'copy_move' if is_t else 'authentic', 'COVERAGE'))
            if cov_items:
                ds_map['COVERAGE'] = cov_items

        r_micc = find_dataset_root(input_base, ['manas29/micc-f2000', 'micc-f2000'])
        if r_micc is not None:
            micc_dir = r_micc / 'MICC-F2000' if (r_micc / 'MICC-F2000').exists() else r_micc
            gt_txt = micc_dir / 'groundtruthDB_2000.txt'
            micc_items: List[BenchSample] = []
            if gt_txt.exists():
                for line in gt_txt.read_text(encoding='utf-8', errors='ignore').splitlines():
                    parts = re.split(r'[\\s,;]+', line.strip())
                    if len(parts) < 2 or parts[1] not in ('0', '1'):
                        continue
                    fp = micc_dir / parts[0]
                    if fp.exists():
                        lbl = int(parts[1])
                        micc_items.append(BenchSample(str(fp), None, None, lbl, 'copy_move' if lbl else 'authentic', 'MICC-F2000'))
            if micc_items:
                ds_map['MICC-F2000'] = micc_items

        for k1 in scenes:
            for k2 in scenes:
                if k1 < k2:
                    inter = len(scenes[k1].intersection(scenes[k2]))
                    assert inter == 0, f'SAHNE SIZINTISI: {k1} vs {k2} = {inter}'

        # Bölüm B Kanal Stres Havuzu (4.000 dengeli: 2.000 Temiz + 1.000 Montaj + 1.000 CM)
        rng_p = random.Random(SEED + 909)
        pool_clean = list(ds_map.get('Flickr30k_TEST', []) + ds_map.get('COCO_Clean_TEST', []) + [x for x in ds_map.get('CASIA_v2_TEST', []) if x.is_tampered == 0])
        pool_sp = list(
            [x for x in ds_map.get('CASIA_v2_TEST', []) if x.manip_type == 'splicing']
            + [x for x in ds_map.get('DEFACTO_TEST', []) if x.manip_type == 'splicing']
            + [x for x in ds_map.get('Columbia', []) if x.is_tampered == 1]
            + [x for x in ds_map.get('IMD2020_TEST', []) if x.is_tampered == 1]
        )
        pool_cm = list(
            [x for x in ds_map.get('CASIA_v2_TEST', []) if x.manip_type == 'copy_move']
            + [x for x in ds_map.get('CoMoFoD_TEST', []) if x.manip_type == 'copy_move']
            + [x for x in ds_map.get('DEFACTO_TEST', []) if x.manip_type == 'copy_move']
            + [x for x in ds_map.get('MICC-F2000', []) if x.is_tampered == 1]
            + [x for x in ds_map.get('COVERAGE', []) if x.is_tampered == 1]
        )
        rng_p.shuffle(pool_clean); rng_p.shuffle(pool_sp); rng_p.shuffle(pool_cm)
        stress_pool = pool_clean[:2000] + pool_sp[:1000] + pool_cm[:1000]
    else:
        # Yerel duman testi
        loc_items: List[BenchSample] = []
        clean_dir = Path('data/real_world_test/raw_clean')
        sp_dir = Path('data/real_world_test/manipulated/splicing')
        cm_dir = Path('data/real_world_test/manipulated/copy_move')
        sp_m = Path('data/real_world_test/masks/splicing')
        cm_m = Path('data/real_world_test/masks/copy_move')
        if clean_dir.exists():
            for p in sorted(clean_dir.glob('*'))[:4]:
                if p.suffix.lower() in IMAGE_EXTS:
                    loc_items.append(BenchSample(str(p), None, None, 0, 'authentic', 'Local_Smoke'))
        if sp_dir.exists():
            for p in sorted(sp_dir.glob('*'))[:4]:
                if p.suffix.lower() in IMAGE_EXTS:
                    mp = str(sp_m / f'{p.stem}.png') if (sp_m / f'{p.stem}.png').exists() else None
                    loc_items.append(BenchSample(str(p), mp, None, 1, 'splicing', 'Local_Smoke'))
        if cm_dir.exists():
            for p in sorted(cm_dir.glob('*'))[:4]:
                if p.suffix.lower() in IMAGE_EXTS:
                    mp = str(cm_m / f'{p.stem}.png') if (cm_m / f'{p.stem}.png').exists() else None
                    loc_items.append(BenchSample(str(p), mp, None, 1, 'copy_move', 'Local_Smoke'))
        if loc_items:
            ds_map['Local_Smoke'] = loc_items
        stress_pool = loc_items[:6]

    ds_map = {k: v for k, v in ds_map.items() if v}
    print(f'✅ Tarama tamamlandı ({time.time() - t0:.2f} sn) — Sahne Sızıntısı: 0', flush=True)
    return ds_map, stress_pool

WEIGHTS_PATH = find_v5_weights()
DATASETS, STRESS_POOL = scan_v5_ultimate_inventory(Path('/kaggle/input'))

EVAL_ORDER = [
    'COVERAGE',
    'Columbia',
    'MICC-F2000',
    'IMD2020_TEST',
    'CASIA_v2_TEST',
    'CoMoFoD_TEST',
    'DEFACTO_TEST',
    'Flickr30k_TEST',
    'COCO_Clean_TEST',
    'Local_Smoke',
]
ORDERED_NAMES = [n for n in EVAL_ORDER if n in DATASETS] + [n for n in DATASETS if n not in EVAL_ORDER]

print('\\n📋 BÖLÜM A ENVANTERİ (6-Geçişli Üretim Testi):', flush=True)
tot_a = 0
for n in ORDERED_NAMES:
    lst = DATASETS[n]
    tot_a += len(lst)
    c_au = sum(1 for x in lst if x.is_tampered == 0)
    c_tp = sum(1 for x in lst if x.is_tampered == 1)
    print(f'  {n:<18} | Temiz: {c_au:>6,} | Kirli: {c_tp:>6,} | Toplam: {len(lst):>6,}', flush=True)
print(f'  BÖLÜM A TOPLAM     | {tot_a:,} tekil görsel', flush=True)
print(f'  BÖLÜM B HAVUZU     | {len(STRESS_POOL):,} görsel × 6 kanal = {len(STRESS_POOL)*6:,} değerlendirme', flush=True)
"""


CELL_4_ENGINE = """# 3. 6-Geçişli Merkez Örtüşmeli + Hann Dikişsiz Motor & Çift GPU Yürütücü
def safe_imread(path: str, flags: int = cv2.IMREAD_COLOR) -> Optional[np.ndarray]:
    try:
        data = np.fromfile(path, dtype=np.uint8)
        if data.size == 0:
            return None
        return cv2.imdecode(data, flags)
    except Exception:
        return None

def smart_letterbox_to_square(
    img: np.ndarray,
    mask: Optional[np.ndarray] = None,
    target_size: int = 512,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Tuple[int, int, int, int]]:
    \"\"\"BÜYÜTMESİZ (No-Upscale) Akıllı Letterbox — daima 4 değer döndürür.\"\"\"
    h, w = img.shape[:2]
    if mask is None:
        mask = np.zeros((h, w), dtype=np.uint8)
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
        return img_r, mask_r, np.full((target_size, target_size), 255, dtype=np.uint8), (0, 0, target_size, target_size)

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
    return img_sq, mask_sq, valid_sq, (left, top, new_w, new_h)

def apply_channel_variation(img_bgr: np.ndarray, channel: str, idx_seed: int) -> np.ndarray:
    out = img_bgr
    h, w = out.shape[:2]
    if channel == 'png':
        ok, buf = cv2.imencode('.png', out)
        if ok: out = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    elif channel == 'jpeg_q90':
        ok, buf = cv2.imencode('.jpg', out, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        if ok: out = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    elif channel == 'jpeg_q75':
        ok, buf = cv2.imencode('.jpg', out, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
        if ok: out = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    elif channel == 'whatsapp':
        small = cv2.resize(out, (max(64, int(w * 0.80)), max(64, int(h * 0.80))), interpolation=cv2.INTER_AREA)
        out = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
        ok, buf = cv2.imencode('.jpg', out, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
        if ok: out = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    elif channel == 'webp_q80':
        ok, buf = cv2.imencode('.webp', out, [int(cv2.IMWRITE_WEBP_QUALITY), 80])
        if ok: out = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    elif channel == 'benign_edit':
        rng = random.Random(SEED + idx_seed)
        # %10 merkez kırpma + hafif parlaklık/kontrast (±%8) + JPEG Q88
        dy, dx = max(0, int(h * 0.05)), max(0, int(w * 0.05))
        if h - 2 * dy >= 64 and w - 2 * dx >= 64:
            out = out[dy:h - dy, dx:w - dx]
        alpha = rng.uniform(0.92, 1.08)
        beta = rng.uniform(-8.0, 8.0)
        out = np.clip(out.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
        ok, buf = cv2.imencode('.jpg', out, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        if ok: out = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return out

def _make_2d_blend_window(size: int = 512, min_floor: float = 0.15) -> np.ndarray:
    w1d = np.maximum(np.hanning(size).astype(np.float32), min_floor)
    w2d = np.outer(w1d, w1d)
    return w2d / float(w2d.max())

MANIP_TO_CODE = {'authentic': 0, 'copy_move': 1, 'splicing': 2, 'photoshop_mixed': 3}

class SixPassDataset(Dataset):
    def __init__(self, samples: List[BenchSample], input_size: int = 512, channel: str = 'raw') -> None:
        self.samples = samples
        self.input_size = input_size
        self.channel = channel

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        s = self.samples[idx]
        img = safe_imread(s.image_path, cv2.IMREAD_COLOR)
        if img is None:
            img = np.full((self.input_size, self.input_size, 3), 128, dtype=np.uint8)
        elif self.channel != 'raw':
            img = apply_channel_variation(img, self.channel, idx)

        h, w = img.shape[:2]
        g_sq, _, g_v, (gx0, gy0, gw, gh) = smart_letterbox_to_square(img, None, target_size=self.input_size)

        if max(h, w) > 1024:
            sc = 1024.0 / float(max(h, w))
            mh, mw = max(64, int(round(h * sc))), max(64, int(round(w * sc)))
            med_img = cv2.resize(img, (mw, mh), interpolation=cv2.INTER_AREA)
        else:
            med_img, mh, mw = img, h, w

        coords = [
            (0, 0),
            (max(0, mw - self.input_size), 0),
            (0, max(0, mh - self.input_size)),
            (max(0, mw - self.input_size), max(0, mh - self.input_size)),
            (max(0, (mw - self.input_size) // 2), max(0, (mh - self.input_size) // 2)),
        ]

        x_6, v_6 = [], []
        tile_boxes: List[Tuple[int, int, int, int]] = []
        rgb_g = cv2.cvtColor(g_sq, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        x_6.append(torch.from_numpy(rgb_g).permute(2, 0, 1).contiguous())
        v_6.append(torch.from_numpy((g_v > 127).astype(np.float32)).unsqueeze(0).contiguous())

        for x0, y0 in coords:
            y1 = min(mh, y0 + self.input_size)
            x1 = min(mw, x0 + self.input_size)
            crop = med_img[y0:y1, x0:x1]
            c_sq, _, c_v, _ = smart_letterbox_to_square(crop, None, target_size=self.input_size)
            rgb_c = cv2.cvtColor(c_sq, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            x_6.append(torch.from_numpy(rgb_c).permute(2, 0, 1).contiguous())
            v_6.append(torch.from_numpy((c_v > 127).astype(np.float32)).unsqueeze(0).contiguous())
            tile_boxes.append((x0, y0, x1 - x0, y1 - y0))

        has_mask = 1 if (s.is_tampered == 1 and s.mask_path and self.channel == 'raw') else 0
        mc = MANIP_TO_CODE.get(s.manip_type, 1)
        meta_tensor = torch.tensor([idx, has_mask, s.is_tampered, mc, mh, mw, gx0, gy0, gw, gh], dtype=torch.long)
        boxes_tensor = torch.tensor(tile_boxes, dtype=torch.long)
        return torch.stack(x_6, dim=0), torch.stack(v_6, dim=0), meta_tensor, boxes_tensor

INPUT_SIZE = 512
base_model = ForensiVisionV2Net(pretrained_backbone=False).to(DEVICE)
ckpt_obj = torch.load(WEIGHTS_PATH, map_location=DEVICE)
state_d = ckpt_obj['model_state'] if (isinstance(ckpt_obj, dict) and 'model_state' in ckpt_obj) else ckpt_obj
base_model.load_state_dict(state_d, strict=True)
base_model.eval()
print('✅ ForensiVisionV2Net (V5) ağırlıkları strict=True ile yüklendi.', flush=True)

eval_model: nn.Module = base_model
if IS_KAGGLE and NUM_GPUS >= 2:
    try:
        dp_model = nn.DataParallel(base_model)
        with torch.no_grad():
            dx = torch.randn(12, 3, INPUT_SIZE, INPUT_SIZE, device=DEVICE)
            dv = torch.ones(12, 1, INPUT_SIZE, INPUT_SIZE, device=DEVICE)
            with torch.amp.autocast('cuda', enabled=USE_AMP):
                _ = dp_model(dx, valid_mask=dv)
        eval_model = dp_model
        IMG_BATCH = 8   # 8 × 6 = 48 pencere/adım
        print(f'⚡ Çift GPU DataParallel doğrulandı! Görsel Batch: {IMG_BATCH} (48 pencere/adım)', flush=True)
    except Exception as e:
        print(f'⚠️ DataParallel testi başarısız ({e}) — Tek GPU moduna geçiliyor.', flush=True)
        eval_model = base_model
        IMG_BATCH = 4
elif USE_AMP:
    IMG_BATCH = 4
else:
    IMG_BATCH = 1

NUM_WORKERS = 4 if IS_KAGGLE else 0
BLEND_WIN = _make_2d_blend_window(INPUT_SIZE, min_floor=0.15)
K5 = max(1, (INPUT_SIZE * INPUT_SIZE) // 20)
SESSION_T0 = time.time()

def compute_metrics(y_true: np.ndarray, y_score: np.ndarray, mtypes: np.ndarray, th: float) -> Dict[str, Any]:
    y_pred = (y_score >= th).astype(np.int32)
    au_m, cm_m, sp_m, ps_m = (mtypes == 0), (mtypes == 1), (mtypes == 2), (mtypes == 3)
    tp_m = (y_true == 1)
    n_c, n_t = int(au_m.sum()), int(tp_m.sum())
    c_ok = int((y_pred[au_m] == 0).sum()) if n_c else 0
    t_ok = int((y_pred[tp_m] == 1).sum()) if n_t else 0
    out: Dict[str, Any] = {
        'threshold': round(float(th), 4),
        'n_total': int(len(y_true)),
        'n_clean': n_c,
        'clean_correct': c_ok,
        'clean_specificity': round(float(c_ok / n_c), 4) if n_c else None,
        'n_tampered': n_t,
        'tampered_correct': t_ok,
        'tampered_recall': round(float(t_ok / n_t), 4) if n_t else None,
    }
    if cm_m.any():
        out['copy_move_n'] = int(cm_m.sum())
        out['copy_move_correct'] = int((y_pred[cm_m] == 1).sum())
        out['copy_move_recall'] = round(float((y_pred[cm_m] == 1).mean()), 4)
    if sp_m.any():
        out['splicing_n'] = int(sp_m.sum())
        out['splicing_correct'] = int((y_pred[sp_m] == 1).sum())
        out['splicing_recall'] = round(float((y_pred[sp_m] == 1).mean()), 4)
    if ps_m.any():
        out['photoshop_mixed_n'] = int(ps_m.sum())
        out['photoshop_mixed_correct'] = int((y_pred[ps_m] == 1).sum())
        out['photoshop_mixed_recall'] = round(float((y_pred[ps_m] == 1).mean()), 4)
    if len(np.unique(y_true)) == 2:
        out['roc_auc'] = round(float(roc_auc_score(y_true, y_score)), 4)
        out['accuracy'] = round(float(accuracy_score(y_true, y_pred)), 4)
        out['precision'] = round(float(precision_score(y_true, y_pred, zero_division=0)), 4)
        out['f1_score'] = round(float(f1_score(y_true, y_pred, zero_division=0)), 4)
    else:
        out['accuracy'] = round(float((y_pred == y_true).mean()), 4)
    return out

@torch.no_grad()
def run_6pass_block(samples: List[BenchSample], label: str, channel: str = 'raw') -> Tuple[Dict[str, Any], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ds = SixPassDataset(samples, input_size=INPUT_SIZE, channel=channel)
    loader = DataLoader(ds, batch_size=IMG_BATCH, shuffle=False, num_workers=NUM_WORKERS, pin_memory=False)
    scores_max, scores_blend, targets, mtypes = [], [], [], []
    loc_iou: Dict[str, List[float]] = {'copy_move': [], 'splicing': [], 'photoshop_mixed': []}
    loc_dice: Dict[str, List[float]] = {'copy_move': [], 'splicing': [], 'photoshop_mixed': []}

    tot_b = len(loader)
    log_every = max(1, tot_b // 5)
    t0 = time.time()
    print(f'\\n🚀 Başlatılıyor: {label} ({len(samples):,} görsel × 6 geçiş, {tot_b} batch)...', flush=True)

    for b_i, (x_6, v_6, meta_b, boxes_b) in enumerate(loader):
        bsz = x_6.shape[0]
        xf = x_6.view(bsz * 6, 3, INPUT_SIZE, INPUT_SIZE).to(DEVICE, non_blocking=True)
        vf = v_6.view(bsz * 6, 1, INPUT_SIZE, INPUT_SIZE).to(DEVICE, non_blocking=True)

        with torch.amp.autocast('cuda', enabled=USE_AMP):
            out = eval_model(xf, valid_mask=vf)

        prob_f = (torch.sigmoid(out.mask_logits) * vf).squeeze(1)
        conf_f = (torch.sigmoid(out.confidence_logits) * vf).squeeze(1)
        cls_f = torch.sigmoid(out.cls_logits).view(-1)
        top5_f = torch.topk((prob_f * conf_f).view(bsz * 6, -1), k=K5, dim=1)[0].mean(dim=1)
        dl_6 = (0.55 * cls_f + 0.45 * top5_f).view(bsz, 6).cpu().numpy()

        sc_m = np.max(dl_6, axis=1)
        sc_bl = 0.35 * dl_6[:, 0] + 0.65 * np.max(dl_6[:, 1:], axis=1)
        scores_max.extend(sc_m.tolist())
        scores_blend.extend(sc_bl.tolist())

        meta_np = meta_b.numpy()
        targets.extend(meta_np[:, 2].tolist())
        mtypes.extend(meta_np[:, 3].tolist())

        if (meta_np[:, 1] == 1).any():
            prob_6_np = prob_f.view(bsz, 6, INPUT_SIZE, INPUT_SIZE).cpu().numpy()
            boxes_np = boxes_b.numpy()
            for i in range(bsz):
                s_idx, hm, _, mc_v, mh, mw, gx0, gy0, gw, gh = [int(v) for v in meta_np[i]]
                if hm != 1:
                    continue
                s_obj = samples[s_idx]
                gt_raw = safe_imread(s_obj.mask_path, cv2.IMREAD_GRAYSCALE) if s_obj.mask_path else None
                if gt_raw is None:
                    continue
                if s_obj.source_mask_path:
                    gt_src = safe_imread(s_obj.source_mask_path, cv2.IMREAD_GRAYSCALE)
                    if gt_src is not None and gt_src.shape == gt_raw.shape:
                        gt_raw = np.maximum(gt_raw, gt_src)
                g_up = cv2.resize(prob_6_np[i, 0, gy0:gy0 + gh, gx0:gx0 + gw], (mw, mh), interpolation=cv2.INTER_LINEAR)
                g_num = np.zeros((mh, mw), dtype=np.float32)
                g_den = np.zeros((mh, mw), dtype=np.float32)
                for t_i in range(5):
                    tx0, ty0, tw, th = [int(v) for v in boxes_np[i, t_i]]
                    w_c = BLEND_WIN[:th, :tw]
                    g_num[ty0:ty0 + th, tx0:tx0 + tw] += w_c * prob_6_np[i, t_i + 1, :th, :tw]
                    g_den[ty0:ty0 + th, tx0:tx0 + tw] += w_c
                hann_prob = g_num / np.maximum(g_den, 1e-6)
                pred_bin = ((0.35 * g_up + 0.65 * hann_prob) >= 0.50).astype(np.float32)
                gt_bin = (cv2.resize(gt_raw, (mw, mh), interpolation=cv2.INTER_NEAREST) > 127).astype(np.float32)
                tp_v = float((pred_bin * gt_bin).sum())
                p_v, g_v = float(pred_bin.sum()), float(gt_bin.sum())
                m_key = 'copy_move' if mc_v == 1 else ('splicing' if mc_v == 2 else 'photoshop_mixed')
                loc_iou[m_key].append(tp_v / (p_v + g_v - tp_v + 1e-6))
                loc_dice[m_key].append((2.0 * tp_v) / (p_v + g_v + 1e-6))

        if (b_i + 1) % log_every == 0 or (b_i + 1) == tot_b:
            el = time.time() - t0
            done_i = min(len(samples), (b_i + 1) * IMG_BATCH)
            print(f'   ⏳ {label}: {b_i+1}/{tot_b} batch | {done_i:,}/{len(samples):,} görsel | {done_i/max(el,1e-3):.1f} img/s | {el:.1f}s', flush=True)

    el_blk = time.time() - t0
    y_tr = np.array(targets, dtype=np.int32)
    m_ar = np.array(mtypes, dtype=np.int32)
    sc_max_arr = np.array(scores_max, dtype=np.float64)
    sc_bl_arr = np.array(scores_blend, dtype=np.float64)

    res_blk = {
        'elapsed_sec': round(el_blk, 2),
        'img_per_sec': round(len(samples) / max(el_blk, 1e-3), 2),
        'at_balanced_04760': compute_metrics(y_tr, sc_max_arr, m_ar, TH_BALANCED),
        'at_strict_05299': compute_metrics(y_tr, sc_max_arr, m_ar, TH_STRICT),
        'blend_at_04760': compute_metrics(y_tr, sc_bl_arr, m_ar, TH_BALANCED),
        'localization': {
            k: {'n': len(loc_iou[k]), 'iou': round(float(np.mean(loc_iou[k])), 4), 'dice': round(float(np.mean(loc_dice[k])), 4)}
            for k in loc_iou if loc_iou[k]
        },
    }
    m_s = res_blk['at_strict_05299']
    c_str = f"Temiz:%{m_s['clean_specificity']*100:.1f} ({m_s['clean_correct']}/{m_s['n_clean']})" if m_s['n_clean'] else '-'
    t_str = f"Kirli:%{m_s['tampered_recall']*100:.1f} ({m_s['tampered_correct']}/{m_s['n_tampered']})" if m_s['n_tampered'] else '-'
    a_str = f"AUC:{m_s['roc_auc']:.4f}" if 'roc_auc' in m_s else 'AUC:-'
    print(f'✅ {label} bitti ({el_blk:.1f}s) | [@0.5299] {c_str} | {t_str} | {a_str}', flush=True)
    return res_blk, sc_max_arr, sc_bl_arr, y_tr, m_ar

REPORT: Dict[str, Any] = {
    'model': str(WEIGHTS_PATH),
    'thresholds': {'balanced_92': TH_BALANCED, 'strict_95': TH_STRICT},
    'part_a_datasets': {},
    'part_b_channels': {},
    'summaries': {},
}
RAW_A: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
RAW_B: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

for ds_name in ORDERED_NAMES:
    if (time.time() - SESSION_T0) / 3600.0 >= MAX_SESSION_HOURS:
        print('⏱️ 10.8 saat güvenlik sigortası: Bölüm A erken durduruldu.', flush=True)
        break
    blk, sc_m, _, y_t, m_a = run_6pass_block(DATASETS[ds_name], ds_name, channel='raw')
    REPORT['part_a_datasets'][ds_name] = blk
    RAW_A[ds_name] = (sc_m, y_t, m_a)
    REPORT_PATH.write_text(json.dumps(REPORT, indent=2, ensure_ascii=False), encoding='utf-8')

CHANNELS = [
    ('png', 'Kanal: Kayıpsız PNG'),
    ('jpeg_q90', 'Kanal: Kamera JPEG Q90'),
    ('jpeg_q75', 'Kanal: Sosyal Medya JPEG Q75'),
    ('whatsapp', 'Kanal: WhatsApp (0.8x + Q75)'),
    ('webp_q80', 'Kanal: Instagram / WebP Q80'),
    ('benign_edit', 'Kanal: Masum Düzenleme/Kırpma'),
]
for ch_key, ch_label in CHANNELS:
    if not STRESS_POOL:
        break
    if (time.time() - SESSION_T0) / 3600.0 >= MAX_SESSION_HOURS:
        print('⏱️ 10.8 saat güvenlik sigortası: Bölüm B erken durduruldu.', flush=True)
        break
    blk, sc_m, _, y_t, m_a = run_6pass_block(STRESS_POOL, ch_label, channel=ch_key)
    REPORT['part_b_channels'][ch_key] = blk
    RAW_B[ch_key] = (sc_m, y_t, m_a)
    REPORT_PATH.write_text(json.dumps(REPORT, indent=2, ensure_ascii=False), encoding='utf-8')
"""


CELL_5_REPORT = """# 4. Birleştirilmiş Nihai Özetler ve Üretim Raporu
def summarize_raw_dict(raw_dict: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]], keys: List[str]) -> Optional[Dict[str, Any]]:
    chosen = [k for k in keys if k in raw_dict]
    if not chosen:
        return None
    y_sc = np.concatenate([raw_dict[k][0] for k in chosen])
    y_tr = np.concatenate([raw_dict[k][1] for k in chosen])
    m_ar = np.concatenate([raw_dict[k][2] for k in chosen])
    m_bal = compute_metrics(y_tr, y_sc, m_ar, TH_BALANCED)
    m_str = compute_metrics(y_tr, y_sc, m_ar, TH_STRICT)
    for m in (m_bal, m_str):
        if m['clean_specificity'] is not None and m['tampered_recall'] is not None:
            m['balanced_accuracy'] = round(0.5 * (m['clean_specificity'] + m['tampered_recall']), 4)
    return {'included': chosen, 'at_balanced_04760': m_bal, 'at_strict_05299': m_str}

REPORT['summaries'] = {
    'PURE_ZEROSHOT_JUDGES': summarize_raw_dict(RAW_A, ['Columbia', 'COVERAGE', 'MICC-F2000']),
    'ALL_PART_A_DATASETS': summarize_raw_dict(RAW_A, list(RAW_A.keys())),
    'ALL_PART_B_CHANNELS': summarize_raw_dict(RAW_B, list(RAW_B.keys())),
}
REPORT_PATH.write_text(json.dumps(REPORT, indent=2, ensure_ascii=False), encoding='utf-8')

print('\\n====================================================================================================', flush=True)
print(f'🏆 FORENSIVISION V5 (6-GEÇİŞLİ ÜRETİM MOTORU) — NİHAİ STRES RAPORU (Sıkı Eşik: {TH_STRICT})', flush=True)
print('====================================================================================================', flush=True)
print(f'{\"Kapsam / Veri Seti / Kanal\":<32} | {\"Temiz Doğru\":>20} | {\"Kirli Yakalama\":>20} | {\"AUC\":>7} | {\"Dengeli\":>7}', flush=True)
print('-' * 98, flush=True)

def _print_row(lbl: str, m: Dict[str, Any]):
    cs = f\"%{m['clean_specificity']*100:.1f} ({m['clean_correct']:,}/{m['n_clean']:,})\" if m['n_clean'] else '-'
    ts = f\"%{m['tampered_recall']*100:.1f} ({m['tampered_correct']:,}/{m['n_tampered']:,})\" if m['n_tampered'] else '-'
    aucs = f\"{m['roc_auc']:.4f}\" if 'roc_auc' in m else '-'
    bal = f\"%{0.5*(m['clean_specificity']+m['tampered_recall'])*100:.1f}\" if (m['n_clean'] and m['n_tampered']) else '-'
    print(f'{lbl:<32} | {cs:>20} | {ts:>20} | {aucs:>7} | {bal:>7}', flush=True)

for n in ORDERED_NAMES:
    if n in REPORT['part_a_datasets']:
        _print_row(n, REPORT['part_a_datasets'][n]['at_strict_05299'])

print('-' * 98, flush=True)
for ch_k, ch_d in REPORT['part_b_channels'].items():
    _print_row(f'Kanal: {ch_k}', ch_d['at_strict_05299'])

print('-' * 98, flush=True)
for s_k, s_lbl in (
    ('PURE_ZEROSHOT_JUDGES', 'SAF ZERO-SHOT HAKEMLER'),
    ('ALL_PART_A_DATASETS', 'BÖLÜM A TOPLAM (SIFIR SIZINTI)'),
    ('ALL_PART_B_CHANNELS', 'BÖLÜM B KANAL STRES TOPLAMI'),
):
    blk = REPORT['summaries'].get(s_k)
    if blk:
        _print_row(s_lbl, blk['at_strict_05299'])

print(f'\\n💾 Tam Rapor Kaydedildi: {REPORT_PATH}', flush=True)
"""


def to_nb_cell(cell_type: str, source_text: str) -> dict:
    """Verilen metni belirtilen türde ('code' veya 'markdown') Jupyter hücresine dönüştürür."""
    lines = [ln + "\n" for ln in source_text.splitlines()]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    cell: dict = {"cell_type": cell_type, "metadata": {}, "source": lines}
    if cell_type == "code":
        cell["execution_count"] = None
        cell["outputs"] = []
    return cell


def main() -> None:
    """V5 ~49.4K sıfır-sızıntılı nihai üretim ve stres testi notebook'unu (.ipynb) derleyip diske yazar."""
    cells = [
        to_nb_cell("markdown", CELL_1_MD),
        to_nb_cell("code", build_cell_2_setup()),
        to_nb_cell("code", CELL_3_SCANNER),
        to_nb_cell("code", CELL_4_ENGINE),
        to_nb_cell("code", CELL_5_REPORT),
    ]
    notebook = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10.12"},
        },
        "cells": cells,
    }
    out_path = Path("notebooks/forensivision_v5_ultimate_benchmark.ipynb")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(notebook, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Created V5 ultimate benchmark notebook: {out_path} ({len(cells)} cells)")


if __name__ == "__main__":
    main()
