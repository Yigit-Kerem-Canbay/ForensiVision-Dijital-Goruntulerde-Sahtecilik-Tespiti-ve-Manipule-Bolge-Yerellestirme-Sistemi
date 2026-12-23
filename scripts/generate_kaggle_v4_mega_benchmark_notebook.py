"""
ForensiVision v4 — ~192.000 Sıfır-Sızıntılı Mega Benchmark Notebook Üreticisi.

Bu betik çalıştırıldığında `notebooks/forensivision_v4_mega_benchmark.ipynb` dosyasını üretir.
Eğitim yapmaz; `forensivision_v4_best.pt` modelini:
1) 7 yeni Zero-Shot dış veri seti (IMD2020, Columbia, COVERAGE, MICC-F2000,
   Flickr30k, Places365, BDD100K-100K),
2) Mevcut 4 veri setinin (CASIA v2, CoMoFoD, DEFACTO, COCO) eğitim/doğrulama/kalibrasyonda
   HİÇ kullanılmamış kesin `test` bölmesi
üzerinde çift GPU (T4 x2, güvenli DataParallel + tek GPU geri dönüşlü) ile değerlendirir.
"""

from __future__ import annotations

import json
from pathlib import Path


CELL_1_MD = """# 🛡️ ForensiVision v4 — ~192.000 Sıfır-Sızıntılı Mega Benchmark

Bu notebook **yeniden eğitim yapmaz**; `forensivision_v4_best.pt` modelini eğitimde **hiç görmediği** iki ana havuzda test eder:
1. **7 Yeni Dış Dünya (Zero-Shot) Veri Seti:** `IMD2020`, `Columbia`, `COVERAGE`, `MICC-F2000`, `Flickr30k` (31.783 temiz), `Places365` (36.500 temiz), `BDD100K-100K` (100.000 temiz).
2. **Mevcut 4 Veri Setinin Sıfır-Sızıntılı `TEST` Bölmesi:** `CASIA v2`, `CoMoFoD`, `DEFACTO`, `COCO` (eğitim/val/kalibrasyon sahneleri deterministik SHA-256 kilidiyle tamamen elenir).

- **Hariç Tutulan:** `qsii24/tampcoco` (parçalı `.zip.001–.013` arşiv açılımının Kaggle 20 GB disk sınırını doldurma riski ve MS-COCO sahne kesişimi nedeniyle bilinçli olarak atlanır).
- **Resmi Kalibrasyon Eşiği:** `0.3037` *(ayrıca `0.50` dengeli eşik de raporlanır)*.
- **Çıktı Dosyası:** `/kaggle/working/mega_benchmark_v4_report.json` (her veri seti bittikçe artımlı kaydedilir)."""


def _read_model_source() -> str:
    """`src/forensivision/models/forensivision_v2.py` dosyasını bağımsız olarak gömer."""
    m_path = Path("src/forensivision/models/forensivision_v2.py")
    m_code = m_path.read_text(encoding="utf-8")
    m_code = m_code.replace("from __future__ import annotations", "")
    return m_code.strip()


def build_cell_2_setup() -> str:
    """Donanım kurulumu ve ForensiVisionV2Net model kaynağını içeren 2. hücreyi oluşturur."""
    model_src = _read_model_source()
    setup_header = """# 1. Donanım, Ortam ve ForensiVisionV2Net Mimarisi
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
REPORT_PATH = OUTPUT_DIR / 'mega_benchmark_v4_report.json'

OFFICIAL_THRESHOLD = 0.3037
ALT_THRESHOLD = 0.5000

print(f'🚀 Ortam        : {"Kaggle Cloud" if IS_KAGGLE else "Yerel Bilgisayar (Duman Testi)"}', flush=True)
print(f'🚀 Cihaz        : {DEVICE} (GPU Sayısı: {NUM_GPUS}, AMP: {USE_AMP})', flush=True)
if USE_AMP:
    for g_idx in range(NUM_GPUS):
        print(f'   GPU [{g_idx}]      : {torch.cuda.get_device_name(g_idx)}', flush=True)
    torch.backends.cudnn.benchmark = True
"""
    return f"{setup_header}\n{model_src}"


CELL_3_SCANNER = """# 2. Ağırlık Bulucu & Sıfır-Sızıntılı Çoklu Veri Seti Tarayıcısı
@dataclass
class BenchSample:
    image_path: str
    mask_path: Optional[str]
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

def extract_casia_scene_id(stem_lower: str) -> str:
    m = CASIA_SCENE_RE.search(stem_lower)
    if m:
        return f'casia_{m.group(1)}_{m.group(2)}'
    return f'casia_{stem_lower}'

def find_v4_weights(search_roots: List[Path]) -> Path:
    candidates: List[Path] = []
    for root_base in search_roots:
        if not root_base.exists():
            continue
        for r_root, _, r_files in os.walk(str(root_base)):
            if 'forensivision_v4_best.pt' in r_files:
                candidates.append(Path(r_root) / 'forensivision_v4_best.pt')
    if not candidates:
        raise FileNotFoundError(
            '❌ HATA: forensivision_v4_best.pt bulunamadı! '
            'Kaggle üzerinde "forensivision-v4-final" inputunu eklediğinizden emin olun.'
        )
    chosen = candidates[0]
    size_mb = chosen.stat().st_size / (1024.0 * 1024.0)
    print(f'📦 Seçilen V4 ağırlığı: {chosen} ({size_mb:.2f} MB)', flush=True)
    return chosen

def find_dataset_root(base: Path, slug_candidates: List[str]) -> Optional[Path]:
    \"\"\"Hem `/kaggle/input/datasets/<owner>/<slug>` hem `/kaggle/input/<slug>` yollarını çözer.\"\"\"
    for cand in slug_candidates:
        p1 = base / 'datasets' / cand
        if p1.exists() and p1.is_dir():
            return p1
        slug_only = cand.split('/')[-1]
        p2 = base / slug_only
        if p2.exists() and p2.is_dir():
            return p2
    return None

def scan_existing_unseen_test(input_base: Path) -> Dict[str, List[BenchSample]]:
    \"\"\"V4 eğitimindeki deterministik sahne hash kilidiyle SADECE `split == 'test'` örneklerini alır.\"\"\"
    t0 = time.time()
    existing_roots: List[Path] = []
    for cands in (
        ['ytkeremcanbay/forensivision-data', 'forensivision-data'],
        ['awsaf49/coco-2017-dataset', 'coco-2017-dataset'],
        ['divg07/casia-20-image-tampering-detection-dataset', 'casia-20-image-tampering-detection-dataset'],
    ):
        r = find_dataset_root(input_base, cands)
        if r is not None:
            existing_roots.append(r)

    if not existing_roots:
        return {}

    # 1. Geçiş: CASIA GT maskeleri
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
                    clean_k = re.sub(r'_gt$', '', stem_l)
                    casia_gt_map[clean_k] = os.path.join(root, fn)

    # 2. Geçiş: Tüm mevcut 4 setin sahne bölmesi + SADECE 'test' bölmesini ayır
    scenes = {k: set() for k in ('train', 'val', 'calibration', 'test')}
    grouped: Dict[str, List[BenchSample]] = {
        'CASIA_v2_TEST': [],
        'CoMoFoD_TEST': [],
        'DEFACTO_TEST': [],
        'COCO_Clean_TEST': [],
    }

    for root_dir in existing_roots:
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
                    if os.path.splitext(fn)[1].lower() not in IMAGE_EXTS:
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
                    scenes[sp].add(scene_id)
                    if sp != 'test':
                        continue
                    img_p = os.path.join(root, fn)
                    if tcode == 'O':
                        grouped['CoMoFoD_TEST'].append(BenchSample(img_p, None, 0, 'authentic', 'CoMoFoD_TEST'))
                    else:
                        mp = b_masks.get(gid)
                        if mp:
                            grouped['CoMoFoD_TEST'].append(BenchSample(img_p, mp, 1, 'copy_move', 'CoMoFoD_TEST'))

            # B. DEFACTO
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
                    if pm_path:
                        grouped['DEFACTO_TEST'].append(BenchSample(os.path.join(root, fn), pm_path, 1, m_type, 'DEFACTO_TEST'))

            # C. CASIA v2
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
                        grouped['CASIA_v2_TEST'].append(BenchSample(img_p, None, 0, 'authentic', 'CASIA_v2_TEST'))
                    elif is_tp_dir or st_l.startswith('tp_'):
                        gt_p = casia_gt_map.get(st_l)
                        if not gt_p:
                            continue
                        m_type = 'splicing' if '_d_' in st_l else 'copy_move'
                        grouped['CASIA_v2_TEST'].append(BenchSample(img_p, gt_p, 1, m_type, 'CASIA_v2_TEST'))

            # D. MS-COCO Temiz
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
                    grouped['COCO_Clean_TEST'].append(BenchSample(os.path.join(root, fn), None, 0, 'authentic', 'COCO_Clean_TEST'))

    for k1 in scenes:
        for k2 in scenes:
            if k1 < k2:
                inter = len(scenes[k1].intersection(scenes[k2]))
                assert inter == 0, f'SAHNE SIZINTISI TESPİT EDİLDİ: {k1} vs {k2} = {inter}'

    print(f'🔒 Mevcut 4 setten SADECE TEST bölmesi alındı ({time.time() - t0:.2f} sn) — Sahne Sızıntısı: 0', flush=True)
    return {k: v for k, v in grouped.items() if v}

def scan_zeroshot_datasets(input_base: Path) -> Dict[str, List[BenchSample]]:
    \"\"\"7 yeni dış Zero-Shot veri setini kesin doğrulanmış klasör kurallarıyla tarar.\"\"\"
    ds_map: Dict[str, List[BenchSample]] = {}

    # Bilinçli hariç tutma notu
    if find_dataset_root(input_base, ['qsii24/tampcoco', 'tampcoco']) is not None:
        print('ℹ️  qsii24/tampcoco tespit edildi — parçalı zip disk sınırı ve MS-COCO kesişimi nedeniyle bilinçli olarak atlandı.', flush=True)

    # 1. IMD2020
    r_imd = find_dataset_root(input_base, ['saikotahmed/imd2020', 'imd2020'])
    if r_imd is not None:
        imd_base = r_imd / 'IMD2020' if (r_imd / 'IMD2020').exists() else r_imd
        mask_map: Dict[str, str] = {}
        mask_dir = imd_base / 'mask'
        if mask_dir.exists():
            for fn in os.listdir(str(mask_dir)):
                if os.path.splitext(fn)[1].lower() in IMAGE_EXTS:
                    stem_l = os.path.splitext(fn)[0].lower()
                    mask_map[re.sub(r'_mask$', '', stem_l)] = str(mask_dir / fn)
        items: List[BenchSample] = []
        auth_dir = imd_base / 'Authentic'
        if auth_dir.exists():
            for fn in sorted(os.listdir(str(auth_dir))):
                if os.path.splitext(fn)[1].lower() in IMAGE_EXTS:
                    items.append(BenchSample(str(auth_dir / fn), None, 0, 'authentic', 'IMD2020'))
        fake_dir = imd_base / 'img'
        if fake_dir.exists():
            for fn in sorted(os.listdir(str(fake_dir))):
                if os.path.splitext(fn)[1].lower() in IMAGE_EXTS:
                    stem_l = os.path.splitext(fn)[0].lower()
                    mp = mask_map.get(stem_l) or mask_map.get(re.sub(r'_fake$', '', stem_l))
                    items.append(BenchSample(str(fake_dir / fn), mp, 1, 'photoshop_mixed', 'IMD2020'))
        if items:
            ds_map['IMD2020'] = items

    # 2. Columbia (edgemask klasörleri kesinlikle hariç)
    r_col = find_dataset_root(input_base, ['shriya0/columbia', 'columbia'])
    if r_col is not None:
        items = []
        for root, dirs, files in os.walk(str(r_col)):
            dirs[:] = [d for d in dirs if 'edgemask' not in d.lower()]
            rl = root.lower()
            if 'edgemask' in rl:
                continue
            folder_l = Path(root).name.lower()
            if folder_l == '4cam_auth':
                for fn in sorted(files):
                    if os.path.splitext(fn)[1].lower() in IMAGE_EXTS:
                        items.append(BenchSample(os.path.join(root, fn), None, 0, 'authentic', 'Columbia'))
            elif folder_l == '4cam_splc':
                for fn in sorted(files):
                    if os.path.splitext(fn)[1].lower() in IMAGE_EXTS:
                        items.append(BenchSample(os.path.join(root, fn), None, 1, 'splicing', 'Columbia'))
        if items:
            ds_map['Columbia'] = items

    # 3. COVERAGE (`t` ile biten stemler copy_move, diğerleri authentic)
    r_cov = find_dataset_root(input_base, ['ma7moud3tef/coverage', 'coverage'])
    if r_cov is not None:
        items = []
        for fn in sorted(os.listdir(str(r_cov))):
            ext = os.path.splitext(fn)[1].lower()
            if ext not in IMAGE_EXTS:
                continue
            stem_l = os.path.splitext(fn)[0].lower()
            if stem_l.endswith('t'):
                items.append(BenchSample(str(r_cov / fn), None, 1, 'copy_move', 'COVERAGE'))
            else:
                items.append(BenchSample(str(r_cov / fn), None, 0, 'authentic', 'COVERAGE'))
        if items:
            ds_map['COVERAGE'] = items

    # 4. MICC-F2000 (`groundtruthDB_2000.txt` üzerinden etiket okuma)
    r_micc = find_dataset_root(input_base, ['manas29/micc-f2000', 'micc-f2000'])
    if r_micc is not None:
        micc_dir = r_micc / 'MICC-F2000' if (r_micc / 'MICC-F2000').exists() else r_micc
        gt_txt = micc_dir / 'groundtruthDB_2000.txt'
        items = []
        if gt_txt.exists():
            for line in gt_txt.read_text(encoding='utf-8', errors='ignore').splitlines():
                line = line.strip()
                if not line:
                    continue
                parts = re.split(r'[\\s,;]+', line)
                if len(parts) < 2:
                    continue
                fname, lbl_str = parts[0], parts[1]
                if lbl_str not in ('0', '1'):
                    continue
                fpath = micc_dir / fname
                if not fpath.exists():
                    continue
                lbl = int(lbl_str)
                items.append(BenchSample(str(fpath), None, lbl, 'copy_move' if lbl == 1 else 'authentic', 'MICC-F2000'))
        if items:
            ds_map['MICC-F2000'] = items

    # 5. Flickr30k (SADECE `Images/flickr30k_images/` — çift sayımı önler)
    r_flk = find_dataset_root(input_base, ['adityajn105/flickr30k', 'flickr30k'])
    if r_flk is not None:
        flk_dir = r_flk / 'Images' / 'flickr30k_images'
        if not flk_dir.exists():
            flk_dir = r_flk / 'flickr30k_images'
        if flk_dir.exists():
            items = [
                BenchSample(str(flk_dir / fn), None, 0, 'authentic', 'Flickr30k')
                for fn in sorted(os.listdir(str(flk_dir)))
                if os.path.splitext(fn)[1].lower() in IMAGE_EXTS
            ]
            if items:
                ds_map['Flickr30k'] = items

    # 6. Places365 (`val_256` içindeki 3 alt klasör)
    r_plc = find_dataset_root(input_base, ['pankajkumar2002/places365', 'places365'])
    if r_plc is not None:
        plc_base = r_plc / 'val_256' if (r_plc / 'val_256').exists() else r_plc
        items = []
        for sub in ('train_samples', 'valid_samples', 'test_samples'):
            sp_dir = plc_base / sub
            if sp_dir.exists():
                for fn in sorted(os.listdir(str(sp_dir))):
                    if os.path.splitext(fn)[1].lower() in IMAGE_EXTS:
                        items.append(BenchSample(str(sp_dir / fn), None, 0, 'authentic', 'Places365'))
        if items:
            ds_map['Places365'] = items

    # 7. BDD100K-100K (SADECE `bdd100k/bdd100k/images/100k/` — maskeler ve 10k kopyası hariç)
    r_bdd = find_dataset_root(input_base, ['solesensei/solesensei_bdd100k', 'solesensei_bdd100k'])
    if r_bdd is not None:
        bdd_100k_dir = r_bdd / 'bdd100k' / 'bdd100k' / 'images' / '100k'
        if bdd_100k_dir.exists():
            items = []
            for root, _, files in os.walk(str(bdd_100k_dir)):
                for fn in sorted(files):
                    if os.path.splitext(fn)[1].lower() in ('.jpg', '.jpeg'):
                        items.append(BenchSample(os.path.join(root, fn), None, 0, 'authentic', 'BDD100K_100K'))
            if items:
                ds_map['BDD100K_100K'] = items

    return ds_map

def scan_local_smoke_samples() -> Dict[str, List[BenchSample]]:
    \"\"\"Yerel CPU üzerinde hızlı uçtan uca doğrulama için küçük örneklem.\"\"\"
    items: List[BenchSample] = []
    clean_dir = Path('data/real_world_test/raw_clean')
    splicing_dir = Path('data/real_world_test/manipulated/splicing')
    mask_dir = Path('data/real_world_test/masks/splicing')
    if clean_dir.exists():
        for p in sorted(clean_dir.glob('*'))[:4]:
            if p.suffix.lower() in IMAGE_EXTS:
                items.append(BenchSample(str(p), None, 0, 'authentic', 'Local_Smoke'))
    if splicing_dir.exists():
        for p in sorted(splicing_dir.glob('*'))[:4]:
            if p.suffix.lower() in IMAGE_EXTS:
                mp = None
                if mask_dir.exists():
                    cand = mask_dir / f'{p.stem}.png'
                    if cand.exists():
                        mp = str(cand)
                items.append(BenchSample(str(p), mp, 1, 'splicing', 'Local_Smoke'))
    return {'Local_Smoke': items} if items else {}

if IS_KAGGLE:
    WEIGHTS_PATH = find_v4_weights([Path('/kaggle/input')])
    DATASETS: Dict[str, List[BenchSample]] = {}
    DATASETS.update(scan_zeroshot_datasets(Path('/kaggle/input')))
    DATASETS.update(scan_existing_unseen_test(Path('/kaggle/input')))
else:
    WEIGHTS_PATH = find_v4_weights([Path('models/v4_trained')])
    DATASETS = scan_local_smoke_samples()

EVAL_ORDER = [
    'COVERAGE',
    'Columbia',
    'MICC-F2000',
    'IMD2020',
    'CASIA_v2_TEST',
    'CoMoFoD_TEST',
    'DEFACTO_TEST',
    'COCO_Clean_TEST',
    'Flickr30k',
    'Places365',
    'BDD100K_100K',
    'Local_Smoke',
]
ORDERED_NAMES = [n for n in EVAL_ORDER if n in DATASETS] + [n for n in DATASETS if n not in EVAL_ORDER]

print('\\n📋 DEĞERLENDİRME ENVANTERİ (Sıfır Eğitim Sızıntısı):', flush=True)
print(f'  {\"Veri Seti\":<20} | {\"Temiz\":>8} | {\"Montaj\":>8} | {\"CM\":>8} | {\"Photoshop\":>10} | {\"Toplam\":>8}', flush=True)
print('  ' + '-' * 76, flush=True)
tot_au = tot_sp = tot_cm = tot_ps = 0
for name in ORDERED_NAMES:
    lst = DATASETS[name]
    c_au = sum(1 for x in lst if x.manip_type == 'authentic')
    c_sp = sum(1 for x in lst if x.manip_type == 'splicing')
    c_cm = sum(1 for x in lst if x.manip_type == 'copy_move')
    c_ps = sum(1 for x in lst if x.manip_type == 'photoshop_mixed')
    tot_au += c_au; tot_sp += c_sp; tot_cm += c_cm; tot_ps += c_ps
    print(f'  {name:<20} | {c_au:>8,} | {c_sp:>8,} | {c_cm:>8,} | {c_ps:>10,} | {len(lst):>8,}', flush=True)
print('  ' + '-' * 76, flush=True)
print(f'  {\"GENEL TOPLAM\":<20} | {tot_au:>8,} | {tot_sp:>8,} | {tot_cm:>8,} | {tot_ps:>10,} | {tot_au+tot_sp+tot_cm+tot_ps:>8,}', flush=True)
"""


CELL_4_INFER = """# 3. Ön-İşleme, Çift GPU Güvenli Çıkarım Motoru ve Artımlı Raporlama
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
    mask: np.ndarray,
    target_size: int = 512,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    \"\"\"BÜYÜTMESİZ (No-Upscale) Akıllı Letterbox (V4 eğitimiyle birebir).\"\"\"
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

MANIP_TO_CODE = {'authentic': 0, 'copy_move': 1, 'splicing': 2, 'photoshop_mixed': 3}

class BenchEvalDataset(Dataset):
    def __init__(self, samples: List[BenchSample], input_size: int = 512) -> None:
        self.samples = samples
        self.input_size = input_size

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        s = self.samples[idx]
        img = safe_imread(s.image_path, cv2.IMREAD_COLOR)
        if img is None:
            img = np.full((self.input_size, self.input_size, 3), 128, dtype=np.uint8)
            msk = np.zeros((self.input_size, self.input_size), dtype=np.uint8)
            has_mask = 0
        else:
            has_mask = 0
            if s.is_tampered == 1 and s.mask_path:
                m_raw = safe_imread(s.mask_path, cv2.IMREAD_GRAYSCALE)
                if m_raw is not None:
                    if m_raw.shape[:2] != img.shape[:2]:
                        m_raw = cv2.resize(m_raw, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
                    msk = ((m_raw > 127) if m_raw.max() > 127 else (m_raw > 0)).astype(np.uint8) * 255
                    has_mask = 1
                else:
                    msk = np.zeros(img.shape[:2], dtype=np.uint8)
            else:
                msk = np.zeros(img.shape[:2], dtype=np.uint8)

        img_sq, msk_sq, val_sq = smart_letterbox_to_square(img, msk, target_size=self.input_size)
        rgb = cv2.cvtColor(img_sq, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        x_t = torch.from_numpy(rgb).permute(2, 0, 1).contiguous()
        m_t = torch.from_numpy((msk_sq > 127).astype(np.float32)).unsqueeze(0).contiguous()
        v_t = torch.from_numpy((val_sq > 127).astype(np.float32)).unsqueeze(0).contiguous()

        mc = MANIP_TO_CODE.get(s.manip_type, 1)
        return (
            x_t,
            m_t,
            v_t,
            torch.tensor(has_mask, dtype=torch.long),
            torch.tensor(s.is_tampered, dtype=torch.long),
            torch.tensor(mc, dtype=torch.long),
        )

# Model yükle + güvenli Çift GPU (DataParallel) doğrulaması
INPUT_SIZE = 512
base_model = ForensiVisionV2Net(pretrained_backbone=False).to(DEVICE)
ckpt_obj = torch.load(WEIGHTS_PATH, map_location=DEVICE)
state_d = ckpt_obj['model_state'] if (isinstance(ckpt_obj, dict) and 'model_state' in ckpt_obj) else ckpt_obj
base_model.load_state_dict(state_d, strict=True)
base_model.eval()
print('✅ ForensiVisionV2Net (V4) ağırlıkları strict=True ile yüklendi.', flush=True)

eval_model: nn.Module = base_model
if IS_KAGGLE and NUM_GPUS >= 2:
    try:
        dp_model = nn.DataParallel(base_model)
        with torch.no_grad():
            dummy_x = torch.randn(4, 3, INPUT_SIZE, INPUT_SIZE, device=DEVICE)
            dummy_v = torch.ones(4, 1, INPUT_SIZE, INPUT_SIZE, device=DEVICE)
            with torch.amp.autocast('cuda', enabled=USE_AMP):
                _ = dp_model(dummy_x, valid_mask=dummy_v)
        eval_model = dp_model
        BATCH_SIZE = 32 * NUM_GPUS
        print(f'⚡ Çift GPU DataParallel doğrulandı! Batch Size: {BATCH_SIZE}', flush=True)
    except Exception as dp_err:
        print(f'⚠️ DataParallel testi başarısız ({dp_err}) — Tek GPU moduna geçiliyor.', flush=True)
        eval_model = base_model
        BATCH_SIZE = 32
elif USE_AMP:
    BATCH_SIZE = 32
else:
    BATCH_SIZE = 2

NUM_WORKERS = 4 if IS_KAGGLE else 0

def compute_threshold_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    mtypes: np.ndarray,
    th: float,
) -> Dict[str, Any]:
    y_pred = (y_score >= th).astype(np.int32)
    au_m = (mtypes == 0)
    cm_m = (mtypes == 1)
    sp_m = (mtypes == 2)
    ps_m = (mtypes == 3)
    tp_m = (y_true == 1)

    n_clean = int(au_m.sum())
    n_clean_ok = int((y_pred[au_m] == 0).sum()) if n_clean > 0 else 0
    n_tp = int(tp_m.sum())
    n_tp_ok = int((y_pred[tp_m] == 1).sum()) if n_tp > 0 else 0

    res: Dict[str, Any] = {
        'threshold': round(float(th), 4),
        'n_total': int(len(y_true)),
        'n_clean': n_clean,
        'clean_correct': n_clean_ok,
        'clean_specificity': round(float(n_clean_ok / n_clean), 4) if n_clean > 0 else None,
        'n_tampered': n_tp,
        'tampered_correct': n_tp_ok,
        'tampered_recall': round(float(n_tp_ok / n_tp), 4) if n_tp > 0 else None,
    }
    if cm_m.any():
        res['copy_move_n'] = int(cm_m.sum())
        res['copy_move_correct'] = int((y_pred[cm_m] == 1).sum())
        res['copy_move_recall'] = round(float((y_pred[cm_m] == 1).mean()), 4)
    if sp_m.any():
        res['splicing_n'] = int(sp_m.sum())
        res['splicing_correct'] = int((y_pred[sp_m] == 1).sum())
        res['splicing_recall'] = round(float((y_pred[sp_m] == 1).mean()), 4)
    if ps_m.any():
        res['photoshop_mixed_n'] = int(ps_m.sum())
        res['photoshop_mixed_correct'] = int((y_pred[ps_m] == 1).sum())
        res['photoshop_mixed_recall'] = round(float((y_pred[ps_m] == 1).mean()), 4)

    if len(np.unique(y_true)) == 2:
        res['roc_auc'] = round(float(roc_auc_score(y_true, y_score)), 4)
        res['accuracy'] = round(float(accuracy_score(y_true, y_pred)), 4)
        res['precision'] = round(float(precision_score(y_true, y_pred, zero_division=0)), 4)
        res['f1_score'] = round(float(f1_score(y_true, y_pred, zero_division=0)), 4)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        res['confusion_matrix'] = {'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp)}
    else:
        res['accuracy'] = round(float((y_pred == y_true).mean()), 4)
    return res

k5 = max(1, (INPUT_SIZE * INPUT_SIZE) // 20)
ALL_RAW_RESULTS: Dict[str, Dict[str, Any]] = {}
REPORT: Dict[str, Any] = {
    'model': str(WEIGHTS_PATH),
    'official_threshold': OFFICIAL_THRESHOLD,
    'alt_threshold': ALT_THRESHOLD,
    'per_dataset': {},
    'summaries': {},
}

for ds_name in ORDERED_NAMES:
    samples = DATASETS[ds_name]
    ds = BenchEvalDataset(samples, input_size=INPUT_SIZE)
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=False)

    scores_l, targets_l, mtypes_l = [], [], []
    iou_by_type: Dict[str, List[float]] = {'copy_move': [], 'splicing': [], 'photoshop_mixed': []}
    dice_by_type: Dict[str, List[float]] = {'copy_move': [], 'splicing': [], 'photoshop_mixed': []}

    total_b = len(loader)
    log_every = max(1, total_b // 5)
    t_ds0 = time.time()
    print(f'\\n🚀 Başlatılıyor: {ds_name} ({len(samples):,} görsel, {total_b} batch)...', flush=True)

    with torch.no_grad():
        for b_idx, (x_b, m_b, v_b, hm_b, y_b, mc_b) in enumerate(loader):
            x_b = x_b.to(DEVICE, non_blocking=True)
            m_b = m_b.to(DEVICE, non_blocking=True)
            v_b = v_b.to(DEVICE, non_blocking=True)

            with torch.amp.autocast('cuda', enabled=USE_AMP):
                out = eval_model(x_b, valid_mask=v_b)
                out_flip = eval_model(torch.flip(x_b, dims=[3]), valid_mask=torch.flip(v_b, dims=[3]))

            prob_m = 0.5 * (torch.sigmoid(out.mask_logits) + torch.flip(torch.sigmoid(out_flip.mask_logits), dims=[3])) * v_b
            conf_m = 0.5 * (torch.sigmoid(out.confidence_logits) + torch.flip(torch.sigmoid(out_flip.confidence_logits), dims=[3])) * v_b
            cls_p_tta = 0.5 * (torch.sigmoid(out.cls_logits).view(-1) + torch.sigmoid(out_flip.cls_logits).view(-1))

            w_anom = prob_m * conf_m
            top5 = torch.topk(w_anom.view(x_b.shape[0], -1), k=k5, dim=1)[0].mean(dim=1)
            dl_sc = (0.55 * cls_p_tta + 0.45 * top5).cpu().numpy()

            scores_l.extend(dl_sc.tolist())
            targets_l.extend(y_b.numpy().tolist())
            mtypes_l.extend(mc_b.numpy().tolist())

            if hm_b.any():
                pred_bin = (prob_m >= 0.5).float() * v_b
                gt_bin = m_b * v_b
                tp_px = (pred_bin * gt_bin).sum(dim=(1, 2, 3)).cpu().numpy()
                pred_sum = pred_bin.sum(dim=(1, 2, 3)).cpu().numpy()
                gt_sum = gt_bin.sum(dim=(1, 2, 3)).cpu().numpy()
                for i in range(x_b.shape[0]):
                    if int(hm_b[i].item()) == 1:
                        mc_v = int(mc_b[i].item())
                        m_key = 'copy_move' if mc_v == 1 else ('splicing' if mc_v == 2 else 'photoshop_mixed')
                        tp_v, p_v, g_v = float(tp_px[i]), float(pred_sum[i]), float(gt_sum[i])
                        union_v = p_v + g_v - tp_v
                        iou_by_type[m_key].append(tp_v / (union_v + 1e-6))
                        dice_by_type[m_key].append((2.0 * tp_v) / (p_v + g_v + 1e-6))

            if (b_idx + 1) % log_every == 0 or (b_idx + 1) == total_b:
                el = time.time() - t_ds0
                done_imgs = min(len(samples), (b_idx + 1) * BATCH_SIZE)
                ips = done_imgs / max(el, 1e-3)
                print(f'   ⏳ {ds_name}: {b_idx+1}/{total_b} batch | {done_imgs:,}/{len(samples):,} görsel | {ips:.1f} img/s | {el:.1f}s', flush=True)

    el_ds = time.time() - t_ds0
    y_sc = np.array(scores_l, dtype=np.float64)
    y_tr = np.array(targets_l, dtype=np.int32)
    m_arr = np.array(mtypes_l, dtype=np.int32)
    ALL_RAW_RESULTS[ds_name] = {'scores': y_sc, 'targets': y_tr, 'mtypes': m_arr}

    m_off = compute_threshold_metrics(y_tr, y_sc, m_arr, OFFICIAL_THRESHOLD)
    m_alt = compute_threshold_metrics(y_tr, y_sc, m_arr, ALT_THRESHOLD)
    loc_summary = {
        k: {
            'n_masked': len(iou_by_type[k]),
            'iou': round(float(np.mean(iou_by_type[k])), 4),
            'dice': round(float(np.mean(dice_by_type[k])), 4),
        }
        for k in iou_by_type if iou_by_type[k]
    }
    REPORT['per_dataset'][ds_name] = {
        'elapsed_sec': round(el_ds, 2),
        'img_per_sec': round(len(samples) / max(el_ds, 1e-3), 2),
        'at_official_03037': m_off,
        'at_alt_05000': m_alt,
        'localization': loc_summary,
    }
    REPORT_PATH.write_text(json.dumps(REPORT, indent=2, ensure_ascii=False), encoding='utf-8')

    c_str = f"Temiz: %{m_off['clean_specificity']*100:.1f} ({m_off['clean_correct']}/{m_off['n_clean']})" if m_off['n_clean'] else '-'
    t_str = f"Kirli: %{m_off['tampered_recall']*100:.1f} ({m_off['tampered_correct']}/{m_off['n_tampered']})" if m_off['n_tampered'] else '-'
    auc_str = f"AUC: {m_off['roc_auc']:.4f}" if 'roc_auc' in m_off else 'AUC: -'
    print(f'✅ {ds_name} bitti ({el_ds:.1f}s) | {c_str} | {t_str} | {auc_str}', flush=True)
"""


CELL_5_REPORT = """# 4. Birleştirilmiş Genel Özetler & Final Tablo
ZERO_SHOT_NAMES = {'COVERAGE', 'Columbia', 'MICC-F2000', 'IMD2020', 'Flickr30k', 'Places365', 'BDD100K_100K'}
EXISTING_TEST_NAMES = {'CASIA_v2_TEST', 'CoMoFoD_TEST', 'DEFACTO_TEST', 'COCO_Clean_TEST'}

def aggregate_scope(names: List[str]) -> Optional[Dict[str, Any]]:
    chosen = [n for n in names if n in ALL_RAW_RESULTS]
    if not chosen:
        return None
    y_sc = np.concatenate([ALL_RAW_RESULTS[n]['scores'] for n in chosen])
    y_tr = np.concatenate([ALL_RAW_RESULTS[n]['targets'] for n in chosen])
    m_ar = np.concatenate([ALL_RAW_RESULTS[n]['mtypes'] for n in chosen])

    m_off = compute_threshold_metrics(y_tr, y_sc, m_ar, OFFICIAL_THRESHOLD)
    m_alt = compute_threshold_metrics(y_tr, y_sc, m_ar, ALT_THRESHOLD)

    # Sınıf dengesizliğinden (175K temiz vs 16.8K kirli) bağımsız Dengeli Doğruluk (Balanced Accuracy)
    def _balanced_acc(m: Dict[str, Any]) -> Optional[float]:
        if m['clean_specificity'] is not None and m['tampered_recall'] is not None:
            return round(0.5 * (m['clean_specificity'] + m['tampered_recall']), 4)
        return None

    m_off['balanced_accuracy'] = _balanced_acc(m_off)
    m_alt['balanced_accuracy'] = _balanced_acc(m_alt)
    return {
        'datasets_included': chosen,
        'at_official_03037': m_off,
        'at_alt_05000': m_alt,
    }

REPORT['summaries'] = {
    'ZERO_SHOT_NEW_ONLY': aggregate_scope(sorted(ZERO_SHOT_NAMES)),
    'EXISTING_UNSEEN_TEST_ONLY': aggregate_scope(sorted(EXISTING_TEST_NAMES)),
    'GRAND_TOTAL_ALL_ZERO_LEAKAGE': aggregate_scope(ORDERED_NAMES),
}
REPORT_PATH.write_text(json.dumps(REPORT, indent=2, ensure_ascii=False), encoding='utf-8')

print('\\n==========================================================================================', flush=True)
print(f'🏆 FORENSIVISION V4 — MEGA BENCHMARK FİNAL ÖZETİ (Eşik: {OFFICIAL_THRESHOLD})', flush=True)
print('==========================================================================================', flush=True)
print(f'{\"Kapsam / Veri Seti\":<28} | {\"Temiz Doğru\":>20} | {\"Kirli Yakalama\":>20} | {\"AUC\":>7} | {\"Dengeli\":>7}', flush=True)
print('-' * 94, flush=True)

for name in ORDERED_NAMES:
    m = REPORT['per_dataset'][name]['at_official_03037']
    cs = f\"%{m['clean_specificity']*100:.1f} ({m['clean_correct']:,}/{m['n_clean']:,})\" if m['n_clean'] else '-'
    ts = f\"%{m['tampered_recall']*100:.1f} ({m['tampered_correct']:,}/{m['n_tampered']:,})\" if m['n_tampered'] else '-'
    aucs = f\"{m['roc_auc']:.4f}\" if 'roc_auc' in m else '-'
    bal = f\"%{0.5*(m['clean_specificity']+m['tampered_recall'])*100:.1f}\" if (m['n_clean'] and m['n_tampered']) else '-'
    print(f'{name:<28} | {cs:>20} | {ts:>20} | {aucs:>7} | {bal:>7}', flush=True)

print('-' * 94, flush=True)
for s_key, s_label in (
    ('ZERO_SHOT_NEW_ONLY', 'YENİ ZERO-SHOT TOPLAM'),
    ('EXISTING_UNSEEN_TEST_ONLY', 'MEVCUT UNSEEN TEST TOPLAM'),
    ('GRAND_TOTAL_ALL_ZERO_LEAKAGE', 'GENEL TOPLAM (SIFIR SIZINTI)'),
):
    blk = REPORT['summaries'].get(s_key)
    if not blk:
        continue
    m = blk['at_official_03037']
    cs = f\"%{m['clean_specificity']*100:.1f} ({m['clean_correct']:,}/{m['n_clean']:,})\" if m['n_clean'] else '-'
    ts = f\"%{m['tampered_recall']*100:.1f} ({m['tampered_correct']:,}/{m['n_tampered']:,})\" if m['n_tampered'] else '-'
    aucs = f\"{m['roc_auc']:.4f}\" if 'roc_auc' in m else '-'
    bal = f\"%{m['balanced_accuracy']*100:.1f}\" if m.get('balanced_accuracy') is not None else '-'
    print(f'{s_label:<28} | {cs:>20} | {ts:>20} | {aucs:>7} | {bal:>7}', flush=True)

print(f'\\n💾 Rapor kaydedildi: {REPORT_PATH}', flush=True)
"""


def to_nb_cell(cell_type: str, source_text: str) -> dict:
    """Verilen metni belirtilen türde ('code' veya 'markdown') Jupyter hücresine dönüştürür."""
    lines = [ln + "\n" for ln in source_text.splitlines()]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    cell = {
        "cell_type": cell_type,
        "metadata": {},
        "source": lines,
    }
    if cell_type == "code":
        cell["execution_count"] = None
        cell["outputs"] = []
    return cell


def main() -> None:
    """V4 ~192K sıfır-sızıntılı mega benchmark notebook'unu (.ipynb) derleyip diske yazar."""
    cells = [
        to_nb_cell("markdown", CELL_1_MD),
        to_nb_cell("code", build_cell_2_setup()),
        to_nb_cell("code", CELL_3_SCANNER),
        to_nb_cell("code", CELL_4_INFER),
        to_nb_cell("code", CELL_5_REPORT),
    ]
    notebook = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.10.12",
            },
        },
        "cells": cells,
    }
    out_path = Path("notebooks/forensivision_v4_mega_benchmark.ipynb")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(notebook, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Notebook basariyla olusturuldu: {out_path} ({len(cells)} hucre)")


if __name__ == "__main__":
    main()
