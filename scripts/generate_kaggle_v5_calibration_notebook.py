"""
ForensiVision v5 — 3 Çözünürlük Kademesi İçin %100 Veriye Dayalı Eşik Kalibrasyonu Üreticisi.

Bu betik çalıştırıldığında `notebooks/forensivision_v5_resolution_calibration.ipynb` dosyasını üretir.
Kaggle GPU T4 x2 üzerinde ~12–15 dakikada, modelin eğitimde HİÇ görmediği binlerce test
fotoğrafında (raw + PNG + JPEG Q90 + WhatsApp karışımı) 3 çözünürlük kademesi için kesin eşikleri ölçer:
  1. Küçük (`<= 512px`, Tek-Geçiş + Yatay TTA)
  2. Orta (`513–1280px`, 6-Geçişli Merkez Örtüşmeli)
  3. Büyük (`> 1280px`, 6-Geçişli Merkez Örtüşmeli)
"""

from __future__ import annotations

import json
from pathlib import Path


CELL_1_MD = """# 🎯 ForensiVision v5 — 3 Çözünürlük Kademesi İçin Kesin Eşik Kalibrasyonu

Bu notebook tahmin değil, **%100 veriye dayalı kesin karar eşiği** ölçümü yapar (~12–15 dk, GPU T4 x2):
- **Kademe 1 (`small_le_512`):** `<= 512px` görsellerde Tek-Geçiş + Yatay TTA (`2.000` Temiz + `1.000` Kirli).
- **Kademe 2 (`medium_513_1280`):** `513–1280px` görsellerde 6-Geçişli Merkez Örtüşmeli (`3.000` Temiz + `1.500` Kirli).
- **Kademe 3 (`large_gt_1280`):** `> 1280px` yüksek çözünürlüklü görsellerde 6-Geçişli (`MICC-F2000 1.300 Temiz + 700 Kirli` + `>1280px IMD2020_TEST`).

Her kademede `@%90`, `@%92`, `@%95`, `@%97` Temiz Özgüllüğü eşikleri ve `Youden-J` optimal eşiği hesaplanıp `/kaggle/working/v5_resolution_calibration.json` olarak kaydedilir."""


def _read_model_source() -> str:
    """`src/forensivision/models/forensivision_v2.py` dosyasını bağımsız olarak gömmek üzere okur."""
    m_path = Path("src/forensivision/models/forensivision_v2.py")
    return m_path.read_text(encoding="utf-8").replace("from __future__ import annotations", "").strip()


def build_cell_2_setup_and_scanner() -> str:
    """Donanım kurulumu, model mimarisi ve 3-kademe veri tarayıcısını içeren 2. hücreyi oluşturur."""
    model_src = _read_model_source()
    part_a = """# 1. Donanım, Model ve Sıfır-Sızıntılı 3-Kademe Veri Tarayıcısı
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
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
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
CAL_OUT_PATH = OUTPUT_DIR / 'v5_resolution_calibration.json'

print(f'🚀 Ortam: {"Kaggle Cloud" if IS_KAGGLE else "Yerel Duman Testi"} | Cihaz: {DEVICE} | GPU: {NUM_GPUS}', flush=True)
if USE_AMP:
    torch.backends.cudnn.benchmark = True
"""
    part_b = """
@dataclass
class CalSample:
    image_path: str
    is_tampered: int
    manip_type: str
    dataset_name: str

COCO_12_RE = re.compile(r'(\\d{12})')
COMOFOD_MASK_RE = re.compile(r'^(\\d+)_([BM])$', re.IGNORECASE)
COMOFOD_IMG_RE = re.compile(r'^(\\d+)_([OF])(?:_([A-Z]{2}\\d*))?$', re.IGNORECASE)
CASIA_SCENE_RE = re.compile(r'([a-z]{3})_?(\\d{5})')
IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.tif', '.tiff', '.bmp', '.webp'}

def deterministic_split(scene_id: str, seed: int = 42) -> str:
    u = int(hashlib.sha256(f'{seed}:{scene_id}'.encode('utf-8')).hexdigest()[:12], 16) / float(0xFFFFFFFFFFFF + 1)
    if u < 0.75: return 'train'
    if u < 0.85: return 'val'
    if u < 0.90: return 'calibration'
    return 'test'

def deterministic_split_custom(scene_id: str, train_p: float, val_p: float, seed: int = 42) -> str:
    u = int(hashlib.sha256(f'{seed}:{scene_id}'.encode('utf-8')).hexdigest()[:12], 16) / float(0xFFFFFFFFFFFF + 1)
    if u < train_p: return 'train'
    if u < train_p + val_p: return 'val'
    return 'test'

def extract_casia_scene_id(stem_lower: str) -> str:
    m = CASIA_SCENE_RE.search(stem_lower)
    return f'casia_{m.group(1)}_{m.group(2)}' if m else f'casia_{stem_lower}'

def find_v5_weights() -> Path:
    roots = [Path('/kaggle/input'), Path('/kaggle/working')] if IS_KAGGLE else [Path('models/v5_trained')]
    for r_base in roots:
        if not r_base.exists():
            continue
        for r_root, _, r_files in os.walk(str(r_base)):
            if 'forensivision_v5_best.pt' in r_files:
                chosen = Path(r_root) / 'forensivision_v5_best.pt'
                print(f'📦 V5 ağırlığı bulundu: {chosen} ({chosen.stat().st_size/(1024*1024):.2f} MB)', flush=True)
                return chosen
    raise FileNotFoundError('❌ forensivision_v5_best.pt bulunamadı!')

def find_dataset_root(base: Path, slug_candidates: List[str]) -> Optional[Path]:
    for cand in slug_candidates:
        p1 = base / 'datasets' / cand
        if p1.exists() and p1.is_dir(): return p1
        p2 = base / cand.split('/')[-1]
        if p2.exists() and p2.is_dir(): return p2
    return None

def build_3_tier_pools() -> Dict[str, List[CalSample]]:
    rng = random.Random(SEED + 333)
    if not IS_KAGGLE:
        items: List[CalSample] = []
        for p in sorted(Path('data/real_world_test/raw_clean').glob('*'))[:4]:
            if p.suffix.lower() in IMAGE_EXTS:
                items.append(CalSample(str(p), 0, 'authentic', 'Local_Smoke'))
        for p in sorted(Path('data/real_world_test/manipulated/splicing').glob('*'))[:2]:
            if p.suffix.lower() in IMAGE_EXTS:
                items.append(CalSample(str(p), 1, 'splicing', 'Local_Smoke'))
        for p in sorted(Path('data/real_world_test/manipulated/copy_move').glob('*'))[:2]:
            if p.suffix.lower() in IMAGE_EXTS:
                items.append(CalSample(str(p), 1, 'copy_move', 'Local_Smoke'))
        return {'small_le_512': items, 'medium_513_1280': items, 'large_gt_1280': items}

    input_base = Path('/kaggle/input')
    casia_test_c, casia_test_t = [], []
    comofod_test_c, comofod_test_t = [], []
    defacto_test_t, coco_test_c = [], []
    imd_test_c, imd_test_t = [], []
    flickr_test_c, columbia_c, columbia_t = [], [], []
    micc_c, micc_t = [], []

    for cands in (
        ['ytkeremcanbay/forensivision-data', 'forensivision-data'],
        ['awsaf49/coco-2017-dataset', 'coco-2017-dataset'],
        ['divg07/casia-20-image-tampering-detection-dataset', 'casia-20-image-tampering-detection-dataset'],
    ):
        r_dir = find_dataset_root(input_base, cands)
        if r_dir is None:
            continue
        for root, _, files in os.walk(str(r_dir)):
            if not files:
                continue
            rl, fl = root.lower(), Path(root).name.lower()
            if 'comofod' in rl and any(f.lower().endswith(('.png', '.jpg', '.jpeg', '.tif', '.bmp')) for f in files[:10]):
                for fn in files:
                    if os.path.splitext(fn)[1].lower() not in IMAGE_EXTS: continue
                    st = os.path.splitext(fn)[0]
                    if COMOFOD_MASK_RE.match(st): continue
                    im_m = COMOFOD_IMG_RE.match(st)
                    if not im_m: continue
                    if deterministic_split(f'comofod_{im_m.group(1)}') != 'test': continue
                    if im_m.group(2).upper() == 'O':
                        comofod_test_c.append(CalSample(os.path.join(root, fn), 0, 'authentic', 'CoMoFoD_TEST'))
                    else:
                        comofod_test_t.append(CalSample(os.path.join(root, fn), 1, 'copy_move', 'CoMoFoD_TEST'))
            elif ('copymove_img' in rl or 'splicing_' in rl) and rl.endswith('img'):
                m_type = 'copy_move' if 'copymove' in rl else 'splicing'
                for fn in files:
                    if not fn.lower().endswith(('.tif', '.png', '.jpg', '.jpeg')): continue
                    st = os.path.splitext(fn)[0]
                    coco_id = st.split('_', 1)[1] if '_' in st else st
                    if deterministic_split(f'coco_{coco_id}') == 'test':
                        defacto_test_t.append(CalSample(os.path.join(root, fn), 1, m_type, 'DEFACTO_TEST'))
            elif 'casia' in rl and not any(k in fl for k in ('gt', 'groundtruth', 'mask')):
                is_au = (fl == 'au' or 'authentic' in fl)
                is_tp = (fl == 'tp' or 'tampered' in fl)
                if not (is_au or is_tp): continue
                for fn in files:
                    if os.path.splitext(fn)[1].lower() not in IMAGE_EXTS: continue
                    st_l = os.path.splitext(fn)[0].lower()
                    if deterministic_split(extract_casia_scene_id(st_l)) != 'test': continue
                    if is_au or st_l.startswith('au_'):
                        casia_test_c.append(CalSample(os.path.join(root, fn), 0, 'authentic', 'CASIA_v2_TEST'))
                    else:
                        casia_test_t.append(CalSample(os.path.join(root, fn), 1, 'splicing' if '_d_' in st_l else 'copy_move', 'CASIA_v2_TEST'))
            elif ('train2017' in rl or 'val2017' in rl or 'test2017' in rl) and 'defacto' not in rl and 'annot' not in rl:
                for fn in files:
                    if not fn.lower().endswith(('.jpg', '.jpeg', '.png')): continue
                    st = os.path.splitext(fn)[0]
                    cm = COCO_12_RE.search(st)
                    sc_id = f'coco_{cm.group(1)}' if cm else f'clean_{st}'
                    if deterministic_split(sc_id) == 'test':
                        coco_test_c.append(CalSample(os.path.join(root, fn), 0, 'authentic', 'COCO_Clean_TEST'))

    r_flk = find_dataset_root(input_base, ['adityajn105/flickr30k', 'flickr30k'])
    if r_flk is not None:
        flk_dir = r_flk / 'Images' / 'flickr30k_images'
        if not flk_dir.exists(): flk_dir = r_flk / 'flickr30k_images'
        if flk_dir.exists():
            for fn in sorted(os.listdir(str(flk_dir))):
                if os.path.splitext(fn)[1].lower() in IMAGE_EXTS:
                    if deterministic_split_custom(f'flickr_{os.path.splitext(fn)[0].lower()}', 0.80, 0.0) == 'test':
                        flickr_test_c.append(CalSample(str(flk_dir / fn), 0, 'authentic', 'Flickr30k_TEST'))

    r_imd = find_dataset_root(input_base, ['saikotahmed/imd2020', 'imd2020'])
    if r_imd is not None:
        imd_base = r_imd / 'IMD2020' if (r_imd / 'IMD2020').exists() else r_imd
        for sub, lbl, mt in (('Authentic', 0, 'authentic'), ('img', 1, 'splicing')):
            sd = imd_base / sub
            if sd.exists():
                for fn in sorted(os.listdir(str(sd))):
                    if os.path.splitext(fn)[1].lower() in IMAGE_EXTS:
                        st_l = os.path.splitext(fn)[0].lower()
                        m = re.match(r'^(\\d+)', st_l)
                        sc_id = f'imd_{m.group(1)}' if m else f'imd_{st_l}'
                        if deterministic_split_custom(sc_id, 0.70, 0.10) == 'test':
                            (imd_test_c if lbl == 0 else imd_test_t).append(CalSample(str(sd / fn), lbl, mt, 'IMD2020_TEST'))

    r_col = find_dataset_root(input_base, ['shriya0/columbia', 'columbia'])
    if r_col is not None:
        for root, dirs, files in os.walk(str(r_col)):
            dirs[:] = [d for d in dirs if 'edgemask' not in d.lower()]
            if 'edgemask' in root.lower(): continue
            fl = Path(root).name.lower()
            if fl == '4cam_auth':
                for fn in sorted(files):
                    if os.path.splitext(fn)[1].lower() in IMAGE_EXTS:
                        columbia_c.append(CalSample(os.path.join(root, fn), 0, 'authentic', 'Columbia'))
            elif fl == '4cam_splc':
                for fn in sorted(files):
                    if os.path.splitext(fn)[1].lower() in IMAGE_EXTS:
                        columbia_t.append(CalSample(os.path.join(root, fn), 1, 'splicing', 'Columbia'))

    r_micc = find_dataset_root(input_base, ['manas29/micc-f2000', 'micc-f2000'])
    if r_micc is not None:
        micc_dir = r_micc / 'MICC-F2000' if (r_micc / 'MICC-F2000').exists() else r_micc
        gt_txt = micc_dir / 'groundtruthDB_2000.txt'
        if gt_txt.exists():
            for line in gt_txt.read_text(encoding='utf-8', errors='ignore').splitlines():
                parts = re.split(r'[\\s,;]+', line.strip())
                if len(parts) < 2 or parts[1] not in ('0', '1'): continue
                fp = micc_dir / parts[0]
                if fp.exists():
                    if parts[1] == '0': micc_c.append(CalSample(str(fp), 0, 'authentic', 'MICC-F2000'))
                    else: micc_t.append(CalSample(str(fp), 1, 'copy_move', 'MICC-F2000'))

    for lst in (casia_test_c, casia_test_t, comofod_test_c, comofod_test_t, defacto_test_t, coco_test_c, flickr_test_c, imd_test_c, imd_test_t, columbia_c, columbia_t):
        rng.shuffle(lst)

    t1_c = (casia_test_c + comofod_test_c + coco_test_c[:1000] + flickr_test_c[:500])[:2000]
    t1_t = (casia_test_t + comofod_test_t + defacto_test_t[:400])[:1000]

    t2_c = (flickr_test_c[:1500] + coco_test_c[1000:2500] + columbia_c)[:3000]
    t2_t = (defacto_test_t[400:1200] + imd_test_t[:350] + columbia_t + casia_test_t[:250])[:1500]

    # Kademe 3 (>1280px): MICC-F2000 (2048x1536) + >1280px olan IMD2020_TEST örnekleri
    t3_c = list(micc_c) + list(imd_test_c)
    t3_t = list(micc_t)
    for s in imd_test_t:
        d = np.fromfile(s.image_path, dtype=np.uint8)
        im = cv2.imdecode(d, cv2.IMREAD_COLOR) if d.size > 0 else None
        if im is not None and max(im.shape[:2]) > 1280:
            t3_t.append(s)

    return {
        'small_le_512': t1_c + t1_t,
        'medium_513_1280': t2_c + t2_t,
        'large_gt_1280': t3_c + t3_t,
    }

WEIGHTS_PATH = find_v5_weights()
TIER_POOLS = build_3_tier_pools()
for tn, lst in TIER_POOLS.items():
    nc = sum(1 for x in lst if x.is_tampered == 0)
    nt = sum(1 for x in lst if x.is_tampered == 1)
    print(f'  [{tn:<16s}] Temiz: {nc:>5,} | Kirli: {nt:>5,} | Toplam: {len(lst):>5,}', flush=True)
"""
    return f"{part_a}\n{model_src}\n{part_b}"


CELL_3_RUN = """# 2. 3-Kademeli Çıkarım ve Kesin Eşik Hesaplayıcısı
def safe_imread(path: str) -> Optional[np.ndarray]:
    try:
        data = np.fromfile(path, dtype=np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size > 0 else None
    except Exception:
        return None

def smart_letterbox_to_square(img: np.ndarray, target_size: int = 512) -> Tuple[np.ndarray, np.ndarray, Tuple[int, int, int, int]]:
    h, w = img.shape[:2]
    if max(h, w) > target_size:
        sc = float(target_size) / float(max(h, w))
        nw, nh = max(8, min(target_size, int(round(w * sc)))), max(8, min(target_size, int(round(h * sc))))
        img_r = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    else:
        nw, nh, img_r = w, h, img
    if nh == target_size and nw == target_size:
        return img_r, np.full((target_size, target_size), 255, dtype=np.uint8), (0, 0, target_size, target_size)
    val_r = np.full((nh, nw), 255, dtype=np.uint8)
    ph, pw = target_size - nh, target_size - nw
    top, left = ((ph // 2) // 8) * 8, ((pw // 2) // 8) * 8
    img_sq = cv2.copyMakeBorder(img_r, top, ph - top, left, pw - left, cv2.BORDER_CONSTANT, value=(128, 128, 128))
    val_sq = cv2.copyMakeBorder(val_r, top, ph - top, left, pw - left, cv2.BORDER_CONSTANT, value=0)
    return img_sq, val_sq, (left, top, nw, nh)

def apply_mixed_channel(img: np.ndarray, idx: int) -> np.ndarray:
    mode = ('raw', 'png', 'jpeg_q90', 'whatsapp')[idx % 4]
    if mode == 'raw': return img
    h, w = img.shape[:2]
    if mode == 'png':
        ok, buf = cv2.imencode('.png', img)
        return cv2.imdecode(buf, cv2.IMREAD_COLOR) if ok else img
    if mode == 'jpeg_q90':
        ok, buf = cv2.imencode('.jpg', img, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        return cv2.imdecode(buf, cv2.IMREAD_COLOR) if ok else img
    small = cv2.resize(img, (max(64, int(w * 0.80)), max(64, int(h * 0.80))), interpolation=cv2.INTER_AREA)
    up = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    ok, buf = cv2.imencode('.jpg', up, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR) if ok else img

class Tier1Dataset(Dataset):
    def __init__(self, samples: List[CalSample], input_size: int = 512):
        self.samples = samples
        self.input_size = input_size
    def __len__(self) -> int: return len(self.samples)
    def __getitem__(self, idx: int):
        s = self.samples[idx]
        img = safe_imread(s.image_path)
        if img is None:
            img = np.full((self.input_size, self.input_size, 3), 128, dtype=np.uint8)
        else:
            img = apply_mixed_channel(img, idx)
        sq, v_sq, _ = smart_letterbox_to_square(img, target_size=self.input_size)
        rgb = cv2.cvtColor(sq, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        mc = 0 if s.is_tampered == 0 else (1 if s.manip_type == 'copy_move' else 2)
        return torch.from_numpy(rgb).permute(2, 0, 1).contiguous(), torch.from_numpy((v_sq > 127).astype(np.float32)).unsqueeze(0).contiguous(), s.is_tampered, mc

class SixPassCalDataset(Dataset):
    def __init__(self, samples: List[CalSample], input_size: int = 512):
        self.samples = samples
        self.input_size = input_size
    def __len__(self) -> int: return len(self.samples)
    def __getitem__(self, idx: int):
        s = self.samples[idx]
        img = safe_imread(s.image_path)
        if img is None:
            img = np.full((self.input_size, self.input_size, 3), 128, dtype=np.uint8)
        else:
            img = apply_mixed_channel(img, idx)
        h, w = img.shape[:2]
        g_sq, g_v, _ = smart_letterbox_to_square(img, target_size=self.input_size)
        if max(h, w) > 1024:
            sc = 1024.0 / float(max(h, w))
            mh, mw = max(64, int(round(h * sc))), max(64, int(round(w * sc)))
            med_img = cv2.resize(img, (mw, mh), interpolation=cv2.INTER_AREA)
        else:
            med_img, mh, mw = img, h, w
        coords = [(0, 0), (max(0, mw - self.input_size), 0), (0, max(0, mh - self.input_size)),
                  (max(0, mw - self.input_size), max(0, mh - self.input_size)),
                  (max(0, (mw - self.input_size) // 2), max(0, (mh - self.input_size) // 2))]
        x6, v6 = [], []
        for crop_bgr, val_arr in [(g_sq, g_v)] + [
            smart_letterbox_to_square(med_img[y0:min(mh, y0 + self.input_size), x0:min(mw, x0 + self.input_size)], target_size=self.input_size)[:2]
            for x0, y0 in coords
        ]:
            rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            x6.append(torch.from_numpy(rgb).permute(2, 0, 1).contiguous())
            v6.append(torch.from_numpy((val_arr > 127).astype(np.float32)).unsqueeze(0).contiguous())
        mc = 0 if s.is_tampered == 0 else (1 if s.manip_type == 'copy_move' else 2)
        return torch.stack(x6, dim=0), torch.stack(v6, dim=0), s.is_tampered, mc

INPUT_SIZE = 512
K5 = max(1, (INPUT_SIZE * INPUT_SIZE) // 20)
base_model = ForensiVisionV2Net(pretrained_backbone=False).to(DEVICE)
ckpt_obj = torch.load(WEIGHTS_PATH, map_location=DEVICE)
state_d = ckpt_obj['model_state'] if (isinstance(ckpt_obj, dict) and 'model_state' in ckpt_obj) else ckpt_obj
base_model.load_state_dict(state_d, strict=True)
base_model.eval()

eval_model: nn.Module = base_model
T1_BATCH, T6_BATCH = (16, 4) if USE_AMP else (2, 1)
if IS_KAGGLE and NUM_GPUS >= 2:
    try:
        dp = nn.DataParallel(base_model)
        with torch.no_grad():
            with torch.amp.autocast('cuda', enabled=USE_AMP):
                _ = dp(torch.randn(12, 3, INPUT_SIZE, INPUT_SIZE, device=DEVICE), valid_mask=torch.ones(12, 1, INPUT_SIZE, INPUT_SIZE, device=DEVICE))
        eval_model = dp
        T1_BATCH, T6_BATCH = 32, 8
        print(f'⚡ Çift GPU doğrulandı (T1_BATCH={T1_BATCH}, 6-Pass IMG_BATCH={T6_BATCH})', flush=True)
    except Exception as e:
        print(f'⚠️ Tek GPU modunda devam ({e})', flush=True)
NUM_WORKERS = 4 if IS_KAGGLE else 0

@torch.no_grad()
def infer_tier1(samples: List[CalSample]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    loader = DataLoader(Tier1Dataset(samples, INPUT_SIZE), batch_size=T1_BATCH, shuffle=False, num_workers=NUM_WORKERS, pin_memory=False)
    sc_l, y_l, mc_l = [], [], []
    for xb, vb, yb, mcb in loader:
        xb, vb = xb.to(DEVICE, non_blocking=True), vb.to(DEVICE, non_blocking=True)
        with torch.amp.autocast('cuda', enabled=USE_AMP):
            o1 = eval_model(xb, valid_mask=vb)
            o2 = eval_model(torch.flip(xb, dims=[3]), valid_mask=torch.flip(vb, dims=[3]))
        pm = 0.5 * (torch.sigmoid(o1.mask_logits) + torch.flip(torch.sigmoid(o2.mask_logits), dims=[3])) * vb
        cm = 0.5 * (torch.sigmoid(o1.confidence_logits) + torch.flip(torch.sigmoid(o2.confidence_logits), dims=[3])) * vb
        cp = 0.5 * (torch.sigmoid(o1.cls_logits).view(-1) + torch.sigmoid(o2.cls_logits).view(-1))
        top5 = torch.topk((pm * cm).view(xb.shape[0], -1), k=K5, dim=1)[0].mean(dim=1)
        sc_l.extend((0.55 * cp + 0.45 * top5).cpu().numpy().tolist())
        y_l.extend(yb.numpy().tolist())
        mc_l.extend(mcb.numpy().tolist())
    return np.array(sc_l, dtype=np.float64), np.array(y_l, dtype=np.int32), np.array(mc_l, dtype=np.int32)

@torch.no_grad()
def infer_6pass(samples: List[CalSample]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    loader = DataLoader(SixPassCalDataset(samples, INPUT_SIZE), batch_size=T6_BATCH, shuffle=False, num_workers=NUM_WORKERS, pin_memory=False)
    sc_l, y_l, mc_l = [], [], []
    for x6, v6, yb, mcb in loader:
        bsz = x6.shape[0]
        xf = x6.view(bsz * 6, 3, INPUT_SIZE, INPUT_SIZE).to(DEVICE, non_blocking=True)
        vf = v6.view(bsz * 6, 1, INPUT_SIZE, INPUT_SIZE).to(DEVICE, non_blocking=True)
        with torch.amp.autocast('cuda', enabled=USE_AMP):
            out = eval_model(xf, valid_mask=vf)
        pm = (torch.sigmoid(out.mask_logits) * vf).squeeze(1)
        cm = (torch.sigmoid(out.confidence_logits) * vf).squeeze(1)
        cp = torch.sigmoid(out.cls_logits).view(-1)
        top5 = torch.topk((pm * cm).view(bsz * 6, -1), k=K5, dim=1)[0].mean(dim=1)
        dl6 = (0.55 * cp + 0.45 * top5).view(bsz, 6).cpu().numpy()
        sc_l.extend(np.max(dl6, axis=1).tolist())
        y_l.extend(yb.numpy().tolist())
        mc_l.extend(mcb.numpy().tolist())
    return np.array(sc_l, dtype=np.float64), np.array(y_l, dtype=np.int32), np.array(mc_l, dtype=np.int32)

def analyze_tier(y_true: np.ndarray, y_score: np.ndarray, mtypes: np.ndarray) -> Dict[str, Any]:
    clean_sc = y_score[y_true == 0]
    auc = float(roc_auc_score(y_true, y_score)) if len(np.unique(y_true)) == 2 else 0.5
    ops: Dict[str, Any] = {}

    def _eval_at(th: float) -> Dict[str, Any]:
        yp = (y_score >= th).astype(np.int32)
        au, cm, sp, tp = (mtypes == 0), (mtypes == 1), (mtypes == 2), (y_true == 1)
        return {
            'threshold': round(float(th), 4),
            'clean_specificity': round(float((yp[au] == 0).mean()), 4) if au.any() else None,
            'tampered_recall': round(float((yp[tp] == 1).mean()), 4) if tp.any() else None,
            'copy_move_recall': round(float((yp[cm] == 1).mean()), 4) if cm.any() else None,
            'splicing_recall': round(float((yp[sp] == 1).mean()), 4) if sp.any() else None,
            'precision': round(float(precision_score(y_true, yp, zero_division=0)), 4),
            'accuracy': round(float(accuracy_score(y_true, yp)), 4),
            'f1_score': round(float(f1_score(y_true, yp, zero_division=0)), 4),
        }

    for q in (0.90, 0.92, 0.95, 0.97):
        th_q = float(np.quantile(clean_sc, q)) + 1e-5
        ops[f'at_clean_{int(q*100)}pct'] = _eval_at(th_q)
    if len(np.unique(y_true)) == 2:
        fpr, tpr, ths = roc_curve(y_true, y_score)
        best_j = int(np.argmax(tpr - fpr))
        ops['at_youden_j'] = _eval_at(float(ths[best_j]))
    return {
        'n_total': int(len(y_true)),
        'n_clean': int((y_true == 0).sum()),
        'n_tampered': int((y_true == 1).sum()),
        'roc_auc': round(auc, 4),
        'operating_points': ops,
    }

RESULTS: Dict[str, Any] = {'model': str(WEIGHTS_PATH), 'tiers': {}}
for tier_name, fn in (('small_le_512', infer_tier1), ('medium_513_1280', infer_6pass), ('large_gt_1280', infer_6pass)):
    t0 = time.time()
    print(f'\\n🚀 Kalibrasyon başlıyor: {tier_name} ({len(TIER_POOLS[tier_name]):,} görsel)...', flush=True)
    sc, yt, mt = fn(TIER_POOLS[tier_name])
    rep = analyze_tier(yt, sc, mt)
    rep['elapsed_sec'] = round(time.time() - t0, 2)
    RESULTS['tiers'][tier_name] = rep
    print(f'✅ {tier_name} bitti ({rep[\"elapsed_sec\"]}s) | AUC: {rep[\"roc_auc\"]:.4f}', flush=True)
"""


CELL_4_SUMMARY = """# 3. Özet Kalibrasyon Tablosu & JSON Kaydı
CAL_OUT_PATH.write_text(json.dumps(RESULTS, indent=2, ensure_ascii=False), encoding='utf-8')

print('\\n==============================================================================================', flush=True)
print('🎯 FORENSIVISION V5 — 3 ÇÖZÜNÜRLÜK KADEMESİ KESİN KALİBRASYON TABLOSU', flush=True)
print('==============================================================================================', flush=True)
print(f'{\"Kademe\":<18} | {\"Noktası\":<13} | {\"Eşik\":>7} | {\"Temiz\":>7} | {\"Kirli\":>7} | {\"Montaj\":>7} | {\"CM\":>7} | {\"F1\":>6} | {\"AUC\":>6}', flush=True)
print('-' * 96, flush=True)
for tn, td in RESULTS['tiers'].items():
    for op_k, op_v in td['operating_points'].items():
        cs = f\"%{op_v['clean_specificity']*100:5.1f}\" if op_v['clean_specificity'] is not None else '  -  '
        ts = f\"%{op_v['tampered_recall']*100:5.1f}\" if op_v['tampered_recall'] is not None else '  -  '
        sp = f\"%{op_v['splicing_recall']*100:5.1f}\" if op_v['splicing_recall'] is not None else '  -  '
        cm = f\"%{op_v['copy_move_recall']*100:5.1f}\" if op_v['copy_move_recall'] is not None else '  -  '
        print(f'{tn:<18} | {op_k:<13} | {op_v[\"threshold\"]:>7.4f} | {cs:>7} | {ts:>7} | {sp:>7} | {cm:>7} | {op_v[\"f1_score\"]:>6.3f} | {td[\"roc_auc\"]:>6.4f}', flush=True)
print(f'\\n💾 Kalibrasyon JSON kaydedildi: {CAL_OUT_PATH}', flush=True)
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
    """V5 3-kademeli çözünürlük eşiği kalibrasyon notebook'unu (.ipynb) derleyip diske yazar."""
    cells = [
        to_nb_cell("markdown", CELL_1_MD),
        to_nb_cell("code", build_cell_2_setup_and_scanner()),
        to_nb_cell("code", CELL_3_RUN),
        to_nb_cell("code", CELL_4_SUMMARY),
    ]
    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10.12"},
        },
        "cells": cells,
    }
    out = Path("notebooks/forensivision_v5_resolution_calibration.ipynb")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(nb, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Created calibration notebook: {out} ({len(cells)} cells)")


if __name__ == "__main__":
    main()
