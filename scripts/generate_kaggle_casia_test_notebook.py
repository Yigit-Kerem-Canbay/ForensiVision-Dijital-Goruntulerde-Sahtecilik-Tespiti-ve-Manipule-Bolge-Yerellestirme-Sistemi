"""
ForensiVision v2 — Kaggle Bağımsız CASIA v2 Zero-Shot Değerlendirme Notebook Üreticisi.

Bu betik çalıştırıldığında `notebooks/forensivision_v2_casia_test.ipynb` dosyasını üretir.
Eğitim yapmaz; daha önce eğitilmiş 8-epoch `forensivision_v2_best.pt` ağırlıklarını
yükleyerek Kaggle'daki CASIA 2.0 veri setinin tamamı (~12.614 fotoğraf) üzerinde
~8-10 dakikada kapsamlı Zero-Shot dış test raporu çıkarır.
"""

from __future__ import annotations

import json
from pathlib import Path


CELL_1_MD = """# 🛡️ ForensiVision v2 — CASIA v2 Bağımsız Dış Değerlendirme (Zero-Shot Test)

Bu notebook **yeniden eğitim yapmaz**; 8-epoch sonunda elde edilen en iyi model ağırlıklarını (`forensivision_v2_best.pt`) yükleyerek eğitimde **hiç görülmemiş** **CASIA v2** veri setinin tamamı (~12.614 görüntü) üzerinde bağımsız dış test gerçekleştirir.

- **Süre:** T4 GPU üzerinde ~8–10 dakika.
- **Kapsam:** Tüm `Au` (Temiz), `Tp` Copy-Move (`_S_`) ve `Tp` Splicing (`_D_`) örnekleri + Groundtruth piksel maskeleri.
- **Ön-İşleme:** Eğitimle birebir aynı 8-piksel hizalı sabit gri (`128`) `letterbox_to_square(512)` + `valid_mask` + yatay çevirme TTA.
- **Çıktı:** `/kaggle/working/casia_v2_zeroshot_report.json` ve detaylı Türkçe başarı tablosu."""


def _read_model_source() -> str:
    """`src/forensivision/models/forensivision_v2.py` dosyasını bağımsız olarak gömer."""
    m_path = Path("src/forensivision/models/forensivision_v2.py")
    m_code = m_path.read_text(encoding="utf-8")
    m_code = m_code.replace("from __future__ import annotations", "")
    return m_code.strip()


def build_cell_2_setup() -> str:
    """Donanım kurulumu ve ForensiVisionV2Net model kodunu içeren 2. notebook hücresini oluşturur."""
    model_src = _read_model_source()
    setup_header = """# 1. Donanım, Kütüphane Kurulumu ve ForensiVisionV2Net Mimarisi
import os
import re
import json
import time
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

IS_KAGGLE = Path('/kaggle/input').exists()
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
USE_AMP = (DEVICE.type == 'cuda')
OUTPUT_DIR = Path('/kaggle/working') if IS_KAGGLE else Path('data/output')
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print(f'🚀 Ortam : {"Kaggle Cloud" if IS_KAGGLE else "Yerel Bilgisayar"}', flush=True)
print(f'🚀 Cihaz : {DEVICE} (AMP: {USE_AMP})', flush=True)
if USE_AMP:
    for g_idx in range(torch.cuda.device_count()):
        print(f'   GPU [{g_idx}] : {torch.cuda.get_device_name(g_idx)}', flush=True)
"""
    return f"{setup_header}\n{model_src}"


CELL_3_SCANNER = """# 2. Ağırlık Bulucu (forensivision_v2_best.pt) ve CASIA v2 Veri Seti Tarayıcısı
IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.tif', '.tiff', '.bmp'}

@dataclass
class CasiaSample:
    image_path: str
    mask_path: Optional[str]
    is_tampered: int      # 0: Temiz (Au), 1: Kirli (Tp)
    manip_type: str       # 'authentic' | 'copy_move' | 'splicing'

def find_best_weights(search_roots: List[Path]) -> Path:
    candidates: List[Path] = []
    for root_base in search_roots:
        if not root_base.exists():
            continue
        for r_root, _, r_files in os.walk(str(root_base)):
            if 'forensivision_v2_best.pt' in r_files:
                candidates.append(Path(r_root) / 'forensivision_v2_best.pt')

    if not candidates:
        raise FileNotFoundError(
            '❌ HATA: forensivision_v2_best.pt bulunamadı! '
            'Lütfen sağ paneldeki "+ Add Input" butonundan 8-epoch model veri setinizi ekleyin.'
        )

    # Eğer hem pilot hem final ağırlıklar varsa, içinde 'pilot' geçmeyen 8-epoch modelini önceliklendir
    non_pilot = [p for p in candidates if 'pilot' not in str(p).lower()]
    chosen = non_pilot[0] if non_pilot else candidates[0]
    size_mb = chosen.stat().st_size / (1024.0 * 1024.0)
    print(f'📦 Seçilen model ağırlığı: {chosen} ({size_mb:.2f} MB)', flush=True)
    if len(candidates) > 1:
        print(f'   ℹ️ Bulunan tüm adaylar: {[str(c) for c in candidates]}', flush=True)
    if 'pilot' in str(chosen).lower():
        print('   ⚠️ UYARI: Seçilen yolda "pilot" kelimesi geçiyor; 8-epoch final modeli eklediğinizden emin olun!', flush=True)
    return chosen

def scan_casia_v2(search_roots: List[Path]) -> List[CasiaSample]:
    t0 = time.time()
    gt_map: Dict[str, str] = {}

    # 1. Geçiş: Groundtruth maskelerini topla
    for root_base in search_roots:
        if not root_base.exists():
            continue
        for root, _, files in os.walk(str(root_base)):
            if not files:
                continue
            rl = root.lower()
            folder_l = Path(root).name.lower()
            if 'casia' in rl and any(k in folder_l for k in ('gt', 'groundtruth', 'mask')):
                for fn in files:
                    ext = os.path.splitext(fn)[1].lower()
                    if ext not in IMAGE_EXTS:
                        continue
                    stem_l = os.path.splitext(fn)[0].lower()
                    clean_k = re.sub(r'_gt$', '', stem_l)
                    gt_map[clean_k] = os.path.join(root, fn)

    # 2. Geçiş: Au (Temiz) ve Tp (Sahte) görsellerini topla
    samples: List[CasiaSample] = []
    seen_paths = set()
    for root_base in search_roots:
        if not root_base.exists():
            continue
        for root, _, files in os.walk(str(root_base)):
            if not files:
                continue
            rl = root.lower()
            folder_l = Path(root).name.lower()
            if 'casia' not in rl:
                continue
            if any(k in folder_l for k in ('gt', 'groundtruth', 'mask')):
                continue

            is_au_dir = (folder_l == 'au' or 'authentic' in folder_l)
            is_tp_dir = (folder_l == 'tp' or 'tampered' in folder_l)
            if not (is_au_dir or is_tp_dir):
                continue

            for fn in sorted(files):
                ext = os.path.splitext(fn)[1].lower()
                if ext not in IMAGE_EXTS:
                    continue
                img_p = os.path.join(root, fn)
                if img_p in seen_paths:
                    continue
                seen_paths.add(img_p)

                stem_l = os.path.splitext(fn)[0].lower()
                if is_au_dir or stem_l.startswith('au_'):
                    samples.append(CasiaSample(img_p, None, 0, 'authentic'))
                elif is_tp_dir or stem_l.startswith('tp_'):
                    gt_p = gt_map.get(stem_l)
                    m_type = 'splicing' if '_d_' in stem_l else 'copy_move'
                    samples.append(CasiaSample(img_p, gt_p, 1, m_type))

    if not samples:
        raise FileNotFoundError(
            '❌ HATA: CASIA v2 görselleri bulunamadı! '
            'Lütfen sağ paneldeki "+ Add Input" butonundan CASIA 2.0 veri setini (divg07) ekleyin.'
        )

    n_au = sum(1 for s in samples if s.manip_type == 'authentic')
    n_cm = sum(1 for s in samples if s.manip_type == 'copy_move')
    n_sp = sum(1 for s in samples if s.manip_type == 'splicing')
    n_masked = sum(1 for s in samples if s.is_tampered == 1 and s.mask_path is not None)
    print(
        f'✅ CASIA v2 taraması tamamlandı ({time.time() - t0:.2f} sn) — Toplam: {len(samples)} görsel\\n'
        f'   • Temiz (Au)          : {n_au}\\n'
        f'   • Copy-Move (Tp_S)    : {n_cm}\\n'
        f'   • Splicing (Tp_D)     : {n_sp}\\n'
        f'   • Eşleşen GT Maskesi  : {n_masked}/{n_cm + n_sp}',
        flush=True,
    )
    return samples

SEARCH_ROOTS = [Path('/kaggle/input')] if IS_KAGGLE else [Path('models/v2_trained'), Path('data/raw/casia')]
WEIGHTS_PATH = find_best_weights(SEARCH_ROOTS)
CASIA_SAMPLES = scan_casia_v2([Path('/kaggle/input')] if IS_KAGGLE else [Path('data/raw/casia')])
"""


CELL_4_INFER = """# 3. Letterbox Ön-İşleme ve Toplu GPU + TTA Çıkarımı
def safe_imread(path: str, flags: int = cv2.IMREAD_COLOR) -> Optional[np.ndarray]:
    try:
        data = np.fromfile(path, dtype=np.uint8)
        if data.size == 0:
            return None
        return cv2.imdecode(data, flags)
    except Exception:
        return None

def letterbox_to_square(
    img: np.ndarray,
    mask: np.ndarray,
    target_size: int = 512,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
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

class CasiaEvalDataset(Dataset):
    def __init__(self, samples: List[CasiaSample], input_size: int = 512) -> None:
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

        img_sq, msk_sq, val_sq = letterbox_to_square(img, msk, target_size=self.input_size)
        rgb = cv2.cvtColor(img_sq, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        x_t = torch.from_numpy(rgb).permute(2, 0, 1).contiguous()
        m_t = torch.from_numpy((msk_sq > 127).astype(np.float32)).unsqueeze(0).contiguous()
        v_t = torch.from_numpy((val_sq > 127).astype(np.float32)).unsqueeze(0).contiguous()

        manip_code = 0 if s.manip_type == 'authentic' else (1 if s.manip_type == 'copy_move' else 2)
        return x_t, m_t, v_t, torch.tensor(has_mask, dtype=torch.long), torch.tensor(s.is_tampered, dtype=torch.long), torch.tensor(manip_code, dtype=torch.long)

INPUT_SIZE = 512
BATCH_SIZE = 16 if USE_AMP else 4
NUM_WORKERS = 2 if IS_KAGGLE else 0

eval_ds = CasiaEvalDataset(CASIA_SAMPLES, input_size=INPUT_SIZE)
eval_loader = DataLoader(eval_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=False)

model = ForensiVisionV2Net(pretrained_backbone=False).to(DEVICE)
ckpt_obj = torch.load(WEIGHTS_PATH, map_location=DEVICE)
state_d = ckpt_obj['model_state'] if (isinstance(ckpt_obj, dict) and 'model_state' in ckpt_obj) else ckpt_obj
model.load_state_dict(state_d, strict=True)
model.eval()
print('✅ ForensiVisionV2Net ağırlıkları strict=True ile başarıyla yüklendi.', flush=True)

all_scores, all_targets, all_mtypes = [], [], []
px_stats = {
    'copy_move': {'iou': [], 'dice': [], 'precision': [], 'recall': []},
    'splicing': {'iou': [], 'dice': [], 'precision': [], 'recall': []},
    'authentic': {'raw_pos_ratio': []},
}

k5 = max(1, (INPUT_SIZE * INPUT_SIZE) // 20)
total_batches = len(eval_loader)
log_step = max(1, total_batches // 10)
t_inf0 = time.time()

with torch.no_grad():
    for b_idx, (x_b, m_b, v_b, hm_b, y_b, mc_b) in enumerate(eval_loader):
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
        dl_scores = (0.55 * cls_p_tta + 0.45 * top5).cpu().numpy()

        all_scores.extend(dl_scores.tolist())
        all_targets.extend(y_b.numpy().tolist())
        all_mtypes.extend(mc_b.numpy().tolist())

        pred_bin = (prob_m >= 0.5).float() * v_b
        gt_bin = m_b * v_b
        tp_px = (pred_bin * gt_bin).sum(dim=(1, 2, 3)).cpu().numpy()
        pred_sum = pred_bin.sum(dim=(1, 2, 3)).cpu().numpy()
        gt_sum = gt_bin.sum(dim=(1, 2, 3)).cpu().numpy()
        valid_sum = v_b.sum(dim=(1, 2, 3)).cpu().numpy()

        for i in range(x_b.shape[0]):
            mc_val = int(mc_b[i].item())
            hm_val = int(hm_b[i].item())
            if mc_val == 0:
                px_stats['authentic']['raw_pos_ratio'].append(float(pred_sum[i] / max(valid_sum[i], 1.0)))
            elif hm_val == 1:
                m_key = 'copy_move' if mc_val == 1 else 'splicing'
                tp_v = float(tp_px[i])
                p_v = float(pred_sum[i])
                g_v = float(gt_sum[i])
                union_v = p_v + g_v - tp_v
                px_stats[m_key]['iou'].append(tp_v / (union_v + 1e-6))
                px_stats[m_key]['dice'].append((2.0 * tp_v) / (p_v + g_v + 1e-6))
                px_stats[m_key]['precision'].append(tp_v / (p_v + 1e-6) if p_v > 0 else 0.0)
                px_stats[m_key]['recall'].append(tp_v / (g_v + 1e-6) if g_v > 0 else 0.0)

        if (b_idx + 1) % log_step == 0 or (b_idx + 1) == total_batches:
            el = time.time() - t_inf0
            pct = 100.0 * (b_idx + 1) / total_batches
            print(f'   ⏳ İlerleme: {b_idx + 1}/{total_batches} batch (%{pct:.0f}) | Süre: {el:.1f} sn', flush=True)

print(f'⚡ Tüm çıkarım tamamlandı ({time.time() - t_inf0:.1f} sn).', flush=True)
"""


CELL_5_REPORT = """# 4. Kapsamlı Metrik Raporu ve JSON Kaydı
y_true = np.array(all_targets, dtype=np.int32)
y_score = np.array(all_scores, dtype=np.float64)
mtypes = np.array(all_mtypes, dtype=np.int32)  # 0: authentic, 1: copy_move, 2: splicing

au_mask = (mtypes == 0)
cm_mask = (mtypes == 1)
sp_mask = (mtypes == 2)
roc_auc = float(roc_auc_score(y_true, y_score))

def eval_at_threshold(th: float, label: str) -> Dict[str, Any]:
    y_pred = (y_score >= th).astype(np.int32)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    spec = float((y_pred[au_mask] == 0).mean()) if au_mask.any() else 0.0
    cm_rec = float((y_pred[cm_mask] == 1).mean()) if cm_mask.any() else 0.0
    sp_rec = float((y_pred[sp_mask] == 1).mean()) if sp_mask.any() else 0.0
    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))

    print(
        f'  📌 {label:36s} (Eşik={th:.4f}) -> '
        f'Temiz(Spec): %{spec*100:5.1f} | CM(Rec): %{cm_rec*100:5.1f} | Splice(Rec): %{sp_rec*100:5.1f} | '
        f'Acc: %{acc*100:5.1f} | Prec: %{prec*100:5.1f} | F1: {f1:.3f}',
        flush=True,
    )
    return {
        'threshold': round(float(th), 4),
        'clean_specificity': round(spec, 4),
        'copy_move_recall': round(cm_rec, 4),
        'splicing_recall': round(sp_rec, 4),
        'accuracy': round(acc, 4),
        'precision': round(prec, 4),
        'recall': round(rec, 4),
        'f1_score': round(f1, 4),
        'roc_auc': round(roc_auc, 4),
        'confusion_matrix': {'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp)},
    }

print('\\n📊 [CASIA v2 ZERO-SHOT DIŞ TEST RAPORU — GÖRÜNTÜ SEVİYESİ]', flush=True)
print(f'   Toplam: {len(y_true)} | Temiz: {int(au_mask.sum())} | Copy-Move: {int(cm_mask.sum())} | Splicing: {int(sp_mask.sum())}', flush=True)
print(f'   🏆 Genel ROC-AUC: {roc_auc:.4f}\\n', flush=True)

res_cal = eval_at_threshold(0.4227, 'Kalibreli V2 Eşiği (dl_only)')
res_def = eval_at_threshold(0.5000, 'Varsayılan Eşik (0.50)')

print('\\n🎯 [POST-HOC ROC ÇALIŞMA NOKTALARI (Temiz Özgüllük Hedeflerine Göre)]', flush=True)
posthoc_ops = {}
for target_spec in (0.90, 0.92, 0.95):
    th_op = float(np.quantile(y_score[au_mask], target_spec)) if au_mask.any() else 0.50
    posthoc_ops[f'target_spec_{int(target_spec*100)}'] = eval_at_threshold(
        th_op, f'Post-Hoc Hedef Spec %{int(target_spec*100)}'
    )

pixel_loc = {
    'copy_move': {k: round(float(np.mean(v)), 4) if v else 0.0 for k, v in px_stats['copy_move'].items()},
    'splicing': {k: round(float(np.mean(v)), 4) if v else 0.0 for k, v in px_stats['splicing'].items()},
    'clean_raw_positive_pixel_ratio': round(float(np.mean(px_stats['authentic']['raw_pos_ratio'])), 5) if px_stats['authentic']['raw_pos_ratio'] else 0.0,
    'copy_move_masked_count': len(px_stats['copy_move']['iou']),
    'splicing_masked_count': len(px_stats['splicing']['iou']),
}

print('\\n📍 [CASIA v2 PİKSEL SEVİYESİ YERELLEŞTİRME (GT Maskesi Olanlar)]', flush=True)
print(
    f'   • Copy-Move ({pixel_loc["copy_move_masked_count"]} görsel) -> '
    f'IoU: {pixel_loc["copy_move"]["iou"]:.4f} | Dice: {pixel_loc["copy_move"]["dice"]:.4f} | '
    f'Prec: {pixel_loc["copy_move"]["precision"]:.4f} | Rec: {pixel_loc["copy_move"]["recall"]:.4f}',
    flush=True,
)
print(
    f'   • Splicing  ({pixel_loc["splicing_masked_count"]} görsel) -> '
    f'IoU: {pixel_loc["splicing"]["iou"]:.4f} | Dice: {pixel_loc["splicing"]["dice"]:.4f} | '
    f'Prec: {pixel_loc["splicing"]["precision"]:.4f} | Rec: {pixel_loc["splicing"]["recall"]:.4f}',
    flush=True,
)
print(f'   • Temiz Ham Pozitif Piksel Oranı: %{pixel_loc["clean_raw_positive_pixel_ratio"]*100:.3f}', flush=True)

report_obj = {
    'weights_path': str(WEIGHTS_PATH),
    'dataset_summary': {
        'total_evaluated': int(len(y_true)),
        'authentic_count': int(au_mask.sum()),
        'copy_move_count': int(cm_mask.sum()),
        'splicing_count': int(sp_mask.sum()),
        'inference_seconds': round(time.time() - t_inf0, 2),
    },
    'roc_auc': round(roc_auc, 4),
    'calibrated_threshold_0_4227': res_cal,
    'default_threshold_0_50': res_def,
    'posthoc_operating_points': posthoc_ops,
    'pixel_localization': pixel_loc,
}

out_json_path = OUTPUT_DIR / 'casia_v2_zeroshot_report.json'
out_json_path.write_text(json.dumps(report_obj, indent=2, ensure_ascii=False), encoding='utf-8')
print(f'\\n💾 Tam rapor kaydedildi: {out_json_path}', flush=True)
"""


def build_casia_notebook_file(out_path: str | Path = "notebooks/forensivision_v2_casia_test.ipynb") -> Path:
    """Tüm hücreleri birleştirerek CASIA v2 Zero-Shot değerlendirme notebook'unu (.ipynb) üretir."""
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
            make_code_cell(build_cell_2_setup()),
            make_code_cell(CELL_3_SCANNER),
            make_code_cell(CELL_4_INFER),
            make_code_cell(CELL_5_REPORT),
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
    saved = build_casia_notebook_file()
    print(f"Created Kaggle CASIA v2 test notebook at: {saved}")
