"""
ForensiVision V1 -> V5 Gelişim Serüveni Rapor Grafikleri Üreticisi (300 DPI).

Yerel doğrulanmış JSON raporlarını (`data/output/*.json`) okur; eksik olan
Kaggle mega-benchmark metriklerinde ise doğrulanmış kayıtlı sonuçları kullanarak
`docs/figures/` altına 5 adet sunuma/rapora hazır yüksek çözünürlüklü PNG üretir.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "docs" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Modern, akademik koyu-çizgi / temiz arka plan teması
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#cbd5e1",
        "axes.linewidth": 0.9,
        "axes.grid": True,
        "grid.color": "#e2e8f0",
        "grid.linestyle": "--",
        "grid.linewidth": 0.7,
        "axes.axisbelow": True,
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#f8fafc",
        "savefig.dpi": 300,
    }
)

C_NAVY = "#0f172a"
C_SLATE = "#64748b"
C_CYAN = "#0891b2"
C_BLUE = "#2563eb"
C_INDIGO = "#4f46e5"
C_EMERALD = "#059669"
C_AMBER = "#d97706"
C_ROSE = "#e11d48"


def _load_json(rel_path: str) -> dict[str, Any]:
    """Proje köküne göre göreli yoldaki JSON rapor dosyasını güvenli biçimde okur."""
    p = ROOT / rel_path
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}


def fig1_dataset_and_training_growth() -> None:
    """Şekil 1: V1'den V5'e veri seti büyümesini ve V5 kaynak dağılımını çizer."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), gridspec_kw={"width_ratios": [1.15, 1.0]})

    versions = ["V1\n(Klasik)", "V2 Pilot\n(İlk DL)", "V2 Ana\n(Geniş)", "V3 / V4\n(Tam Set)", "V5\n(Nihai)"]
    totals_k = [0.0, 10.0, 298.5, 311.015, 345.222]
    colors = ["#94a3b8", "#38bdf8", "#2563eb", "#4f46e5", "#059669"]

    bars = ax1.bar(versions, totals_k, color=colors, width=0.58, edgecolor="#0f172a", linewidth=0.6)
    for bar, val in zip(bars, totals_k):
        label = "Eğitim Yok\n(SIFT/ELA)" if val == 0 else f"{val:,.1f}K".replace(",", ".")
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            val + (16 if val == 0 else 8),
            label,
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
            color=C_NAVY,
        )

    ax1.set_title("A) Versiyonlara Göre Toplam Veri Seti Büyümesi", fontsize=11.5, fontweight="bold", color=C_NAVY, pad=12)
    ax1.set_ylabel("Toplam Görsel Sayısı (Bin)", fontsize=10, color=C_NAVY)
    ax1.set_ylim(0, 415)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Sağ panel: V5 kaynak dağılımı (toplam 345,222 + 2,563 Zero-Shot hakem)
    sources = [
        "COCO_Clean (Temiz)",
        "DEFACTO (Montaj/CM)",
        "Flickr30k (Temiz)",
        "CASIA v2 (Gerçek PS)",
        "CoMoFoD (CM)",
        "IMD2020 (Modern PS)",
        "Zero-Shot Hakemler*",
    ]
    counts = [163957, 124586, 31783, 12472, 10000, 2424, 2563]
    s_colors = [C_EMERALD, C_INDIGO, "#0ea5e9", C_AMBER, C_CYAN, C_ROSE, "#475569"]

    y_pos = np.arange(len(sources))[::-1]
    hbars = ax2.barh(y_pos, [c / 1000.0 for c in counts], color=s_colors, height=0.62, edgecolor="#0f172a", linewidth=0.5)
    for bar, c in zip(hbars, counts):
        ax2.text(
            bar.get_width() + 2.5,
            bar.get_y() + bar.get_height() / 2,
            f"{c:,}".replace(",", "."),
            va="center",
            ha="left",
            fontsize=8.5,
            fontweight="bold",
            color=C_NAVY,
        )

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(sources, fontsize=9, color=C_NAVY)
    ax2.set_xlabel("Görsel Sayısı (Bin)", fontsize=10, color=C_NAVY)
    ax2.set_xlim(0, 205)
    ax2.set_title("B) ForensiVision V5 Veri Kaynağı Dağılımı (Sıfır Sızıntı)", fontsize=11.5, fontweight="bold", color=C_NAVY, pad=12)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle(
        "ForensiVision — Veri Seti Ölçeklenmesi ve Kaynak Mimarisi (V1 → V5)",
        fontsize=13.5,
        fontweight="bold",
        color=C_NAVY,
        y=1.02,
    )
    fig.text(
        0.5,
        -0.03,
        "*Zero-Shot Hakemler (eğitime hiç girmedi): Columbia (363) + COVERAGE (200) + MICC-F2000 (2.000) = 2.563 görsel. Bölmeler arası sahne sızıntısı: 0.",
        ha="center",
        fontsize=8.3,
        color=C_SLATE,
        style="italic",
    )
    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig1_dataset_and_training_growth.png", bbox_inches="tight")
    plt.close(fig)


def fig2_real_world_phone_evolution() -> None:
    """Şekil 2: 270 gerçek telefon fotoğrafında V4 -> V5 ROC-AUC ve IoU gelişimini görselleştirir."""
    ablation = _load_json("data/output/real_world_pyramid_ablation_v4.json")
    v5_phone = _load_json("data/output/real_world_6pass_v5_report.json")

    v4_5pass_auc = (
        ablation.get("strategies", {})
        .get("1_Baseline_5Pass_Max", {})
        .get("at_92pct_clean_spec", {})
        .get("roc_auc", 0.9038)
    )
    v4_6pass_auc = (
        ablation.get("strategies", {})
        .get("2_6Pass_Center_Max", {})
        .get("at_92pct_clean_spec", {})
        .get("roc_auc", 0.9130)
    )
    v4_5_sp_iou = ablation.get("localization_comparison", {}).get("baseline_5pass_mask", {}).get("splicing", {}).get("iou", 0.6361)
    v4_6_sp_iou = ablation.get("localization_comparison", {}).get("pyramid_6pass_gauss_mask", {}).get("splicing", {}).get("iou", 0.6505)
    v4_6_cm_iou = ablation.get("localization_comparison", {}).get("pyramid_6pass_gauss_mask", {}).get("copy_move", {}).get("iou", 0.2259)

    v5_95 = v5_phone.get("at_95pct_clean_spec", {})
    v5_auc = v5_95.get("roc_auc", 0.9375)
    v5_loc = v5_phone.get("localization_6pass_hann", {})
    v5_sp_iou = v5_loc.get("splicing", {}).get("iou", 0.8824)
    v5_cm_iou = v5_loc.get("copy_move", {}).get("iou", 0.3163)

    v5_clean = v5_95.get("clean_specificity", 0.9481) * 100
    v5_splice = v5_95.get("splicing_recall", 0.9851) * 100
    v5_cm = v5_95.get("copy_move_recall", 0.7059) * 100
    v5_acc = v5_95.get("accuracy", 0.8963) * 100

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2))

    # Sol panel: ROC-AUC & Yerelleştirme IoU gelişimi
    labels = ["ROC-AUC", "Splicing IoU", "Copy-Move IoU"]
    x = np.arange(len(labels))
    w = 0.25

    v4_5_vals = [v4_5pass_auc, v4_5_sp_iou, 0.21]  # Baz 5-geçiş CM IoU yaklaşık 0.21 civarı
    if "baseline_5pass_mask" in ablation.get("localization_comparison", {}):
        v4_5_vals[2] = ablation["localization_comparison"]["baseline_5pass_mask"]["copy_move"]["iou"]
    v4_6_vals = [v4_6pass_auc, v4_6_sp_iou, v4_6_cm_iou]
    v5_6_vals = [v5_auc, v5_sp_iou, v5_cm_iou]

    b1 = ax1.bar(x - w, v4_5_vals, w, label="V4 — 5-Geçiş (Baz)", color="#94a3b8", edgecolor="#0f172a", linewidth=0.5)
    b2 = ax1.bar(x, v4_6_vals, w, label="V4 — 6-Geçiş + Hann", color=C_BLUE, edgecolor="#0f172a", linewidth=0.5)
    b3 = ax1.bar(x + w, v5_6_vals, w, label="V5 — 6-Geçiş + Hann", color=C_EMERALD, edgecolor="#0f172a", linewidth=0.5)

    for bars in (b1, b2, b3):
        for bar in bars:
            val = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                val + 0.015,
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.6,
                fontweight="bold",
                color=C_NAVY,
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=10, fontweight="bold", color=C_NAVY)
    ax1.set_ylim(0, 1.09)
    ax1.set_ylabel("Skor (0.0 – 1.0)", fontsize=10, color=C_NAVY)
    ax1.set_title("A) Gerçek Telefon Testinde V4 → V5 İlerlemesi", fontsize=11.5, fontweight="bold", color=C_NAVY, pad=12)
    ax1.legend(loc="upper right", fontsize=8.5, frameon=True, facecolor="white", edgecolor="#cbd5e1")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Sağ panel: V5 @95% Temiz Özgüllüğü (th=0.5299) detay kırılımı
    cats = ["Temiz\n(Özgüllük)", "Montaj\n(Splicing)", "Copy-Move\n(Klonlama)", "Genel\nDoğruluk"]
    vals = [v5_clean, v5_splice, v5_cm, v5_acc]
    c_cols = [C_EMERALD, C_INDIGO, C_AMBER, C_CYAN]

    bars_r = ax2.bar(cats, vals, color=c_cols, width=0.56, edgecolor="#0f172a", linewidth=0.6)
    ax2.axhline(90, color=C_SLATE, linestyle="--", linewidth=1.0, label="%90 Hedef Eşiği")
    for bar, v in zip(bars_r, vals):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            v + 1.5,
            f"%{v:.1f}",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
            color=C_NAVY,
        )

    ax2.set_ylim(0, 112)
    ax2.set_ylabel("Başarı Oranı (%)", fontsize=10, color=C_NAVY)
    ax2.set_title("B) V5 6-Geçişli Kategori Bazlı Performans (@%95 Temiz)", fontsize=11.5, fontweight="bold", color=C_NAVY, pad=12)
    ax2.legend(loc="lower right", fontsize=8.5, frameon=True, facecolor="white", edgecolor="#cbd5e1")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle(
        "270 Gerçek Akıllı Telefon Fotoğrafı (4080×3060px) Değerlendirme Sonuçları",
        fontsize=13.5,
        fontweight="bold",
        color=C_NAVY,
        y=1.02,
    )
    fig.text(
        0.5,
        -0.03,
        "135 Temiz + 68 Copy-Move + 67 Splicing. V5 ile Splicing yerelleştirme IoU skoru 0.651 → 0.882 (Dice: 0.923) seviyesine sıçradı.",
        ha="center",
        fontsize=8.3,
        color=C_SLATE,
        style="italic",
    )
    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig2_real_world_phone_evolution.png", bbox_inches="tight")
    plt.close(fig)


def fig3_zero_shot_and_unseen_leap() -> None:
    """Şekil 3: Görülmemiş test ve saf zero-shot veri setlerinde V4 -> V5 AUC sıçramasını gösterir."""
    datasets = [
        "Columbia\n(Saf Zero-Shot)",
        "IMD2020_TEST\n(Modern PS)",
        "MICC-F2000\n(Saf Zero-Shot CM)",
        "CASIA_v2_TEST\n(İnsan PS)",
        "CoMoFoD_TEST\n(Copy-Move)",
    ]
    v4_aucs = [0.8650, 0.6654, 0.6605, 0.9405, 0.9985]
    v5_aucs = [0.9490, 0.8607, 0.7087, 0.9557, 0.9998]

    x = np.arange(len(datasets))
    w = 0.34

    fig, ax = plt.subplots(figsize=(11.8, 5.2))
    b1 = ax.bar(x - w / 2, v4_aucs, w, label="ForensiVision V4", color="#94a3b8", edgecolor="#0f172a", linewidth=0.5)
    b2 = ax.bar(x + w / 2, v5_aucs, w, label="ForensiVision V5 (6-Geçişli)", color=C_INDIGO, edgecolor="#0f172a", linewidth=0.5)

    for bar in b1:
        v = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=8.3, color="#334155")
    for bar, v4, v5 in zip(b2, v4_aucs, v5_aucs):
        diff = v5 - v4
        tag = f"{v5:.3f}\n(+{diff:.3f})" if diff >= 0.01 else f"{v5:.3f}"
        ax.text(bar.get_x() + bar.get_width() / 2, v5 + 0.012, tag, ha="center", va="bottom", fontsize=8.1, fontweight="bold", color=C_NAVY)

    ax.axhline(0.90, color=C_EMERALD, linestyle="--", linewidth=1.1, label="0.90 AUC Eşiği")
    ax.set_xticks(x)
    ax.set_xticklabels(datasets, fontsize=9.5, fontweight="bold", color=C_NAVY)
    ax.set_ylim(0.5, 1.11)
    ax.set_ylabel("ROC-AUC Skoru", fontsize=10.5, color=C_NAVY)
    ax.set_title(
        "Görülmemiş Test ve Saf Zero-Shot Veri Setlerinde V4 → V5 Sıçraması",
        fontsize=13,
        fontweight="bold",
        color=C_NAVY,
        pad=14,
    )
    ax.legend(loc="lower right", fontsize=9, frameon=True, facecolor="white", edgecolor="#cbd5e1")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.text(
        0.5,
        -0.02,
        "Kaynak: Kaggle Zero-Leakage Mega Benchmarklar (V4: 204.046 görsel | V5 6-Geçişli Bölüm A: 25.447 görsel, sahne sızıntısı: 0).",
        ha="center",
        fontsize=8.3,
        color=C_SLATE,
        style="italic",
    )
    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig3_zero_shot_and_unseen_leap.png", bbox_inches="tight")
    plt.close(fig)


def fig4_channel_robustness_v5() -> None:
    """Şekil 4: V5 modelinin 6 farklı sıkıştırma ve sosyal medya kanalındaki dayanıklılığını çizer."""
    channels = [
        "Kayıpsız PNG",
        "JPEG Q90",
        "Instagram / WebP Q80",
        "JPEG Q75",
        "Masum Düzenleme\n(+%10 Kırpma/Parlaklık)",
        "WhatsApp\n(0.8× + Q75)",
    ]
    aucs = [0.9531, 0.9441, 0.9373, 0.9299, 0.9292, 0.9102]
    colors = [C_EMERALD, "#10b981", C_CYAN, C_BLUE, C_INDIGO, C_AMBER]

    y = np.arange(len(channels))[::-1]
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    bars = ax.barh(y, aucs, color=colors, height=0.58, edgecolor="#0f172a", linewidth=0.6)
    ax.axvline(0.90, color=C_ROSE, linestyle="--", linewidth=1.2, label="0.90 AUC Dayanıklılık Çizgisi")
    ax.axvline(0.9335, color=C_NAVY, linestyle=":", linewidth=1.2, label="6-Kanal Ortalama (0.9335)")

    for bar, v in zip(bars, aucs):
        ax.text(
            v + 0.004,
            bar.get_y() + bar.get_height() / 2,
            f"{v:.4f}",
            va="center",
            ha="left",
            fontsize=9.2,
            fontweight="bold",
            color=C_NAVY,
        )

    ax.set_yticks(y)
    ax.set_yticklabels(channels, fontsize=9.5, fontweight="bold", color=C_NAVY)
    ax.set_xlim(0.82, 0.99)
    ax.set_xlabel("ROC-AUC Skoru", fontsize=10, color=C_NAVY)
    ax.set_title(
        "ForensiVision V5 — 6 Gerçek Dünya Kanal Dayanıklılık Testi (24.000 Değerlendirme)",
        fontsize=12.8,
        fontweight="bold",
        color=C_NAVY,
        pad=14,
    )
    ax.legend(loc="lower right", fontsize=8.8, frameon=True, facecolor="white", edgecolor="#cbd5e1")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.text(
        0.5,
        -0.02,
        "4.000 dengeli görsel × 6 sıkıştırma/sosyal medya kanalı = 24.000 değerlendirme. En sert WhatsApp kanalında bile 0.9102 AUC.",
        ha="center",
        fontsize=8.3,
        color=C_SLATE,
        style="italic",
    )
    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig4_channel_robustness_v5.png", bbox_inches="tight")
    plt.close(fig)


def fig5_ablation_and_3tier_calibration() -> None:
    """Şekil 5: Çok-ölçekli tarama ablasyon sonuçlarını ve 3 çözünürlük kademeli eşik kalibrasyonunu gösterir."""
    ablation = _load_json("data/output/real_world_pyramid_ablation_v4.json")
    s_map = ablation.get("strategies", {})

    s5 = s_map.get("1_Baseline_5Pass_Max", {}).get("at_92pct_clean_spec", {}).get("roc_auc", 0.9038)
    s6 = s_map.get("2_6Pass_Center_Max", {}).get("at_92pct_clean_spec", {}).get("roc_auc", 0.9130)
    s7 = s_map.get("4_7Pass_Pyramid_Max", {}).get("at_92pct_clean_spec", {}).get("roc_auc", 0.8942)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.1))

    # Panel A: Çok-ölçekli tarama ablasyonu
    strat_names = ["5-Geçişli Baz\n(Global + 2×2)", "6-Geçişli Merkez\n(+1 Merkez + Hann)", "7-Geçişli Piramit\n(+1:1 Native ROI)"]
    strat_vals = [s5, s6, s7]
    st_cols = ["#94a3b8", C_EMERALD, C_ROSE]
    bars1 = ax1.bar(strat_names, strat_vals, color=st_cols, width=0.52, edgecolor="#0f172a", linewidth=0.6)
    for bar, v in zip(bars1, strat_vals):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            v + 0.0025,
            f"{v:.4f}",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
            color=C_NAVY,
        )
    ax1.set_ylim(0.87, 0.93)
    ax1.set_ylabel("ROC-AUC (270 Telefon Fotoğrafı)", fontsize=10, color=C_NAVY)
    ax1.set_title("A) Çok-Ölçekli Tarama Ablasyon Testi", fontsize=11.5, fontweight="bold", color=C_NAVY, pad=12)
    ax1.text(1, s6 - 0.007, "KAZANAN", ha="center", va="center", fontsize=8.5, fontweight="bold", color="white")
    ax1.text(2, s7 - 0.007, "ELENDİ", ha="center", va="center", fontsize=8.5, fontweight="bold", color="white")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel B: 3 Çözünürlük Kademesi Kalibre Edilmiş Eşikler
    tiers = ["Kademe 1\n(≤512px, Tek+TTA)\nAUC: 0.9581", "Kademe 2\n(513–1280px, 6-Geçiş)\nAUC: 0.9555", "Kademe 3\n(>1280px, 6-Geçiş)\nTelefon AUC: 0.9375"]
    th_bal = [0.2796, 0.3035, 0.4600]
    th_str = [0.3329, 0.3510, 0.5150]
    x = np.arange(len(tiers))
    w = 0.33

    bb = ax2.bar(x - w / 2, th_bal, w, label="Dengeli (@%92 Temiz)", color=C_CYAN, edgecolor="#0f172a", linewidth=0.5)
    bs = ax2.bar(x + w / 2, th_str, w, label="Sıkı (@%95 Temiz)", color=C_INDIGO, edgecolor="#0f172a", linewidth=0.5)

    for bars in (bb, bs):
        for bar in bars:
            v = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                v + 0.012,
                f"{v:.3f}",
                ha="center",
                va="bottom",
                fontsize=8.6,
                fontweight="bold",
                color=C_NAVY,
            )

    ax2.set_xticks(x)
    ax2.set_xticklabels(tiers, fontsize=8.8, fontweight="bold", color=C_NAVY)
    ax2.set_ylim(0, 0.63)
    ax2.set_ylabel("Karar Eşiği (Threshold)", fontsize=10, color=C_NAVY)
    ax2.set_title("B) 3 Çözünürlük Kademeli Kesin Eşik Kalibrasyonu", fontsize=11.5, fontweight="bold", color=C_NAVY, pad=12)
    ax2.legend(loc="upper left", fontsize=8.5, frameon=True, facecolor="white", edgecolor="#cbd5e1")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle(
        "Veriye Dayalı Mühendislik Kararları: Tarama Stratejisi ve Eşik Kalibrasyonu",
        fontsize=13.5,
        fontweight="bold",
        color=C_NAVY,
        y=1.02,
    )
    fig.text(
        0.5,
        -0.03,
        "9.610 Kaggle karma-kanal görseli + 270 telefon fotoğrafı üzerinde çapraz doğrulanmış üretim eşikleri (src/forensivision/fusion/v5_engine.py).",
        ha="center",
        fontsize=8.3,
        color=C_SLATE,
        style="italic",
    )
    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig5_ablation_and_3tier_calibration.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    """V1 -> V5 gelişim raporunun tüm 5 yüksek çözünürlüklü PNG grafiğini üretir."""
    fig1_dataset_and_training_growth()
    fig2_real_world_phone_evolution()
    fig3_zero_shot_and_unseen_leap()
    fig4_channel_robustness_v5()
    fig5_ablation_and_3tier_calibration()
    generated = sorted(OUT_DIR.glob("*.png"))
    print(f"✅ {len(generated)} adet 300 DPI grafik üretildi:")
    for p in generated:
        print(f"   - {p.relative_to(ROOT)} ({p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
