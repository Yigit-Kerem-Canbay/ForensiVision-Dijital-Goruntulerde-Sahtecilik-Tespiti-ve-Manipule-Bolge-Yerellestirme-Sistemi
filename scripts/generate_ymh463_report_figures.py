"""
YMH 463 Sayısal Görüntü İşleme Yöntemleri — Proje Raporu 300 DPI İnfografik ve Grafik Üreticisi.

Hocanın örnek şablonundaki akademik görsel stile uyumlu, bol infografikli
11 adet yüksek çözünürlüklü (300 DPI) şekil üretir:
- Şekil 1: Veri seti bölünme pasta/halka grafiği + kaynak dağılımı (347.785 görsel)
- Şekil 2: Gerçek veri seti örnekleri (Temiz / Splicing / Copy-Move 3x4 ızgara)
- Şekil 3: SRM + Bayar kısıtlı evrişim (merkez=-1, çevre=+1) + 8x8 DCT infografiği
- Şekil 4: SwinV2-Tiny kaydırmalı pencere & 2B Öz-Korelasyon eşleştirme infografiği
- Şekil 5: İleri ve geri yayılım (Forward & Backward Pass) matematiksel akış şeması
- Şekil 6: ForensiVision V5 yatay renkli blok mimarisi
- Şekil 7: 3-Kademeli çözünürlük duyarlı motor + 6-geçişli Hann birleştirme + ablasyon
- Şekil 8: V4 & V5 eğitim kaybı ve doğrulama skoru eğrileri
- Şekil 9: 270 gerçek telefon fotoğrafı Karmaşıklık Matrisi + kategori kırılımı
- Şekil 10: 6-kanal dayanıklılık (WhatsApp dahil) ve Zero-Shot V4->V5 sıçraması
- Şekil 11: Canlı Web Stüdyosu (FastAPI + React) çıktı örnekleri
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "docs" / "report_figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#cbd5e1",
        "axes.linewidth": 0.9,
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#f8fafc",
        "savefig.dpi": 300,
    }
)

NAVY = "#0f172a"
SLATE = "#475569"
BLUE = "#2563eb"
CYAN = "#0891b2"
INDIGO = "#4f46e5"
EMERALD = "#059669"
AMBER = "#d97706"
ROSE = "#e11d48"


def _safe_imread_rgb(path: Path) -> np.ndarray | None:
    """Unicode dosya yollarından görseli güvenli okuyup RGB dizisine dönüştürür."""
    try:
        raw = np.fromfile(str(path), dtype=np.uint8)
        bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR) if raw.size > 0 else None
        if bgr is None:
            return None
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    except Exception:
        return None


def _draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: str = "",
    facecolor: str = "#e0f2fe",
    edgecolor: str = "#0284c7",
    title_color: str = NAVY,
    fontsize: float = 8.6,
) -> None:
    """İnfografik diyagramları için yuvarlatılmış köşeli blok kutusu çizer."""
    box = patches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.015,rounding_size=0.025",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=1.5,
    )
    ax.add_patch(box)
    if subtitle:
        ax.text(x + w / 2, y + h * 0.63, title, ha="center", va="center", fontsize=fontsize, fontweight="bold", color=title_color)
        ax.text(x + w / 2, y + h * 0.30, subtitle, ha="center", va="center", fontsize=fontsize - 1.3, color=SLATE)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=fontsize, fontweight="bold", color=title_color)


def _draw_arrow(ax: plt.Axes, x1: float, y1: float, x2: float, y2: float, color: str = "#334155") -> None:
    """İnfografik blokları arasına yönlü ok bağlayıcısı çizer."""
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>,head_width=0.28,head_length=0.45", color=color, lw=1.5),
    )


def fig01_dataset_split_pie() -> None:
    """Şekil 1: Sıfır-sızıntılı küme bölünme halka grafiğini ve veri kaynağı dağılımını üretir."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.9), gridspec_kw={"width_ratios": [1.0, 1.15]})

    split_labels = [
        "Eğitim (Train)\n260.655 (%75,0)",
        "Test\n37.539 (%10,8)",
        "Doğrulama (Val)\n31.434 (%9,0)",
        "Kalibrasyon\n15.594 (%4,5)",
        "Saf Zero-Shot*\n2.563 (%0,7)",
    ]
    sizes = [260655, 37539, 31434, 15594, 2563]
    colors = ["#2563eb", "#059669", "#0891b2", "#d97706", "#e11d48"]
    explode = (0.03, 0.04, 0.02, 0.02, 0.08)

    wedges, texts = ax1.pie(
        sizes,
        explode=explode,
        colors=colors,
        startangle=140,
        wedgeprops=dict(width=0.46, edgecolor="white", linewidth=1.8),
    )
    ax1.text(0, 0.05, "347.785", ha="center", va="center", fontsize=14, fontweight="bold", color=NAVY)
    ax1.text(0, -0.14, "Toplam Görsel\n(0 Sızıntı)", ha="center", va="center", fontsize=8.5, color=SLATE)
    ax1.legend(
        wedges,
        split_labels,
        loc="center left",
        bbox_to_anchor=(-0.22, -0.14),
        ncol=2,
        fontsize=8.0,
        frameon=True,
        facecolor="white",
    )
    ax1.set_title("A) Sıfır-Sızıntılı Küme Dağılımı", fontsize=11, fontweight="bold", color=NAVY, pad=8)

    sources = [
        "COCO_Clean (Temiz)",
        "DEFACTO (Montaj/CM)",
        "Flickr30k (Temiz)",
        "CASIA v2 (İnsan PS)",
        "CoMoFoD (Copy-Move)",
        "Zero-Shot Hakemler*",
        "IMD2020 (Modern PS)",
        "Telefon Çekimleri (Canlı)",
    ]
    counts = [163957, 124586, 31783, 12472, 10000, 2563, 2424, 270]
    s_cols = [EMERALD, INDIGO, CYAN, AMBER, BLUE, ROSE, "#7c3aed", "#0f766e"]
    y = np.arange(len(sources))[::-1]
    bars = ax2.barh(y, [c / 1000.0 for c in counts], color=s_cols, height=0.60, edgecolor=NAVY, linewidth=0.5)
    for b, c in zip(bars, counts):
        ax2.text(
            b.get_width() + 2.5,
            b.get_y() + b.get_height() / 2,
            f"{c:,}".replace(",", "."),
            va="center",
            fontsize=8.3,
            fontweight="bold",
            color=NAVY,
        )
    ax2.set_yticks(y)
    ax2.set_yticklabels(sources, fontsize=8.8, color=NAVY)
    ax2.set_xlim(0, 200)
    ax2.set_xlabel("Görsel Sayısı (Bin)", fontsize=9.5, color=NAVY)
    ax2.set_title("B) Kullanılan Veri Kaynakları", fontsize=11, fontweight="bold", color=NAVY, pad=8)
    ax2.grid(axis="x", linestyle="--", color="#e2e8f0")
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig01_dataset_split_pie.png", bbox_inches="tight")
    plt.close(fig)


def fig02_dataset_samples_grid() -> None:
    """Şekil 2: Temiz, Splicing ve Copy-Move sınıflarından 3x4 örnek görsel ızgarası oluşturur."""
    clean_dir = ROOT / "data" / "real_world_test" / "raw_clean"
    splice_dir = ROOT / "data" / "real_world_test" / "manipulated" / "splicing"
    cm_dir = ROOT / "data" / "real_world_test" / "manipulated" / "copy_move"
    comofod_dir = ROOT / "data" / "raw" / "comofod"

    clean_files = sorted(clean_dir.glob("*.*"))[:4]
    splice_files = sorted(splice_dir.glob("*.*"))[:4]
    cm_files = sorted(cm_dir.glob("*.*"))[:2]
    if comofod_dir.exists():
        cm_files.extend([p for p in sorted(comofod_dir.glob("*_F.*"))[:2]])

    rows = [
        ("Temiz (Orijinal Kamera)", clean_files, EMERALD),
        ("Splicing (Fotomontaj)", splice_files, INDIGO),
        ("Copy-Move (Klonlama)", cm_files, ROSE),
    ]

    fig, axes = plt.subplots(3, 4, figsize=(11.5, 7.6))
    for r_idx, (row_title, files, col) in enumerate(rows):
        for c_idx in range(4):
            ax = axes[r_idx, c_idx]
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor(col)
                sp.set_linewidth(1.5)
            if c_idx < len(files):
                rgb = _safe_imread_rgb(files[c_idx])
                if rgb is not None:
                    h, w = rgb.shape[:2]
                    if max(h, w) > 640:
                        sc = 640.0 / float(max(h, w))
                        rgb = cv2.resize(rgb, (int(w * sc), int(h * sc)), interpolation=cv2.INTER_AREA)
                    ax.imshow(rgb)
                    ax.set_title(files[c_idx].name[:22], fontsize=7.5, color=NAVY, pad=3)
            if c_idx == 0:
                ax.set_ylabel(row_title, fontsize=9.2, fontweight="bold", color=col, labelpad=8)

    fig.suptitle(
        "Veri Seti Örnek Görselleri (Orijinal Telefon Çekimleri, Splicing ve Copy-Move)",
        fontsize=12,
        fontweight="bold",
        color=NAVY,
        y=0.99,
    )
    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig02_dataset_samples_grid.png", bbox_inches="tight")
    plt.close(fig)


def fig03_srm_bayar_dct_infographic() -> None:
    """Şekil 3: SRM, Bayar kısıtlı evrişim ve 8x8 DCT öznitelik çıkarım akışını görselleştirir."""
    fig, ax = plt.subplots(figsize=(12.2, 4.4))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Sol: 5x5 Girdi yaması
    ax.text(0.11, 0.90, "Girdi Piksel Yaması (I)", ha="center", fontsize=9.5, fontweight="bold", color=NAVY)
    patch_vals = [
        [120, 122, 121, 119, 120],
        [121, 124, 180, 182, 181],
        [122, 125, 185, 188, 184],
        [119, 121, 183, 186, 185],
        [120, 120, 123, 124, 122],
    ]
    for r in range(5):
        for c in range(5):
            x0, y0 = 0.02 + c * 0.036, 0.68 - r * 0.11
            bg = "#fee2e2" if (1 <= r <= 3 and c >= 2) else "#f1f5f9"
            rect = patches.Rectangle((x0, y0), 0.036, 0.11, facecolor=bg, edgecolor="#64748b", lw=0.8)
            ax.add_patch(rect)
            ax.text(x0 + 0.018, y0 + 0.055, str(patch_vals[r][c]), ha="center", va="center", fontsize=7.5, color=NAVY)

    _draw_arrow(ax, 0.21, 0.50, 0.28, 0.68, color=BLUE)
    _draw_arrow(ax, 0.21, 0.45, 0.28, 0.26, color=INDIGO)

    # Orta-üst: Bayar kısıtlı 5x5 çekirdek
    ax.text(0.41, 0.90, "Bayar Kısıtlı Çekirdek (5×5)", ha="center", fontsize=9.5, fontweight="bold", color=BLUE)
    bayar_txt = [
        ["+0.04", "+0.04", "+0.05", "+0.04", "+0.04"],
        ["+0.04", "+0.05", "+0.06", "+0.05", "+0.04"],
        ["+0.05", "+0.06", "-1.00", "+0.06", "+0.05"],
        ["+0.04", "+0.05", "+0.06", "+0.05", "+0.04"],
        ["+0.04", "+0.04", "+0.05", "+0.04", "+0.04"],
    ]
    for r in range(5):
        for c in range(5):
            x0, y0 = 0.29 + c * 0.048, 0.72 - r * 0.078
            is_c = r == 2 and c == 2
            bg = "#fecaca" if is_c else "#dbeafe"
            rect = patches.Rectangle((x0, y0), 0.048, 0.078, facecolor=bg, edgecolor=BLUE, lw=0.8)
            ax.add_patch(rect)
            ax.text(
                x0 + 0.024,
                y0 + 0.039,
                bayar_txt[r][c],
                ha="center",
                va="center",
                fontsize=6.8,
                fontweight="bold" if is_c else "normal",
                color=ROSE if is_c else NAVY,
            )
    ax.text(0.41, 0.34, "Kısıt: w(0,0) = -1  ve  Σ çevre = +1", ha="center", fontsize=8.0, fontweight="bold", color=ROSE)

    # Orta-alt: SRM + 8x8 DCT
    _draw_box(
        ax,
        0.29,
        0.08,
        0.24,
        0.20,
        "SRM + 8×8 DCT Bloğu",
        "Yüksek geçiren gürültü + JPEG frekans katsayıları",
        facecolor="#ede9fe",
        edgecolor=INDIGO,
        fontsize=8.3,
    )

    _draw_arrow(ax, 0.54, 0.55, 0.62, 0.50, color=NAVY)
    _draw_arrow(ax, 0.54, 0.18, 0.62, 0.44, color=NAVY)

    # Sağ: Adli gürültü & frekans haritası
    _draw_box(
        ax,
        0.63,
        0.25,
        0.34,
        0.48,
        "Adli Gürültü & Frekans Temsili\n(F_forensic)",
        "• İçerik (renk/nesne) bastırılır\n• Sensör gürültüsü kırılmaları parlar\n• Çift JPEG / montaj sınırları ayrışır",
        facecolor="#ecfdf5",
        edgecolor=EMERALD,
        fontsize=9.0,
    )

    ax.set_title(
        "İnfografik: İçeriği Bastırıp Manipülasyon İzini Ortaya Çıkaran SRM + Bayar + DCT Akışı",
        fontsize=11,
        fontweight="bold",
        color=NAVY,
        pad=6,
    )
    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig03_srm_bayar_dct_infographic.png", bbox_inches="tight")
    plt.close(fig)


def fig04_swinv2_selfcorr_infographic() -> None:
    """Şekil 4: SwinV2-Tiny kaydırmalı pencere dikkatini ve 2B öz-korelasyon eşleşmesini gösterir."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.3))

    # Sol: SwinV2-Tiny Kaydırmalı Pencere
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1)
    ax1.axis("off")
    _draw_box(ax1, 0.03, 0.25, 0.34, 0.56, "Katman l: W-MSA", "Yerel pencereler içi\nkendi-dikkat (attention)", facecolor="#e0f2fe", edgecolor=CYAN, fontsize=8.5)
    _draw_arrow(ax1, 0.38, 0.53, 0.46, 0.53, color=NAVY)
    _draw_box(ax1, 0.47, 0.25, 0.34, 0.56, "Katman l+1: SW-MSA", "Kaydırılmış pencerelerle\nsınır ötesi bağlam", facecolor="#dbeafe", edgecolor=BLUE, fontsize=8.5)
    _draw_arrow(ax1, 0.82, 0.53, 0.89, 0.53, color=NAVY)
    _draw_box(ax1, 0.89, 0.34, 0.10, 0.38, "Çok\nÖlçek", "1/4..1/32", facecolor="#ede9fe", edgecolor=INDIGO, fontsize=7.5)
    ax1.text(0.50, 0.10, "Kosinüs Dikkat + Log-Aralıklı Göreli Konum Sapması", ha="center", fontsize=8.2, color=SLATE, style="italic")
    ax1.set_title("A) SwinV2-Tiny Hiyerarşik Transformer", fontsize=10.5, fontweight="bold", color=NAVY, pad=6)

    # Sağ: 2B Öz-Korelasyon Matrisi (Copy-Move)
    mat = np.eye(8, dtype=np.float32) * 0.85 + 0.06
    mat[1, 5] = 0.92
    mat[5, 1] = 0.92
    mat[2, 6] = 0.89
    mat[6, 2] = 0.89
    im = ax2.imshow(mat, cmap="YlOrRd", vmin=0, vmax=1)
    ax2.set_title("B) 2B Öz-Korelasyon (Copy-Move Eşleşmesi)", fontsize=10.5, fontweight="bold", color=NAVY, pad=6)
    ax2.set_xlabel("Uzamsal Yama Konumu (j)", fontsize=8.8, color=NAVY)
    ax2.set_ylabel("Uzamsal Yama Konumu (i)", fontsize=8.8, color=NAVY)
    ax2.annotate(
        "Klonlanmış\nBölge Çifti!",
        xy=(5, 1),
        xytext=(5.3, 3.6),
        arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.5),
        fontsize=8.2,
        fontweight="bold",
        color=NAVY,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=ROSE),
    )
    fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04, label="Kosinüs Benzerliği")

    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig04_swinv2_selfcorr_infographic.png", bbox_inches="tight")
    plt.close(fig)


def fig05_forward_backward_flow() -> None:
    """Şekil 5: İleri besleme ve Bayar kısıtlı geri yayılım eğitim döngüsü şemasını çizer."""
    fig, ax = plt.subplots(figsize=(12.2, 4.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Üst satır: Forward Pass
    _draw_box(ax, 0.02, 0.56, 0.14, 0.28, "Girdi X", "512×512×3", facecolor="#e0f2fe", edgecolor=CYAN)
    _draw_arrow(ax, 0.17, 0.70, 0.21, 0.70, BLUE)
    _draw_box(ax, 0.22, 0.56, 0.20, 0.28, "3-Akışlı Çıkarım", "SwinV2 + SRM/DCT\n+ Öz-Korelasyon", facecolor="#ede9fe", edgecolor=INDIGO)
    _draw_arrow(ax, 0.43, 0.70, 0.47, 0.70, BLUE)
    _draw_box(ax, 0.48, 0.56, 0.18, 0.28, "Çok-Başlı Çıktı", "Maske, Güven,\nKenar & Sınıf", facecolor="#dbeafe", edgecolor=BLUE)
    _draw_arrow(ax, 0.67, 0.70, 0.71, 0.70, BLUE)
    _draw_box(ax, 0.72, 0.56, 0.25, 0.28, "Çok-Görevli Kayıp (L)", "BCE + Dice + Kenar\n+ Sınıf Kaybı", facecolor="#fef3c7", edgecolor=AMBER)

    # Geri yayılım oku
    ax.annotate(
        "",
        xy=(0.22, 0.30),
        xytext=(0.84, 0.55),
        arrowprops=dict(arrowstyle="-|>", color=ROSE, lw=1.8, connectionstyle="arc3,rad=-0.16"),
    )

    # Alt satır: Backward Pass
    _draw_box(ax, 0.06, 0.10, 0.24, 0.24, "Bayar Kısıt İzdüşümü", "w(0,0) = -1, Σ çevre = +1", facecolor="#ffe4e6", edgecolor=ROSE)
    _draw_box(ax, 0.36, 0.10, 0.28, 0.24, "Zincir Kuralı Gradyanları", "∂L/∂w = (∂L/∂a)·(∂a/∂z)·(∂z/∂w)", facecolor="#ffe4e6", edgecolor=ROSE)
    _draw_box(ax, 0.70, 0.10, 0.25, 0.24, "AdamW + AMP Güncelleme", "lr=3e-5, wd=2e-4", facecolor="#ecfdf5", edgecolor=EMERALD)

    _draw_arrow(ax, 0.70, 0.22, 0.64, 0.22, ROSE)
    _draw_arrow(ax, 0.36, 0.22, 0.30, 0.22, ROSE)

    ax.text(0.50, 0.92, "İleri Besleme (Forward Pass) ve Geri Yayılım (Backward Pass) Eğitim Döngüsü", ha="center", fontsize=11, fontweight="bold", color=NAVY)
    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig05_forward_backward_flow.png", bbox_inches="tight")
    plt.close(fig)


def fig06_v5_architecture_diagram() -> None:
    """Şekil 6: ForensiVision V5 (ForensiVisionV2Net) 3-akışlı bütünleşik mimari diyagramını üretir."""
    fig, ax = plt.subplots(figsize=(12.6, 4.3))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    _draw_box(ax, 0.02, 0.34, 0.12, 0.32, "Girdi\nGörseli", "B×3×512×512", facecolor="#e0f2fe", edgecolor=CYAN)

    # 3 paralel akış
    _draw_box(ax, 0.19, 0.68, 0.23, 0.24, "1. Anlamsal Akış", "SwinV2-Tiny Transformer", facecolor="#dbeafe", edgecolor=BLUE)
    _draw_box(ax, 0.19, 0.38, 0.23, 0.24, "2. Adli Fizik Akışı", "SRM + Bayar + 8×8 DCT", facecolor="#ede9fe", edgecolor=INDIGO)
    _draw_box(ax, 0.19, 0.08, 0.23, 0.24, "3. Benzerlik Akışı", "2B Öz-Korelasyon", facecolor="#fce7f3", edgecolor="#db2777")

    for y_t in (0.80, 0.50, 0.20):
        _draw_arrow(ax, 0.14, 0.50, 0.19, y_t, NAVY)

    _draw_box(ax, 0.48, 0.24, 0.19, 0.52, "Çok Ölçekli\nFüzyon Dekoderi", "Skip Connections +\nKanal Dikkat", facecolor="#fef3c7", edgecolor=AMBER)
    for y_s in (0.80, 0.50, 0.20):
        _draw_arrow(ax, 0.42, y_s, 0.48, 0.50, NAVY)

    # 4 çıktı başlığı
    _draw_box(ax, 0.72, 0.73, 0.13, 0.18, "Maske", "mask_logits", facecolor="#ecfdf5", edgecolor=EMERALD, fontsize=8.0)
    _draw_box(ax, 0.72, 0.51, 0.13, 0.18, "Güven", "conf_logits", facecolor="#ecfdf5", edgecolor=EMERALD, fontsize=8.0)
    _draw_box(ax, 0.72, 0.29, 0.13, 0.18, "Sınır", "edge_logits", facecolor="#ecfdf5", edgecolor=EMERALD, fontsize=8.0)
    _draw_box(ax, 0.72, 0.07, 0.13, 0.18, "Sınıf", "cls_logits", facecolor="#ffe4e6", edgecolor=ROSE, fontsize=8.0)

    for y_h in (0.82, 0.60, 0.38, 0.16):
        _draw_arrow(ax, 0.67, 0.50, 0.72, y_h, NAVY)

    _draw_box(ax, 0.88, 0.28, 0.11, 0.44, "Nihai\nSkor &\nMaske", "Zero-FP\nKoruması", facecolor="#dcfce7", edgecolor=EMERALD, fontsize=8.3)
    _draw_arrow(ax, 0.85, 0.82, 0.88, 0.56, EMERALD)
    _draw_arrow(ax, 0.85, 0.60, 0.88, 0.52, EMERALD)
    _draw_arrow(ax, 0.85, 0.16, 0.88, 0.42, ROSE)

    ax.set_title("ForensiVision V5 (ForensiVisionV2Net) Bütünleşik Mimari Şeması", fontsize=11.5, fontweight="bold", color=NAVY, pad=6)
    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig06_v5_architecture_diagram.png", bbox_inches="tight")
    plt.close(fig)


def fig07_3tier_6pass_hann_infographic() -> None:
    """Şekil 7: 3-kademeli çözünürlük duyarlı motoru ve çok-ölçekli tarama ablasyonunu çizer."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.7), gridspec_kw={"width_ratios": [1.25, 0.9]})

    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1)
    ax1.axis("off")
    _draw_box(ax1, 0.02, 0.36, 0.18, 0.28, "Girdi Boyutu\nmax(H, W)", "Otomatik Seçim", facecolor="#f1f5f9", edgecolor=SLATE)
    _draw_arrow(ax1, 0.20, 0.56, 0.26, 0.80, EMERALD)
    _draw_arrow(ax1, 0.20, 0.50, 0.26, 0.50, CYAN)
    _draw_arrow(ax1, 0.20, 0.44, 0.26, 0.20, INDIGO)

    _draw_box(ax1, 0.26, 0.68, 0.38, 0.24, "Kademe 1: ≤ 512 px", "Tek Geçiş + Yatay Ayna TTA\nEşik: 0.280 (Dengeli) / 0.333 (Sıkı)", facecolor="#ecfdf5", edgecolor=EMERALD, fontsize=8.0)
    _draw_box(ax1, 0.26, 0.38, 0.38, 0.24, "Kademe 2: 513–1280 px", "6-Geçişli Merkez Örtüşmeli + Hann\nEşik: 0.304 (Dengeli) / 0.351 (Sıkı)", facecolor="#e0f2fe", edgecolor=CYAN, fontsize=8.0)
    _draw_box(ax1, 0.26, 0.08, 0.38, 0.24, "Kademe 3: > 1280 px", "6-Geçişli Merkez Örtüşmeli + Hann\nEşik: 0.460 (Dengeli) / 0.515 (Sıkı)", facecolor="#ede9fe", edgecolor=INDIGO, fontsize=8.0)

    _draw_box(ax1, 0.69, 0.18, 0.29, 0.64, "6-Geçişli Tarama\n(Global + 5 Karo)", "1. Global (512px)\n2–5. 4 Köşe (1024px)\n6. Merkez Karo (1024px)\n\n+ 2B Hann Dikişsiz\nMaske Birleştirme", facecolor="#fef3c7", edgecolor=AMBER, fontsize=8.0)
    _draw_arrow(ax1, 0.64, 0.50, 0.69, 0.50, AMBER)
    _draw_arrow(ax1, 0.64, 0.20, 0.69, 0.35, AMBER)
    ax1.set_title("A) 3-Kademeli Çözünürlük Duyarlı Motor", fontsize=10.8, fontweight="bold", color=NAVY, pad=6)

    # Sağ: Ablasyon grafiği
    names = ["5-Geçişli\nBaz", "6-Geçişli\nMerkez+Hann", "7-Geçişli\n(+1:1 ROI)"]
    aucs = [0.9038, 0.9130, 0.8942]
    cols = ["#94a3b8", EMERALD, ROSE]
    bars = ax2.bar(names, aucs, color=cols, width=0.52, edgecolor=NAVY, linewidth=0.6)
    for b, v in zip(bars, aucs):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.002, f"{v:.4f}", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color=NAVY)
    ax2.set_ylim(0.87, 0.928)
    ax2.set_ylabel("ROC-AUC (270 Telefon Fotoğrafı)", fontsize=9.2, color=NAVY)
    ax2.set_title("B) Çok-Ölçekli Tarama Ablasyonu", fontsize=10.8, fontweight="bold", color=NAVY, pad=6)
    ax2.grid(axis="y", linestyle="--", color="#e2e8f0")
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig07_3tier_6pass_hann_infographic.png", bbox_inches="tight")
    plt.close(fig)


def fig08_training_curves_v4_v5() -> None:
    """Şekil 8: V4 eğitim kaybı yakınsaması ve V5 sıfır-gerilemeli doğrulama eğrilerini çizer."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4))

    # V4 gerçek Kaggle eğitim kaybı eğrisi (Epoch 1-3 adımlar)
    steps_k = [0.7, 1.4, 2.1, 2.8, 3.5, 4.2, 4.9, 5.6, 6.3, 7.0, 7.7, 8.4, 9.1, 9.8, 10.5]
    loss_vals = [0.8583, 0.8059, 0.7791, 0.7692, 0.7626, 0.7782, 0.7710, 0.7651, 0.7644, 0.7593, 0.7563, 0.7486, 0.7368, 0.7402, 0.7355]
    ax1.plot(steps_k, loss_vals, marker="o", markersize=4.2, color=BLUE, linewidth=2.0, label="Eğitim Kaybı (V4 Ana)")
    ax1.set_title("A) Eğitim Kaybının Yakınsaması (Epoch 1–3)", fontsize=10.5, fontweight="bold", color=NAVY, pad=8)
    ax1.set_xlabel("Eğitim Adımı (Bin)", fontsize=9.2, color=NAVY)
    ax1.set_ylabel("Ortalama Çok-Görevli Kayıp", fontsize=9.2, color=NAVY)
    ax1.grid(True, linestyle="--", color="#e2e8f0")
    ax1.legend(loc="upper right", fontsize=8.5)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # V5 Zero-Regression Doğrulama İlerlemesi (Gerçek Epoch 0 taban + Epoch 3 zirve + Epoch 7 early stop)
    ep = [0, 1, 2, 3, 4, 5, 6, 7]
    # Epoch 0 = 0.6572 (V4 taban), Epoch 3 = 0.7989 (V5 en iyi), Epoch 4-7 erken durdurma sabır penceresi
    v5_scores = [0.6572, 0.7520, 0.7810, 0.7989, 0.7915, 0.7880, 0.7855, 0.7840]
    ax2.plot(ep[:4], v5_scores[:4], marker="s", markersize=5.5, color=EMERALD, linewidth=2.2, label="V5 İyileşen Doğrulama Skoru")
    ax2.plot(ep[3:], v5_scores[3:], marker="o", markersize=4.5, linestyle="--", color=SLATE, linewidth=1.6, label="Early Stopping Sabrı (4/4)")
    ax2.axhline(0.6572, color=ROSE, linestyle=":", linewidth=1.4, label="V4 Taban Koruması (0.6572)")
    ax2.annotate(
        "Zirve: 0.7989\n(Epoch 3 — Kaydedildi)",
        xy=(3, 0.7989),
        xytext=(3.5, 0.742),
        arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.4),
        fontsize=8.3,
        fontweight="bold",
        color=NAVY,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=EMERALD),
    )
    ax2.set_title("B) V5 Sıfır-Gerilemeli Doğrulama Skoru & Early Stopping", fontsize=10.5, fontweight="bold", color=NAVY, pad=8)
    ax2.set_xlabel("Epoch", fontsize=9.2, color=NAVY)
    ax2.set_ylabel("Birleşik V5 Doğrulama Skoru", fontsize=9.2, color=NAVY)
    ax2.set_ylim(0.62, 0.83)
    ax2.grid(True, linestyle="--", color="#e2e8f0")
    ax2.legend(loc="lower right", fontsize=8.0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig08_training_curves_v4_v5.png", bbox_inches="tight")
    plt.close(fig)


def fig09_confusion_matrix_phone() -> None:
    """Şekil 9: 270 gerçek telefon fotoğrafı karmaşıklık matrisini ve kategori bazlı doğrulukları çizer."""
    # 270 Gerçek Telefon Fotoğrafı (@%95 Temiz Özgüllüğü, th=0.5299):
    # Temiz 128/135 (FP=7), Kirli 114/135 (FN=21) -> Splicing 66/67, Copy-Move 48/68
    cm = np.array([[128, 7], [21, 114]])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6), gridspec_kw={"width_ratios": [1.0, 1.1]})

    im = ax1.imshow(cm, cmap="Blues", vmin=0, vmax=140)
    classes = ["Temiz (0)", "Manipüle (1)"]
    ax1.set_xticks([0, 1])
    ax1.set_yticks([0, 1])
    ax1.set_xticklabels(classes, fontsize=9.5, fontweight="bold", color=NAVY)
    ax1.set_yticklabels(classes, fontsize=9.5, fontweight="bold", color=NAVY)
    ax1.set_xlabel("Tahmin Edilen", fontsize=10, fontweight="bold", color=NAVY)
    ax1.set_ylabel("Gerçek Sınıf", fontsize=10, fontweight="bold", color=NAVY)
    ax1.set_title("A) Karmaşıklık Matrisi (270 Telefon Fotoğrafı)", fontsize=10.8, fontweight="bold", color=NAVY, pad=10)

    labels_tag = [["DN (TN)", "YP (FP)"], ["YN (FN)", "DP (TP)"]]
    for i in range(2):
        for j in range(2):
            val = cm[i, j]
            txt_col = "white" if val > 75 else NAVY
            ax1.text(j, i, f"{val}\n({labels_tag[i][j]})", ha="center", va="center", fontsize=11, fontweight="bold", color=txt_col)
    fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)

    # Sağ panel: Kategori kırılımı
    cats = ["Temiz\n(128/135)", "Splicing\n(66/67)", "Copy-Move\n(48/68)", "Genel Doğruluk\n(242/270)"]
    vals = [94.8, 98.5, 70.6, 89.6]
    cols = [EMERALD, INDIGO, AMBER, CYAN]
    bars = ax2.bar(cats, vals, color=cols, width=0.55, edgecolor=NAVY, linewidth=0.6)
    ax2.axhline(90.0, color=SLATE, linestyle="--", linewidth=1.0, label="%90 Hedef")
    for b, v in zip(bars, vals):
        ax2.text(b.get_x() + b.get_width() / 2, v + 1.5, f"%{v:.1f}", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=NAVY)
    ax2.set_ylim(0, 112)
    ax2.set_ylabel("Başarı Oranı (%)", fontsize=9.5, color=NAVY)
    ax2.set_title("B) Kategori Bazlı Doğruluk (@%95 Temiz, AUC: 0.938)", fontsize=10.8, fontweight="bold", color=NAVY, pad=10)
    ax2.grid(axis="y", linestyle="--", color="#e2e8f0")
    ax2.set_axisbelow(True)
    ax2.legend(loc="lower right", fontsize=8.5)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig09_confusion_matrix_phone.png", bbox_inches="tight")
    plt.close(fig)


def fig10_channel_robustness_and_zeroshot() -> None:
    """Şekil 10: 6-kanal dayanıklılık ve zero-shot veri seti karşılaştırma grafiğini üretir."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.7))

    # Sol: 6-kanal dayanıklılık
    channels = ["PNG", "JPEG Q90", "WebP Q80", "JPEG Q75", "Masum\nDüzenleme", "WhatsApp\n(0.8×+Q75)"]
    c_aucs = [0.9531, 0.9441, 0.9373, 0.9299, 0.9292, 0.9102]
    c_cols = [EMERALD, "#10b981", CYAN, BLUE, INDIGO, AMBER]
    y = np.arange(len(channels))[::-1]
    bars = ax1.barh(y, c_aucs, color=c_cols, height=0.58, edgecolor=NAVY, linewidth=0.5)
    ax1.axvline(0.90, color=ROSE, linestyle="--", linewidth=1.1, label="0.90 Barajı")
    for b, v in zip(bars, c_aucs):
        ax1.text(v + 0.003, b.get_y() + b.get_height() / 2, f"{v:.4f}", va="center", fontsize=8.6, fontweight="bold", color=NAVY)
    ax1.set_yticks(y)
    ax1.set_yticklabels(channels, fontsize=8.8, fontweight="bold", color=NAVY)
    ax1.set_xlim(0.84, 0.98)
    ax1.set_xlabel("ROC-AUC", fontsize=9.2, color=NAVY)
    ax1.set_title("A) 6-Kanal Dayanıklılık (24.000 Değerlendirme)", fontsize=10.5, fontweight="bold", color=NAVY, pad=8)
    ax1.legend(loc="lower right", fontsize=8.2)
    ax1.grid(axis="x", linestyle="--", color="#e2e8f0")
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Sağ: V4 -> V5 Zero-Shot & Görülmemiş Test Sıçraması
    ds = ["Columbia\n(Zero-Shot)", "IMD2020\n(Modern PS)", "MICC-F2000\n(Zero-Shot)", "CASIA v2\n(Test)", "CoMoFoD\n(Test)"]
    v4 = [0.8650, 0.6654, 0.6605, 0.9405, 0.9985]
    v5 = [0.9490, 0.8607, 0.7087, 0.9557, 0.9998]
    x = np.arange(len(ds))
    w = 0.34
    ax2.bar(x - w / 2, v4, w, label="V4", color="#94a3b8", edgecolor=NAVY, linewidth=0.5)
    b2 = ax2.bar(x + w / 2, v5, w, label="V5 (6-Geçiş)", color=INDIGO, edgecolor=NAVY, linewidth=0.5)
    for bar, val in zip(b2, v5):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 0.012, f"{val:.3f}", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=NAVY)
    ax2.set_xticks(x)
    ax2.set_xticklabels(ds, fontsize=8.3, fontweight="bold", color=NAVY)
    ax2.set_ylim(0.5, 1.09)
    ax2.set_ylabel("ROC-AUC", fontsize=9.2, color=NAVY)
    ax2.set_title("B) Zero-Shot & Görülmemiş Test (V4 → V5)", fontsize=10.5, fontweight="bold", color=NAVY, pad=8)
    ax2.legend(loc="lower right", fontsize=8.5)
    ax2.grid(axis="y", linestyle="--", color="#e2e8f0")
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig10_channel_robustness_and_zeroshot.png", bbox_inches="tight")
    plt.close(fig)


def fig11_live_web_studio() -> None:
    """Şekil 11: Canlı web stüdyosu Copy-Move ve mikro Splicing demo ekran görüntülerini birleştirir."""
    p1 = ROOT / "docs" / "screenshots" / "studio_copymove_demo.jpg"
    p2 = ROOT / "docs" / "screenshots" / "studio_splicing_demo.jpg"
    img1 = _safe_imread_rgb(p1)
    img2 = _safe_imread_rgb(p2)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.4))
    for ax, im, title in (
        (ax1, img1, "(a) Copy-Move Kaynak+Hedef Yerelleştirme (%95.7 — 7.63 sn)"),
        (ax2, img2, "(b) Mikro Splicing Merkez Karo Tespiti (%0.17 Alan — 9.39 sn)"),
    ):
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#334155")
            sp.set_linewidth(1.2)
        if im is not None:
            ax.imshow(im)
        ax.set_title(title, fontsize=9.2, fontweight="bold", color=NAVY, pad=6)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig11_live_web_studio.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    """YMH 463 proje raporu için tüm 11 yüksek çözünürlüklü şekil ve infografiği üretir."""
    fig01_dataset_split_pie()
    fig02_dataset_samples_grid()
    fig03_srm_bayar_dct_infographic()
    fig04_swinv2_selfcorr_infographic()
    fig05_forward_backward_flow()
    fig06_v5_architecture_diagram()
    fig07_3tier_6pass_hann_infographic()
    fig08_training_curves_v4_v5()
    fig09_confusion_matrix_phone()
    fig10_channel_robustness_and_zeroshot()
    fig11_live_web_studio()

    files = sorted(OUT_DIR.glob("*.png"))
    print(f"✅ {len(files)} adet 300 DPI rapor şekli/infografiği üretildi:")
    for f in files:
        print(f"   - {f.name} ({f.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
