# 🔍 ForensiVision V5
### Dijital Görüntülerde Sahtecilik Tespiti ve Manipüle Bölge Yerelleştirme Sistemi
*(Digital Image Forgery Detection & Manipulated Region Localization Studio)*

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Backbone](https://img.shields.io/badge/Architecture-SwinV2--Tiny%20%2B%20SRM%2FBayar%2FDCT-6366F1)](#4-yapay-zekâ-mimarisi-forensivisionv2net--v5)
[![FastAPI](https://img.shields.io/badge/Backend-FastAPI%20%2B%20SSE-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/Frontend-React%2018%20%2B%20Vite%20%2B%20Tailwind%20v4-61DAFB?logo=react&logoColor=black)](https://react.dev/)
[![SQLite](https://img.shields.io/badge/Database-SQLite-003B57?logo=sqlite&logoColor=white)](https://www.sqlite.org/)
[![Dataset](https://img.shields.io/badge/Dataset-345K%2B%20Images%20%7C%200%20Leakage-059669)](#5-veri-mühendisliği-ve-sıfır-sahne-sızıntısı)
[![Benchmark](https://img.shields.io/badge/WhatsApp%20AUC-0.9102-D97706)](#63-6-gerçek-dünya-kanal-dayanıklılığı-24000-değerlendirme)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)

---

> **Özet:** **ForensiVision V5**, dijital fotoğraflardaki yerel manipülasyonları (**Splicing / Fotomontaj** ve **Copy-Move / Klonlama**) tespit edip piksel düzeyinde yerelleştiren; **3-akışlı derin öğrenme mimarisi**, **3-kademeli çözünürlük duyarlı çıkarım motoru**, **FastAPI + SQLite + canlı SSE backend'i** ve **React tabanlı etkileşimli web arayüzünü** tek çatıda birleştiren uçtan uca bir adli görüntü analiz platformudur.

---

## 📑 İçindekiler

0. [Canlı Uygulama Vitrini (ForensiVision V5 Stüdyo)](#0-canlı-uygulama-vitrini-forensivision-v5-stüdyo)
1. [Proje Özeti ve Neden ForensiVision V5?](#1-proje-özeti-ve-neden-forensivision-v5)
2. [V1 → V5 Gelişim Özeti](#2-v1--v5-gelişim-özeti)
3. [Tespit Edilen Manipülasyonlar ve Karar Mekanizması](#3-tespit-edilen-manipülasyonlar-ve-karar-mekanizması)
4. [Yapay Zekâ Mimarisi (ForensiVisionV2Net — V5)](#4-yapay-zekâ-mimarisi-forensivisionv2net--v5)
5. [Veri Mühendisliği ve Sıfır-Sahne-Sızıntısı](#5-veri-mühendisliği-ve-sıfır-sahne-sızıntısı)
6. [Doğrulanmış Başarım ve Benchmark Sonuçları](#6-doğrulanmış-başarım-ve-benchmark-sonuçları)
7. [Full-Stack Sistem Mimarisi ve API Referansı](#7-full-stack-sistem-mimarisi-ve-api-referansı)
8. [Proje Dizin Yapısı](#8-proje-dizin-yapısı)
9. [Kurulum, Çalıştırma ve Testler](#9-kurulum-çalıştırma-ve-testler)
10. [Dürüst Sınırlılıklar ve Kapsam Beyanı](#10-dürüst-sınırlılıklar-ve-kapsam-beyanı)
11. [Fikri Mülkiyet, Lisans ve Geliştirici](#11-fikri-mülkiyet-lisans-ve-geliştirici)

---

## 0. Canlı Uygulama Vitrini (ForensiVision V5 Stüdyo)

Aşağıdaki ekran görüntüleri, **ForensiVision V5**'in CPU üzerinde gerçek zamanlı çalıştırılarak alınan canlı çıktılarıdır. Her iki testte de sol panelde SQLite geçmiş kayıtları (`3060×4080` temiz telefon fotoğrafı `%39.2 < %46.0` → **Temiz**), sağ panelde 6-geçişli pencere skorları ve EXIF incelemesi yer alır:

### Copy-Move (Klonlama) Tespiti & Kaynak-Hedef Yerelleştirme (`%95.7` — `7.63 sn`)
![ForensiVision V5 Copy-Move Canlı Demo](docs/screenshots/studio_copymove_demo.jpg)
*DEFACTO Copy-Move (`0_000000000321.tif`, `640×480px`): Hem kopyalanan kaynak hem yapıştırılan hedef bölge sarı konturla milimetrik çizildi; soldaki dokunulmamış sandviçe sıfır yanlış pozitif.*

### Mikro Ölçekli Splicing (Montaj) Tespiti (`%0.17` Alan — `9.39 sn`)
![ForensiVision V5 Splicing Canlı Demo](docs/screenshots/studio_splicing_demo.jpg)
*DEFACTO Splicing (`1_000000096106.tif`, `640×426px`): Gökyüzündeki tüm fotoğrafın yalnızca `%0.17`'sini kaplayan ekleme, ablasyonla eklenen **Merkez Karo** (`%50.0`) sayesinde tam nokta atışı yakalandı.*

---

## 1. Proje Özeti ve Neden ForensiVision V5?

Geleneksel adli görüntü analiz araçları genellikle yalnızca tek bir sinyale (ör. sadece JPEG sıkıştırma farkı / ELA veya sadece SIFT anahtar noktaları) odaklandığı için modern Photoshop işlemlerinde ve sosyal medya yeniden sıkıştırmalarında (WhatsApp, Instagram, WebP) hızla başarısız olur.

**ForensiVision V5** bu sınırı üç mühendislik yaklaşımıyla aşar:

- **3-Akışlı Derin Adli Füzyon:** Anlamsal bağlam (`SwinV2-Tiny`), gürültü ve frekans fiziği (`SRM + Bayar + 8×8 DCT`) ve görüntü içi benzerlik (`2D Self-Correlation`) aynı anda öğrenilir.
- **Veriye Dayalı 3-Kademeli Çıkarım:** `4080×3060` gibi yüksek çözünürlüklü telefon fotoğraflarını tek bir `512×512` kareye ezmek yerine **6-geçişli merkez örtüşmeli tarama + 2B Hann dikişsiz birleştirme** kullanır; her çözünürlük kademesi kendi kalibre edilmiş karar eşiğine sahiptir.
- **Ürün Kalitesinde Web Stüdyosu:** Araştırma kodu yalnızca notebook'ta kalmaz; canlı tarama ilerlemeli (SSE), perde karşılaştırma sürgülü, opaklık ayarlı ısı haritalı, EXIF analizli ve SQLite geçmiş kayıtlı tam bir web uygulamasına dönüştürülmüştür.

---

## 2. V1 → V5 Gelişim Özeti

Detaylı mühendislik analizi için: **[V1 → V5 Gelişim Serüveni Raporu](docs/v1_to_v5_evolution_report.md)**

| Sürüm | Temel Yaklaşım | Veri Ölçeği | Öne Çıkan Kazanım / Kırılma Noktası |
| :--- | :--- | :---: | :--- |
| **V1** | Klasik SIFT+RANSAC & ELA/Gürültü | Eğitim Yok | İlk çalışan prototip; modern ve sıkıştırılmış manipülasyonlarda kırılgan |
| **V2 Pilot** | `ForensiVisionV2Net` ilk derin deneme | `10.000` | 3-akışlı mimarinin ve çok-görevli kaybın doğrulanması |
| **V2 Ana** | Geniş ölçekli derin eğitim | `298.500` | İlk güçlü Copy-Move & Splicing genellemesi |
| **V3 / V4** | `COCO_Clean` + `DEFACTO` + `CASIA v2` + `CoMoFoD` | `311.015` | Sahne sızıntısı = `0`; **204.046 görsellik** mega test ile zayıf noktaların tespiti |
| **V5 (Nihai)** | V4 Warm-Start + `IMD2020` + `Flickr30k` + 3 zorlu dinamik üretici + **6-Geçişli Motor** | **`345.222`** *(+2.563 Zero-Shot)* | Zero-Shot `Columbia` **0.865 → 0.949**, `IMD2020` **0.665 → 0.861**, Telefon **Splicing IoU 0.651 → 0.882**, WhatsApp **0.910 AUC** |

---

## 3. Tespit Edilen Manipülasyonlar ve Karar Mekanizması

| Kategori | Açıklama | Birincil Sinyal |
| :--- | :--- | :--- |
| **Image Splicing (Fotomontaj)** | Başka bir görselden kesilen nesne/kişinin sahneye eklenmesi | `SwinV2-Tiny` bağlam + `SRM/Bayar/DCT` sınır/sıkıştırma tutarsızlığı |
| **Copy-Move (Klonlama)** | Görüntü içi bir bölgenin kopyalanıp başka bir konuma yapıştırılması | `2D Self-Correlation` + döndürme/ölçekleme duyarlı V5 ince ayarı |
| **Inpainting / Removal (Silme)** | Bir nesnenin silinip çevre dokusuyla doldurulması | `cv2.inpaint` tabanlı V5 eğitimi + yerel gürültü sapması |
| **EXIF & Yazılım İzi İncelemesi** | Kamera modeli, çekim tarihi, yönlendirme ve düzenleme yazılımı izleri | `exif.py` (Photoshop, GIMP, Lightroom, Canva, Snapseed vb. tespiti) |

### 3 Seviyeli Karar ve Sıfır-FP Maske Koruması (`Zero-FP Mask Gating`)
Model, tek bir sert evet/hayır yerine **kalibre edilmiş 3 seviyeli** karar üretir:

1. **Temiz (`skor < eşik − 0.05`):** Manipülasyon izi bulunamadı; çıktı ikili maskesi tamamen sıfırlanır (temiz fotoğrafta rastgele leke bırakılmaz).
2. **Şüpheli (`eşik − 0.05 ≤ skor < eşik`):** Sınırda bulgu; uzman incelemesi önerilir.
3. **Manipülasyon Tespit Edildi (`skor ≥ eşik`):** Morfolojik temizleme ve küçük gürültü bileşeni elemesi uygulanmış piksel maskesi + ısı haritası döndürülür.

---

## 4. Yapay Zekâ Mimarisi (`ForensiVisionV2Net` — V5)

Model ağırlık dosyası: `models/v5_trained/forensivision_v5_best.pt` (`115.67 MB`, `334/334` anahtar `strict=True` doğrulanmış).

```mermaid
flowchart LR
    In["Girdi Görseli\n(512×512 Letterbox)"] --> S1["Akış 1: RGB Anlamsal\nSwinV2-Tiny Omurga"]
    In --> S2["Akış 2: Gürültü & Frekans\nSRM + Bayar + 8×8 DCT"]
    In --> S3["Akış 3: Benzerlik\n2B Öz-Korelasyon (Copy-Move)"]

    S1 --> Dec["Çok Ölçekli Dekoder\n(Feature Fusion)"]
    S2 --> Dec
    S3 --> Dec

    Dec --> H1["mask_logits\n(Piksel Olasılık)"]
    Dec --> H2["confidence_logits\n(Güvenilirlik)"]
    Dec --> H3["edge_logits\n(Manipülasyon Sınırı)"]
    Dec --> H4["cls_logits\n(Görsel Düzey Skor)"]

    H1 --> Score["Kalibreli Skor\n0.55×cls + 0.45×top5(prob×conf)"]
    H2 --> Score
    H4 --> Score
```

### 3-Kademeli Çözünürlük Duyarlı Çıkarım Motoru
Yüksek çözünürlüklü görsellerde 6 örtüşen pencereden `max()` havuzlama yapılması, temiz görsellerin skor dağılımını yukarı kaydırır. Bu nedenle `src/forensivision/fusion/v5_engine.py` içinde her çözünürlük kademesi **9.610 Kaggle karma-kanal görseli + 270 gerçek telefon fotoğrafı** ile ayrı ayrı kalibre edilmiştir:

| Çözünürlük Kademesi | Çıkarım Modu | Dengeli (`@%92 Temiz`) | Sıkı (`@%95 Temiz`) | Doğrulanmış AUC |
| :--- | :--- | :---: | :---: | :---: |
| **`≤ 512px`** | Tek Geçiş + Yatay Ayna TTA | **`0.2796`** | **`0.3329`** | `0.9581` |
| **`513 – 1280px`** | 6-Geçişli Merkez Örtüşmeli + Hann | **`0.3035`** | **`0.3510`** | `0.9555` |
| **`> 1280px`** | 6-Geçişli Merkez Örtüşmeli + Hann | **`0.4600`** | **`0.5150`** | `0.9375` *(Telefon)* |

> **Önemli Tasarım Notu (7. ROI Tuzağı):** `Global + 4 Köşe + 1 Merkez` (6 geçiş) stratejisi, 7. bir `1:1 Native Zoom ROI` geçişi eklendiğinde temiz doku gürültülerini abartarak ROC-AUC skorunu düşürdüğü (`0.9130` → `0.8942`) için ablasyon testiyle elenmiştir.  
> **Milimetrik Hizalama Garantisi:** Her letterbox penceresi istisnasız `[c_top : c_top + c_nh, c_left : c_left + c_nw]` ofsetiyle geri çözülür; kare olmayan görsellerde dahi ısı haritası kaymaz.

---

## 5. Veri Mühendisliği ve Sıfır-Sahne-Sızıntısı

Adli bilişim modellerinde en sık yapılan hata olan **aynı sahnenin temiz halinin eğitimde, sahte halinin testte bulunması (data leakage)** bu projede `canonical_scene_id` deterministik kilitlemesiyle **tamamen engellenmiştir (bölmeler arası sızıntı: `0`)**.

| Veri Seti | Rolü | Görsel Sayısı | Açıklama |
| :--- | :--- | :---: | :--- |
| **`COCO_Clean`** | Eğitim / Doğrulama / Kalib. / Test | `163.957` | Doğal temiz sahne görselleri (`DEFACTO` ile sahne kilitli) |
| **`DEFACTO`** | Eğitim / Doğrulama / Kalib. / Test | `124.586` | `Splicing` & `Copy-Move` manipülasyonları |
| **`Flickr30k`** | Eğitim (`%80`) / Test (`%20`) | `31.783` | Çeşitli gerçek dünya temiz fotoğrafları |
| **`CASIA v2`** | Eğitim / Doğrulama / Kalib. / Test | `12.472` | İnsan eliyle hazırlanmış klasik Photoshop veri seti |
| **`CoMoFoD`** | Eğitim / Doğrulama / Kalib. / Test | `10.000` | Temiz (`_O`) ve Copy-Move (`_F`) varyantları |
| **`IMD2020`** | Eğitim (`%70`) / Val (`%10`) / Test (`%20`) | `2.424` | Modern gerçek dünya Photoshop sahtecilikleri |
| **`Columbia`** | **Saf Zero-Shot Hakem** *(Eğitime Girmedi)* | `363` | DSLR sıkıştırmasız Splicing testi |
| **`COVERAGE`** | **Saf Zero-Shot Hakem** *(Eğitime Girmedi)* | `200` | Zorlu Copy-Move testi |
| **`MICC-F2000`** | **Saf Zero-Shot Hakem** *(Eğitime Girmedi)* | `2.000` | `2048×1536` döndürülmüş/ölçeklenmiş Copy-Move testi |

![Veri Seti Ölçeklenmesi ve Kaynak Mimarisi](docs/figures/fig1_dataset_and_training_growth.png)

---

## 6. Doğrulanmış Başarım ve Benchmark Sonuçları

Aşağıdaki tüm metrikler **sıfır eğitim sızıntılı**, gerçek kayıtlı benchmark ve kalibrasyon çıktılarıdır.

### 6.1 270 Gerçek Akıllı Telefon Fotoğrafı (`4080×3060px`)
*(`135` Temiz + `68` Copy-Move + `67` Splicing — `@%95 Temiz Özgüllüğü`, `th=0.5299`)*

| Metrik | V4 (6-Geçiş + Hann) | **V5 (6-Geçiş + Hann)** | Değişim |
| :--- | :---: | :---: | :---: |
| **ROC-AUC** | `0.9130` | **`0.9375`** | `+0.0245` |
| **Splicing Yakalama** | — | **`%98.5`** *(66/67)* | — |
| **Splicing Yerelleştirme (IoU / Dice)** | `0.6505` / — | **`0.8824` / `0.9225`** | **`+0.2319 IoU`** |
| **Copy-Move Yakalama** | — | **`%70.6`** *(48/68)* | — |
| **Copy-Move Yerelleştirme (IoU / Dice)** | `0.2259` / — | **`0.3163` / `0.4348`** | **`+0.0904 IoU`** |
| **Temiz Özgüllüğü** | — | **`%94.8`** *(128/135)* | — |
| **Genel Doğruluk / Kesinlik / F1** | — | **`%89.6` / `%94.2` / `0.891`** | — |

![Gerçek Telefon Fotoğraflarında V4 → V5 İlerlemesi](docs/figures/fig2_real_world_phone_evolution.png)

### 6.2 Görülmemiş Test ve Saf Zero-Shot Sıçraması (`25.447` Tekil Görsel)
49.447 değerlendirmelik Kaggle nihai testinde (Bölüm A genel ROC-AUC: **`0.9454`**):

![Zero-Shot ve Görülmemiş Test Sıçraması](docs/figures/fig3_zero_shot_and_unseen_leap.png)

### 6.3 6 Gerçek Dünya Kanal Dayanıklılığı (`24.000` Değerlendirme)
`4.000` dengeli görsel × `6` sıkıştırma ve sosyal medya kanalı (ortalama ROC-AUC **`0.9335`**). En sert kanal olan **WhatsApp (`0.8× + JPEG Q75`)** bile `0.90` barajını aşmıştır (**`0.9102`**):

![6-Kanal Dayanıklılık Testi](docs/figures/fig4_channel_robustness_v5.png)

### 6.4 Tarama Ablasyonu ve 3-Kademeli Eşik Kalibrasyonu

![Ablasyon ve 3-Kademeli Kalibrasyon](docs/figures/fig5_ablation_and_3tier_calibration.png)

---

## 7. Full-Stack Sistem Mimarisi ve API Referansı

```mermaid
flowchart TB
    UI["React 18 + Vite + TypeScript\nTailwind CSS v4 Stüdyo (:5173)"] <-->|"REST & SSE Proxy (/api)"| API["FastAPI Backend (:8000)\nSwagger: /docs"]
    API --> Engine["ForensiVisionV5Engine\n(Tek Seferlik Model Yükleme)"]
    API --> Exif["EXIF & Yön Düzeltme\n(exif.py)"]
    API --> Vis["Görsel Çıktı Üretici\n(visuals.py: original, heatmap, overlay, mask, thumb)"]
    API --> DB[("SQLite Geçmiş Deposu\ndata/history/forensivision.db")]
```

### Öne Çıkan Arayüz Özellikleri
- **Sürükle-Bırak Yükleme:** JPG, PNG, WebP, TIFF, BMP (maks. 30 MB) + otomatik telefon EXIF yönlendirme düzeltmesi.
- **Hassasiyet Seçimi:** `Dengeli (%92 Temiz)` / `Sıkı (%95 Temiz)`.
- **Canlı AI Tarama Akışı:** SSE üzerinden gerçek zamanlı adım ilerlemesi ve tarama çizgisi animasyonu.
- **4 Modlu Etkileşimli İnceleyici:**
  1. **Karşılaştırma:** Fare ve dokunmatik destekli **Orijinal ↔ V5 Analiz perde sürgüsü**
  2. **Isı Haritası:** Şeffaf BGRA Inferno katmanı + canlı **opaklık kaydırıcısı (`%0–%100`)**
  3. **İkili Maske:** Morfolojik temizlenmiş `0/255` manipülasyon maskesi
  4. **Orijinal:** Temiz referans görünüm
- **Geçmiş & Dışa Aktarma:** SQLite yan paneli (önizleme, filtre, silme), **Bindirme PNG**, **Maske PNG**, **JSON Rapor** ve **Yazdırılabilir Rapor**.

### REST & SSE API Uç Noktaları

| Metot | Uç Nokta | Açıklama |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Sunucu, model yükleme durumu, cihaz (`CPU`/`CUDA`) ve 3 kademe yapılandırması |
| `POST` | `/api/analyze` | Senkron görsel analizi (`file`, `sensitivity=balanced\|strict`) |
| `POST` | `/api/analyze/stream` | **SSE** canlı adım ilerlemeli analiz akışı (`progress` → `complete`) |
| `GET` | `/api/history` | Kaydedilmiş analizler ve özet istatistikler (`limit`, `offset`) |
| `GET` | `/api/history/{record_id}` | Tekil analiz detayı |
| `DELETE` | `/api/history/{record_id}` | Analiz kaydını ve ilişkili görselleri siler |
| `GET` | `/api/assets/{record_id}/{filename}` | Path-traversal korumalı görsel varlık servisi |

### Ölçülmüş CPU Gecikmeleri (`models/v5_trained/forensivision_v5_best.pt`)
- **Model yükleme (sunucu açılışında 1 kez):** `~1.46 sn`
- **Kademe 1 (`512×512`, `single_tta`):** `~5.2 sn`
- **Kademe 3 (`1600×1200`, `six_pass`):** `~12.8 sn`

---

## 8. Proje Dizin Yapısı

```text
ForensiVision/
├── src/forensivision/
│   ├── models/                # ForensiVisionV2Net (SwinV2-Tiny + SRM/Bayar/DCT + 2D Self-Corr) & losses
│   ├── fusion/
│   │   ├── v5_engine.py       # 3-kademeli V5 üretim çıkarım motoru (Hann + Zero-FP Gating)
│   │   ├── exif.py            # EXIF okuma, düzenleme yazılımı tespiti, yön düzeltme
│   │   ├── pipeline_v2.py     # Geriye dönük uyumlu V2 hibrit hattı
│   │   └── meta_classifier.py # Stacking meta-sınıflandırıcı
│   ├── backend/
│   │   ├── app.py             # FastAPI servisleri + SSE canlı akış
│   │   ├── storage.py         # SQLite analiz geçmişi deposu
│   │   └── visuals.py         # Unicode-güvenli görsel çıktı üreticisi
│   ├── datasets/              # Sahne-kilitli veri okuyucuları ve bozulma simülatörleri
│   ├── copy_move/             # Klasik SIFT+RANSAC & yoğun alan Copy-Move modülleri
│   ├── splicing/              # Klasik ELA ve gürültü tutarsızlık modülleri
│   ├── evaluation/            # IoU, Dice, F1, ROC-AUC metrik araçları
│   └── visualization/         # Maske ve kontur bindirme yardımcıları
├── frontend/                  # React 18 + Vite + TypeScript + Tailwind CSS v4 Stüdyo
│   └── src/
│       ├── components/        # Header, HistorySidebar, UploadZone, ScanProgress, ForensicViewer, VerdictPanel
│       ├── api.ts             # REST + buffered ReadableStream SSE istemcisi
│       └── types.ts           # TypeScript veri sözleşmeleri
├── docs/
│   ├── v1_to_v5_evolution_report.md  # V1 -> V5 mühendislik raporu
│   ├── figures/                      # 5 adet 300 DPI yüksek çözünürlüklü grafik
│   └── screenshots/                  # Canlı web arayüzü vitrin ekran görüntüleri
├── notebooks/                 # Kaggle V4/V5 eğitim, mega-benchmark ve kalibrasyon notebook'ları
├── scripts/
│   ├── start_studio.ps1       # Tek komutla backend + frontend başlatıcı
│   ├── generate_v1_to_v5_report_figures.py
│   ├── generate_kaggle_v5_notebook.py
│   ├── generate_kaggle_v5_ultimate_benchmark_notebook.py
│   ├── generate_kaggle_v5_calibration_notebook.py
│   └── run_pyramid_ablation_test.py
├── tests/
│   ├── test_v5_engine.py      # V5 motor, EXIF, kademe ve checkpoint testleri
│   ├── test_backend_api.py    # FastAPI, SQLite CRUD, SSE ve güvenlik testleri
│   └── test_v2_pipeline.py    # Sahne sızıntısı, SRM/Bayar ve V2 testleri
├── models/                    # Model ağırlıkları (.pt dosyaları .gitignore ile korunur)
├── app.py                     # Eski Streamlit prototipi
├── requirements.txt           # Python bağımlılıkları
└── README.md
```

---

## 9. Kurulum, Çalıştırma ve Testler

### Ön Koşullar
- **Python 3.11+** (önerilen)
- **Node.js 20+** ve **npm**

### 1. Kurulum
```powershell
git clone https://github.com/Yigit-Kerem-Canbay/ForensiVision-Dijital-Goruntulerde-Sahtecilik-Tespiti-ve-Manipule-Bolge-Yerellestirme-Sistemi.git
cd "ForensiVision Dijital Görüntülerde Sahtecilik Tespiti ve Manipüle Bölge Yerelleştirme Sistemi"

# Python ortamı
python -m venv .venv
.\.venv\Scripts\Activate.ps1     # Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
pip install -e .

# React Frontend bağımlılıkları
Set-Location frontend
npm install
Set-Location ..
```

### 2. Tek Komutla Başlatma (Önerilen — Windows PowerShell)
```powershell
.\scripts\start_studio.ps1
```
- **React Stüdyo:** `http://localhost:5173`
- **FastAPI Swagger Dokümantasyonu:** `http://127.0.0.1:8000/docs`

### 3. Manuel Başlatma (İki Ayrı Terminal)
```powershell
# Terminal 1 — Backend
.\.venv\Scripts\python.exe -m uvicorn forensivision.backend.app:app --host 127.0.0.1 --port 8000

# Terminal 2 — Frontend
Set-Location frontend
npm run dev
```

### 4. Testler ve Üretim Derlemesi
```powershell
# Backend + V5 Motor + V2 Pipeline testleri
.\.venv\Scripts\pytest tests/test_v5_engine.py tests/test_backend_api.py tests/test_v2_pipeline.py -v

# Frontend TypeScript kontrolü ve üretim derlemesi
Set-Location frontend
npm run build
Set-Location ..

# 300 DPI rapor grafiklerini yeniden üretme
.\.venv\Scripts\python.exe scripts/generate_v1_to_v5_report_figures.py
```

---

## 10. Dürüst Sınırlılıklar ve Kapsam Beyanı

Bilimsel dürüstlük ve şeffaflık gereği sistemin bilinen sınırları aşağıda açıkça belirtilmiştir:

- **%100 Yapay Zekâ Üretimi Görseller (Midjourney, Flux vb.):** Kapsam dışıdır. Model yerel manipülasyonları (`Copy-Move`, `Splicing`) tespit etmek üzere eğitilmiştir; tümüyle üretilmiş görselleri ayırt etmez.
- **Çok Küçük Görseller (`< 320px`) ve `Places365` Tarzı Küçük Önizlemeler:** Yoğun sıkıştırma ve detay kaybı yanlış alarm oranını yükseltir. Arayüz bu durumda kullanıcıyı otomatik olarak uyarır.
- **Araç İçi Video Kareleri (`BDD100K`):** Video sıkıştırma artefaktları nedeniyle alan kayması (domain shift) gözlenir.
- **Saf Zero-Shot Döndürülmüş Yüksek Çözünürlüklü Copy-Move (`MICC-F2000` / `COVERAGE`):** `0.704–0.709` ROC-AUC aralığındadır; V4'e göre anlamlı artış sağlanmış olsa da en zorlu senaryodur.

> ⚖️ **Akademik Uyarı:** ForensiVision bir araştırma ve bitirme projesi prototipidir; çıktıları kesin hukuki hüküm oluşturmaz, uzman incelemesine yardımcı adli göstergelerdir.

---

## 11. Fikri Mülkiyet, Lisans ve Geliştirici

> [!IMPORTANT]
> **Model Ağırlıkları Politikası:** Kaynak kodlar eğitim ve araştırma amaçlı olarak [MIT Lisansı](https://opensource.org/licenses/MIT) ile açıktır. Büyük eğitilmiş model ağırlıkları (`*.pt`, `*.pth`, `*.onnx`) `.gitignore` ile depo dışında tutulur; ticari kullanım veya özel dağıtım proje sahibinin yazılı iznine tabidir.

**Yiğit Kerem Canbay**  
- Proje: *ForensiVision — Dijital Görüntülerde Sahtecilik Tespiti ve Manipüle Bölge Yerelleştirme Sistemi*  
- GitHub: [@Yigit-Kerem-Canbay](https://github.com/Yigit-Kerem-Canbay)
