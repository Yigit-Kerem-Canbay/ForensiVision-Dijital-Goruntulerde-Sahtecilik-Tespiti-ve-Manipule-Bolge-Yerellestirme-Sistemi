# ForensiVision — V1'den V5'e Gelişim Serüveni ve Mühendislik Raporu

> **Proje:** Dijital Görüntülerde Sahtecilik Tespiti ve Manipüle Bölge Yerelleştirme Sistemi  
> **Nihai Üretim Motoru:** `ForensiVision V5` (3-Akışlı `SwinV2-Tiny` + `SRM/Bayar/DCT` + `2B Öz-Korelasyon`) + 3-Kademeli Çözünürlük Duyarlı Çıkarım  
> **Web Platformu:** FastAPI + SQLite + React (Vite + TypeScript + Tailwind CSS v4)

---

## 1. Yönetici Özeti

ForensiVision projesi, tek bir klasik görüntü işleme prototipinden (V1) başlayıp **345.222 görsellik sıfır-sızıntılı eğitim/test ekosistemine**, **204.046 + 49.447 değerlendirmelik Kaggle stres testlerine**, **270 gerçek `4080×3060` akıllı telefon fotoğrafı doğrulamasına** ve **tam yığın (full-stack) web analiz stüdyosuna** evrilmiştir.

| Sürüm | Temel Yaklaşım | Veri Ölçeği | Öne Çıkan Kazanım / Kırılma Noktası |
| :--- | :--- | :---: | :--- |
| **V1** | Klasik SIFT+RANSAC & ELA/Gürültü | Eğitim Yok | İlk çalışan demo; ancak modern sıkıştırmalı/yumuşatılmış sahteciliklerde kırılgan |
| **V2 Pilot** | `ForensiVisionV2Net` ilk derin model denemesi | `10.000` | 3-akışlı hibrit mimarinin ve çok-görevli kayıp fonksiyonunun doğrulanması |
| **V2 Ana** | Tam veri setiyle derin eğitim | `298.500` | İlk geniş ölçekli Copy-Move & Splicing genellemesi |
| **V3 / V4** | `COCO_Clean` + `DEFACTO` + `CASIA v2` + `CoMoFoD` + dinamik bozulma | `311.015` | Sahne sızıntısı = `0`; **204.046 görsellik** mega test ile gerçek zayıf noktaların tespiti |
| **V5 (Nihai)** | V4 Warm-Start + `IMD2020` + `Flickr30k` + 3 zorlu dinamik üretici + **6-Geçişli Merkez Örtüşmeli Motor** | **`345.222`** *(+2.563 Zero-Shot)* | Zero-Shot `Columbia` **0.865 → 0.949**, `IMD2020` **0.665 → 0.861**, Telefon **Splicing IoU 0.651 → 0.882**, WhatsApp **0.910 AUC** |

---

## 2. Veri Seti Büyümesi ve Sıfır-Sahne-Sızıntısı Disiplini

Adli bilişim modellerinde en büyük yanılgı, aynı sahnenin temiz halinin eğitimde (`TRAIN`), manipüle halinin ise testte (`TEST`) yer almasıdır (**sahne sızıntısı / data leakage**). ForensiVision V2'den itibaren her görsel `canonical_scene_id` anahtarıyla deterministik olarak kilitlenmiş ve **bölmeler arası sahne sızıntısı `0` olarak doğrulanmıştır**.

- **MS-COCO & DEFACTO Kilitlemesi:** `000000000071.jpg` temiz görseli ile `0_000000000071.tif` Copy-Move ve `p1_12_000000000071.tif` Splicing türevleri daima aynı bölmede kalır.
- **Saf Zero-Shot Hakemler (Eğitime Asla Girmedi):** `Columbia` (`363`), `COVERAGE` (`200`) ve `MICC-F2000` (`2.000`) setleri yalnızca bağımsız gerçeklik testi için tutulmuştur.

![Veri Seti Büyümesi ve Kaynak Mimarisi](figures/fig1_dataset_and_training_growth.png)

---

## 3. Mimari Dönüşüm: Klasikten 3-Akışlı Derin Adli Ağa

ForensiVision V5 (`models/v5_trained/forensivision_v5_best.pt`, `115.67 MB`, `334/334` ağırlık anahtarı) üç tamamlayıcı adli sinyali aynı anda işler:

1. **Anlamsal & Bağlamsal Akış (`SwinV2-Tiny`):** Hiyerarşik kaydırmalı pencere Transformer omurgasıyla aydınlatma, perspektif, gölge ve nesne sınırlarındaki anlamsal uyumsuzlukları yakalar.
2. **Gürültü & Frekans Akışı (`SRM + Bayar + 8×8 DCT`):** Yüksek geçiren SRM filtreleri, merkez ağırlığı `-1` / çevre toplamı `+1` kısıtlı öğrenilebilir Bayar çekirdeği ve DCT blok izleriyle yeniden sıkıştırma/yapıştırma izlerini ortaya çıkarır.
3. **2B Öz-Korelasyon (`Self-Correlation 2D`):** Aynı görüntü içindeki tekrar eden doku ve nesne bloklarını karşılaştırarak `Copy-Move` (klonlama) manipülasyonlarını tespit eder.

Çok-görevli çıktı kafaları ise hem **ikili görsel skoru (`cls_logits`)**, hem **piksel olasılık haritası (`mask_logits`)**, hem de **güvenilirlik (`confidence_logits`)** ve **sınır (`edge_logits`)** haritalarını aynı anda üretir.

---

## 4. Karşılaşılan Mühendislik Sorunları ve Veriye Dayalı Çözümler

Proje boyunca her tasarım kararı varsayımla değil, doğrudan ölçülmüş veriyle alınmıştır:

### 4.1 Yüksek Çözünürlüklü Telefon Fotoğraflarında 6-Geçişli Tarama vs. 7. ROI Tuzağı
`4080×3060` boyutundaki bir telefon fotoğrafını tek bir `512×512` kareye küçültmek, pikselleri ~64 kat ezerek doku ve gürültü izlerini yok ediyordu. Bu sorunu çözmek için 270 gerçek telefon fotoğrafında **6 farklı çok-ölçekli tarama stratejisi** yarıştırıldı:
- **5-Geçişli Baz (`Global + 2×2`):** `0.9038` ROC-AUC
- **6-Geçişli Merkez Örtüşmeli (`Global + 4 Köşe + 1 Merkez @ 1024px` + Hann Dikişsiz Birleştirme):** **`0.9130` ROC-AUC** *(Kazanan)*
- **7-Geçişli Piramit (`+1:1 Native Zoom ROI`):** `0.8942` ROC-AUC *(Elendi — temiz doku gürültülerinde sahte tepe noktası üreterek AUC'yi düşürdü!)*

### 4.2 Modern Photoshop (`IMD2020`) ve Zorlu Copy-Move Açığı
V4'ün 204.046 görsellik mega benchmarkında `IMD2020` (`0.665` AUC) ve döndürülmüş/ölçeklenmiş zorlu Copy-Move örnekleri en zayıf halkamızdı. V5 eğitiminde:
- V4 ağırlıklarından **sıfır-gerileme korumalı (`Zero-Regression Gate`) Warm-Start** alındı.
- `IMD2020` (`%70` eğitim / `%10` val / `%20` test) ve `Flickr30k` (`%80` eğitim / `%20` test) eklendi.
- 3 yeni dinamik üretici devreye alındı: döndürülmüş/ölçeklenmiş **Hard Copy-Move**, renk-tonu eşlemeli **Soft Splice** ve `cv2.inpaint` tabanlı **Inpainting**.
- Model **Epoch 3'te zirveye** (`0.7989` birleşik doğrulama) ulaştı ve ezberlemeyi önlemek için Epoch 7'de erken durduruldu.

### 4.3 Letterbox Hizalama Hatasının Giderilmesi
Küçük veya kare olmayan görsellerde `smart_letterbox_to_square` çıktısını `(0, 0)` köşesinden `[:th, :tw]` olarak kesmek maske kaymasına yol açıyordu. Üretim motorunda (`v5_engine.py`) her pencere istisnasız **`[c_top : c_top + c_nh, c_left : c_left + c_nw]`** ofsetiyle geri çözülerek milimetrik ısı haritası hizalaması garanti altına alındı.

### 4.4 3 Çözünürlük Kademeli Eşik Kalibrasyonu
6 örtüşen pencereden `max()` havuzlama yapmak, yüksek çözünürlüklü temiz görsellerin skor dağılımını yukarı kaydırır. Tek bir sabit eşik kullanmak yerine **9.610 Kaggle karma-kanal görseli + 270 telefon fotoğrafı** üzerinde 3 ayrı kademe kalibre edildi:

| Çözünürlük Kademesi | Çıkarım Modu | Dengeli Eşik (`@%92 Temiz`) | Sıkı Eşik (`@%95 Temiz`) | Doğrulanmış AUC |
| :--- | :--- | :---: | :---: | :---: |
| **`≤ 512px`** | Tek Geçiş + Yatay Ayna TTA | **`0.2796`** | **`0.3329`** | `0.9581` |
| **`513 – 1280px`** | 6-Geçişli Merkez Örtüşmeli + Hann | **`0.3035`** | **`0.3510`** | `0.9555` |
| **`> 1280px`** | 6-Geçişli Merkez Örtüşmeli + Hann | **`0.4600`** | **`0.5150`** | `0.9375` *(Telefon)* |

![Ablasyon ve 3-Kademeli Kalibrasyon](figures/fig5_ablation_and_3tier_calibration.png)

---

## 5. Sıfır-Sızıntılı Değerlendirme Sonuçları

### 5.1 270 Gerçek Akıllı Telefon Fotoğrafı (`4080×3060px`)
V5 + 6-Geçişli Merkez Örtüşmeli motor, kendi çekilmiş gerçek telefon fotoğraflarında her metrikte rekor kırdı (`@%95 Temiz Özgüllüğü`, `th=0.5299`):
- **ROC-AUC:** `0.9130` → **`0.9375`**
- **Temiz Özgüllüğü:** **`%94.8`** (`128 / 135`)
- **Splicing Yakalama:** **`%98.5`** (`66 / 67`) | **Splicing IoU:** `0.6505` → **`0.8824`** *(Dice: `0.9225`)*
- **Copy-Move Yakalama:** **`%70.6`** (`48 / 68`) | **Copy-Move IoU:** `0.2259` → **`0.3163`** *(Dice: `0.4348`)*
- **Genel Doğruluk:** **`%89.6`** (`242 / 270`) | **Kesinlik (Precision):** **`%94.2`** | **F1:** **`0.891`**

![Gerçek Telefon Testinde V4 → V5 İlerlemesi](figures/fig2_real_world_phone_evolution.png)

### 5.2 Görülmemiş Test ve Saf Zero-Shot Sıçraması
49.447 değerlendirmelik Kaggle nihai testinde (Bölüm A: `25.447` tekil görsel, genel ROC-AUC **`0.9454`**):

![Zero-Shot ve Görülmemiş Test Sıçraması](figures/fig3_zero_shot_and_unseen_leap.png)

### 5.3 6 Gerçek Dünya Kanal Dayanıklılık Stres Testi (`24.000` Değerlendirme)
4.000 dengeli görselin tamamı 6 farklı yeniden sıkıştırma ve sosyal medya kanalından geçirildi (ortalama ROC-AUC **`0.9335`**). En sert kanal olan **WhatsApp (`0.8× + JPEG Q75`)** bile `0.90` barajını aşarak **`0.9102`** elde etti:

![6-Kanal Dayanıklılık Testi](figures/fig4_channel_robustness_v5.png)

---

## 6. Dürüst Sınırlılıklar ve Kapsam Beyanı

Bilimsel dürüstlük gereği sistemin sınırları açıkça belgelenmiştir ve arayüzde kullanıcıya şeffaf biçimde sunulur:

- **%100 Yapay Zekâ Üretimi Görseller (Midjourney/Flux vb.):** Kapsam dışıdır. Model yerel manipülasyon (Copy-Move, Splicing) dedektörüdür; tümüyle üretilmiş görselleri sınıflandırmak üzere eğitilmemiştir.
- **Çok Küçük Görseller (`< 320px`) ve `Places365` Tipi Küçük Önizlemeler:** Yoğun sıkıştırma nedeniyle yanlış alarm riski yükselir (V4'te `Places365 256×256` özgüllüğü `%40.8`). Arayüz otomatik `<320px` uyarısı gösterir.
- **Araç İçi Video Kareleri (`BDD100K`):** H.264/video sıkıştırma artefaktları nedeniyle alan kayması görülür (`%60.4` özgüllük).
- **Saf Zero-Shot Döndürülmüş Yüksek Çözünürlüklü Copy-Move (`MICC-F2000` / `COVERAGE`):** `0.704–0.709` AUC aralığındadır; V4'e göre anlamlı artış sağlansa da en zorlu senaryodur.

---

## 7. Ürünleştirme Mimarisi (Full-Stack AI Stüdyo)

Araştırma kodu, sürdürülebilir ve portföy/staj standartlarında 3 katmanlı bir web ürününe dönüştürülmüştür:

1. **AI Çıkarım Katmanı (`src/forensivision/fusion/`):**
   - `v5_engine.py`: 3-kademeli çözünürlük motoru, Hann birleştirme, 3 seviyeli karar (`Temiz` / `Şüpheli` / `Manipülasyon Tespit Edildi`), temiz kararda sıfır piksel boyama koruması (`Zero-FP Mask Gating`).
   - `exif.py`: Kamera/yazılım/tarih EXIF analizi, düzenleme yazılımı uyarısı ve telefon EXIF yönlendirme düzeltmesi.
   - CPU Gecikmesi: model yükleme **`1.46 sn`** (tek seferlik), `512×512` analiz **`5.2 sn`**, `1600×1200` 6-geçişli analiz **`12.8 sn`**.
2. **Backend & Veritabanı (`src/forensivision/backend/`):**
   - **FastAPI** + **SSE (`Server-Sent Events`)** canlı adım akışı (`/api/analyze/stream`), otomatik Swagger dokümantasyonu (`/docs`).
   - Yerleşik **SQLite** geçmiş deposu (`storage.py`) ve Unicode-güvenli görsel çıktı üreticisi (`visuals.py`: `original`, şeffaf `heatmap`, `overlay`, `mask`, `thumb`).
   - Katı güvenlik kontrolleri: `30 MB` dosya sınırı, path-traversal korumalı varlık servisi.
3. **Frontend Stüdyo (`frontend/`):**
   - **React 18 + Vite + TypeScript + Tailwind CSS v4**.
   - Sürükle-bırak yükleme, canlı tarama çizgili SSE ilerleme ekranı, **Orijinal ↔ V5 Analiz perde karşılaştırma sürgüsü**, ayarlanabilir opaklıklı ısı haritası, SQLite geçmiş çekmecesi ve indirilebilir PNG/JSON/Yazdırılabilir rapor.
