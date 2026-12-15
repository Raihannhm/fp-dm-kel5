# HOSR — Hierarchical Open-Set Recognition pada Gambar Hewan (60 Kelas)

Final Project **Data Mining — Kelompok 5**.

Sistem pengenalan citra *open-set* secara hierarkis untuk **60 spesies hewan *known*** dengan pendekatan ***Graceful Abstraction*** — alih-alih memaksa gambar spesies asing (*unknown*) menjadi spesies yang salah atau sekadar menolaknya sebagai `"Unknown"`, sistem menaikkan prediksi secara bertahap mengikuti pohon taksonomi hewan.

| Level Keluaran | Arti | Contoh |
|---|---|---|
| `leaf` | Spesies *known* spesifik (lolos *threshold* spesies) | `leopard`, `hippopotamus`, `squid` |
| `sub_cluster` | Kelompok taksonomi hasil *voting* tetangga terdekat | `Mamalia`, `Burung`, `Karnivora`, `Serangga` |
| `root` | Masih terdeteksi sebagai hewan, tetapi kelompok belum sepakat | `Hewan` |
| `out_of_domain` | Di luar domain hewan (melampaui batas *root* / ditolak gerbang) | `Non-Hewan` |

> **Cakupan Gerbang Hewan (*Animal Gate*):** Web app Gradio menerapkan gerbang hewan *zero-shot* CLIP ViT-B/16 (`configs/animal_gate.json`) secara **OR** dengan *pipeline* inti. Seluruh **Tabel A–E, evaluasi Ground Truth (Seksi 14), dan `outputs/results_test.csv`** tetap dihitung **tanpa gerbang** agar hasil evaluasi inti konsisten; evaluasi gerbang dilaporkan terpisah pada Seksi 15 notebook dan `outputs/tables/table_clip_animal_gate_*.csv`.

---

## Arsitektur & Alur Metode

Seluruh *backbone* bersifat **beku (*frozen*)** tanpa *training* ulang jaringan (*zero fine-tuning*):

```text
Foto Uji (RGB, EXIF-corrected)
  │
  ▼  [1] Ekstraksi Fitur Leaf — DINOv2 ViT-S/14 beku (518×518, L2-norm, 384-dim)
  │
  ├──► Jarak ke 3 prototipe KMeans terdekat ≤ τ_kelas ?  ── Ya ──► LEAF (Nama Spesies)
  │
  ▼ Tidak
  │
  ├──► Jarak ke centroid semua hewan > τ_root (kuantil 0,99)
  │    ATAU ditolak Gerbang Zero-Shot CLIP (khusus App) ? ── Ya ──► OUT_OF_DOMAIN (Non-Hewan)
  │
  ▼ Tidak (masih hewan unknown)
  │
  ▼  [2] Rute Taksonomi — CLIP ViT-B/16 beku (224×224, L2-norm, 768-dim)
     Ambil k = 5 prototipe spesies terdekat → voting berbobot kemiripan pada pohon taksonomi
     (sub-kelompok → kelompok → vertebrata/invertebrata)
       ├──► Tingkat paling spesifik dengan porsi suara ≥ α (0,8) ──► SUB_CLUSTER (Kelompok)
       └──► Tidak ada tingkat yang mencapai α                    ──► ROOT ("Hewan")
```

**Ringkasan Kalibrasi Parameter (dari 12 *class-fold* *pseudo-unknown*):**
- **Leaf (`dinov2_vits14`, tanpa PCA):** $k = 3$ prototipe KMeans per kelas; $\tau_{\text{kelas}} = \text{mean} + \gamma \cdot \text{std}$ dari jarak *out-of-fold* ($\gamma = 1{,}0$, meminimalkan *mislabeling* dengan syarat *leaf retention* $\ge 0{,}85$).
- **Root (`Non-Hewan`):** kuantil `0,99` jarak latih ke centroid seluruh kelas ($\tau_{\text{root}} \approx 0{,}9932$).
- **Rute Taksonomi (`clip_vitb16`):** $k = 5$ tetangga terdekat, ambang konsensus $\alpha = 0{,}8$ (memaksimalkan label kelompok tepat dengan salah cabang $\le 5\%$).

---

## Ringkasan Hasil Evaluasi

Angka lengkap tersedia di `outputs/FINAL_REPORT.md` dan `outputs/tables/table_main_metrics.csv`.

| Kelompok | Metrik | Validasi / Proxy | Ground Truth Test (90 Kelas) |
|---|---|---:|---:|
| Closed-Set (5-Fold Grouped) | Accuracy / Macro-F1 (60 spesies) | **96,3% / 96,2%** | — |
| Known Species | Leaf Retention / Akurasi Kondisional di Leaf | 85,3% / — | **87,8% / 98,5%** (acc leaf 86,5%) |
| Anti-Mislabeling | Unknown salah disebut spesies (*Mislabel Rate*) | 7,4% | **8,1%** |
| Deteksi Unknown | AUROC / FPR95 | **0,951** / 27,3% | — |
| Hierarki Unknown | Kelompok tepat / Salah cabang / Root | 63,0% / 4,8% / 18,4% | **78,6% / 2,9% / 8,3%** |
| Kualitas Hierarki | Hierarchical Appropriateness (HA) | 0,835 | **0,879** |
| Non-Hewan (OOD) | Tolak CIFAR-10 kendaraan / Unknown hewan ikut ditolak | **84,5%** / 6,5% | — / **2,1%** |

**Perbandingan dengan *baseline* pohon clustering (pada 30 spesies *unknown* nyata di Ground Truth):**
- Rute taksonomi meningkatkan label kelompok **tepat** dari **73,9% → 78,6%** dan menekan **salah cabang** dari **8,9% → 2,9%**.

---

## Instalasi & Cara Menjalankan

### 1. Prasyarat & Instalasi Dependensi
Disarankan memakai Python **3.10+** di dalam *virtual environment*. Instalasi bawaan berjalan di **CPU** (untuk akselerasi GPU, pasang `torch` dan `torchvision` sesuai versi CUDA dari [pytorch.org](https://pytorch.org)).

```bash
# Clone repositori
git clone https://github.com/Raihannhm/fp-dm-kel5.git
cd fp-dm-kel5

# Buat dan aktifkan virtual environment
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate

# Pasang dependensi inti + web app (Gradio & SHAP)
pip install -r requirements.txt
pip install -r app/requirements.txt
```

### 2. Menjalankan Web App Lokal (Gradio + SHAP)
Web app hanya memerlukan artefak yang sudah tersedia di repositori (`outputs/artifacts/`, `configs/taxonomy.json`, `configs/animal_gate.json`) dan **tidak membutuhkan folder `data/`**.

```bash
python app/main.py
```

Buka alamat lokal yang ditampilkan Gradio (bawaan: `http://127.0.0.1:7860`, `share=False`).
- **Run pertama memerlukan koneksi internet** untuk mengunduh bobot pretrained `dinov2_vits14`, `clip_vitb16`, dan `CLIP ViT-B-16 (openai)` ke cache lokal `timm`/`open_clip`.
- Tombol **Klasifikasi** berjalan cepat tanpa SHAP. Tombol **Jelaskan** menghitung *heatmap* **SHAP** (*partition explainer* + *blur masker*) hanya saat diklik (`max_evals` bawaan `50`; pada benchmark CPU `max_evals=100` memakan rata-rata `54,8` detik/gambar).

### 3. Menyiapkan Dataset & Ekstraksi Fitur (Opsional — Reproduksi Eksperimen)
Dataset gambar mentah (`data/` dan `animals/`) tidak di-commit ke Git. Untuk menjalankan ekstraksi fitur ulang:
1. Unduh *Animal Image Dataset (90 Different Animals)* (Banerjee, 2022) dan susun split lokal:
   - `data/train/<kelas>/*.jpg` (2.598 gambar, 60 kelas *known*)
   - `data/test/*.jpg` (2.323 gambar tanpa label)
   - `animals/<kelas>/*.jpg` (khusus evaluasi akhir Ground Truth Seksi 14)
   - `outputs/cache/cifar/cifar-10-python.tar.gz` (opsional, untuk uji OOD nyata Tabel D)
2. Pastikan `outputs/cache/meta.pkl` sudah terbentuk dari Seksi 1 notebook, lalu jalankan ekstraksi per backbone (resumable & ter-cache di `outputs/cache/features/<backbone>/`):

```bash
python extract_features.py --backbone dinov2_vits14 --batch-size 32
python extract_features.py --backbone clip_vitb16 --batch-size 32
# Kandidat lain: resnet50, efficientnet_b0, bioclip, bioclip2, dinov2_vitb14
```

### 4. Meninjau Notebook Lengkap
Seluruh hasil eksekusi 16 seksi (Seksi 0–15) beserta tabel dan visualisasi sudah tersimpan di **`notebook_hosr_executed.ipynb`** dan dapat langsung dibuka lewat Jupyter / VS Code tanpa menjalankan ulang ekstraksi fitur.

---

## Skenario Uji Coba & Evaluasi

Validasi metode dilakukan melalui skenario uji berlapis berikut (hasil tabel & grafik tersimpan di `outputs/tables/` dan `outputs/figures/`):

### Evaluasi Inti Pipeline (Tanpa Gerbang Zero-Shot)
1. **Closed-Set 5-Fold Grouped CV (`table_A_closed_set.csv`)** — Mengukur akurasi dan macro-F1 pada 60 spesies *known* dengan `StratifiedGroupKFold` berbasis `dup_group` (MD5 + pHash) agar gambar duplikat/kembar tidak bocor antara latih dan validasi.
2. **Open-Set *Pseudo-Unknown* 12 Class-Fold *Nested CV* (`table_B_*.csv`, `table_C*.csv`)** — Menahan ±18 kelas per fold sebagai *pseudo-unknown* (mencakup skenario berkerabat & tanpa kerabat), memisahkan sisa kelas menjadi `fit` dan `probe` (*anti-leakage*), lalu mengukur *leaf retention*, *mislabeling*, AUROC, FPR95, *Hierarchical Appropriateness* (HA), sebaran pendaratan (`tepat`, `salah_cabang`, `terlalu_umum`, `mislabel`, `ood`), dan spesifisitas tingkat taksonomi.
3. **Out-of-Domain Nyata — CIFAR-10 Kendaraan (`table_D_ood_sanity.csv`)** — Menguji penolakan `Non-Hewan` pada 400 foto non-hewan nyata (pesawat, mobil, kapal, truk) dengan verifikasi MD5 arsip CIFAR-10 resmi.
4. **Observasi Data Test Tanpa Label & *Sanity Probe* (`table_E_test_observation.csv`)** — Memantau distribusi level prediksi pada 2.323 gambar test tanpa label serta memverifikasi 200 gambar test *near-duplicate* train tetap mendarat di `leaf` (98,0%).
5. **Studi Ablasi A1–A4 (`ablation_summary.csv`)** — Membandingkan alternatif backbone *leaf* (A1), jumlah prototipe KMeans `k` (A2), backbone *rute* taksonomi (A3), dan target *retention* `0,80` / `0,85` / `0,90` (A4).
6. **Evaluasi Ground Truth 90 Kelas (`table_GT_*.csv`, Seksi 14)** — Pengujian akhir **tanpa *tuning* ulang** pada seluruh 2.323 gambar test yang dipetakan via MD5 ke dataset asal (60 kelas *known* + 30 kelas *unknown* nyata), dibandingkan langsung dengan metode baseline pohon *clustering* (`table_GT_old_vs_new.csv`).

### Analisis Lanjutan, Ketahanan & Aplikasi
7. **Uji OOD Beragam 5 Kategori (`table_ood_categories.csv`, `ood_rejection_by_category.png`)** — Mengevaluasi penolakan `Non-Hewan` pada 5 kategori non-hewan nyata: *Food, Human, Plant, Room And Street,* dan *Vehicle* (tanpa *tuning* pada data uji ini).
8. **Gerbang Hewan Zero-Shot CLIP (`table_clip_animal_gate_*.csv`, Seksi 15)** — Menguji gerbang *zero-shot* CLIP ViT-B/16 (`configs/animal_gate.json`) pada *split* 50/50 OOD terkelompok duplikat dengan ambang margin dipilih dari data latih hewan (≥99% lolos). Penolakan OOD meningkat dari `19,5 / 9,1 / 14,0 / 39,9 / 36,1%` menjadi **`99,5 / 60,8 / 96,1 / 97,9 / 68,2%`** untuk *Food / Human / Plant / Room And Street / Vehicle*, dengan catatan titik lemah masih di kategori *Human* dan *Vehicle*.
9. **Ketahanan Prediksi (*Robustness*, `robustness_report.csv`)** — Menguji gangguan *blur*, gelap, *crop*, dan rotasi pada `n = 200` sampel test dengan seed tetap untuk melaporkan persentase perubahan prediksi (`9,5%–19,5%`) dan perubahan level (`2,0%–13,0%`).
10. **Visualisasi Ruang Fitur UMAP & PCA (`umap_*.png`, `pca_*.png`, `known_vs_ood_*.png`)** — Proyeksi 2D ruang fitur *leaf* (`DINOv2`) dan *rute* (`CLIP`) beserta perbandingan *known vs OOD* (hanya untuk visualisasi, tidak digunakan dalam prediksi maupun artefak).
11. **Explainability SHAP (`shap_*.png`, `shap_timing.csv`)** — *Partition explainer* dengan *image blur masker* di `app/explain.py` yang menjelaskan skor kedekatan *leaf*, kemiripan cosine CLIP pada *sub-cluster*, serta jarak ke centroid *root* untuk level `root`/`Non-Hewan`.

---

## Struktur Repositori

```text
fp-dm-kel5/
├── .gitignore                        # Aturan file/folder yang dikecualikan dari Git
├── README.md                         # Dokumentasi proyek, instalasi & skenario uji
├── requirements.txt                  # Dependensi inti Python / PyTorch / ML
├── extract_features.py               # Ekstraktor fitur pretrained beku (resumable + cache)
├── notebook_hosr_executed.ipynb      # Notebook lengkap hasil eksekusi (Seksi 0–15)
├── src/                              # Modul inti metode & pipeline
│   ├── setup.py                      # Konfigurasi global, seed (42), utilitas JSON
│   ├── backbone_selection.py         # Evaluasi kandidat backbone (M1–M3) & ruang fitur
│   ├── taxonomy.py                   # Pohon taksonomi hewan & pemilihan backbone rute (M6)
│   ├── thresholds.py                 # Kalibrasi threshold leaf (k×γ), root & parameter rute
│   └── predict.py                    # Mesin inferensi hierarkis (build_runtime, predict_batch)
├── configs/                          # Konfigurasi taksonomi & gerbang hewan
│   ├── taxonomy.json                 # Taksonomi 60 spesies known (dipakai inferensi)
│   ├── gt_unknown_taxonomy.json      # Taksonomi 30 spesies unknown (khusus evaluasi GT)
│   └── animal_gate.json              # Prompt & ambang gerbang hewan zero-shot CLIP
├── app/                              # Web App lokal berbasis Gradio + SHAP
│   ├── README.md                     # Panduan khusus menjalankan web app
│   ├── requirements.txt              # Dependensi tambahan web app (gradio, shap, opencv)
│   ├── __init__.py                   # Inisialisasi paket app
│   ├── src_loader.py                 # Loader fungsi bantu dari src/ via AST
│   ├── animal_gate.py                # Skor CLIP zero-shot & logika gerbang hewan
│   ├── inference.py                  # Kelas HosrEngine (muat model sekali + predict_file)
│   ├── formatting.py                 # Pemformatan output teks & tabel hasil prediksi
│   ├── explain.py                    # Penjelasan visual SHAP (tombol Jelaskan terpisah)
│   └── main.py                       # Entry point UI Gradio (127.0.0.1:7860)
└── outputs/                          # Artefak model, hasil evaluasi, tabel & figur
    ├── FINAL_REPORT.md               # Ringkasan akhir metrik, evaluasi GT & analisis lanjutan
    ├── config.json                   # Konfigurasi final pipeline & daftar artefak
    ├── results_test.csv              # Hasil prediksi pada 2.323 gambar test tanpa label
    ├── summary_by_level.csv          # Ringkasan jumlah prediksi per level
    ├── artifacts/                    # Artefak siap pakai untuk inferensi & web app (7 berkas)
    ├── tables/                       # 29 tabel metrik, kalibrasi, ablasi & uji lanjutan
    └── figures/                      # 28 grafik EDA, dendrogram/taksonomi, UMAP, SHAP, dll.
```

---

## Ringkasan Seksi Notebook (`notebook_hosr_executed.ipynb`)

| Seksi | Fokus |
|---:|---|
| 0 | Setup, seed (`42`), konfigurasi path & utilitas JSON |
| 1 | Scan dataset, metadata & pemuatan taksonomi 60 spesies |
| 2 | EDA distribusi gambar & deteksi duplikat (MD5 + pHash) |
| 3 | Desain validasi anti-kebocoran: 5-fold grouped & 12 class-fold (*fit/probe/unknown*) |
| 4 | Validasi cache fitur multi-backbone (`order_hash`, norma L2) |
| 5 | Pemilihan backbone *leaf* (M1–M3) & ablasi tanpa PCA → `dinov2_vits14` |
| 6 | Pohon taksonomi 81 node & pemilihan backbone *rute* (M6) → `clip_vitb16` |
| 7 | Kalibrasi threshold *leaf* ($k \times \gamma$), *root*, dan parameter rute ($k, \alpha$) |
| 8 | Mesin inferensi hierarkis (`build_runtime`, `predict_batch`, `predict_image`) |
| 9 | Evaluasi komprehensif Tabel A–E (*proxy nested* & CIFAR-10 non-hewan) |
| 10 | Visualisasi distribusi jarak, level & contoh *scope widening* |
| 11 | Export `outputs/artifacts/`, `outputs/results_test.csv`, dan `outputs/config.json` |
| 12 | Studi ablasi A1–A4 |
| 13 | Diskusi, batasan & pembuatan `outputs/FINAL_REPORT.md` |
| 14 | Evaluasi akhir Ground Truth 90 kelas (60 *known* + 30 *unknown* nyata via MD5) |
| 15 | Analisis lanjutan: OOD 5 kategori, gerbang hewan zero-shot CLIP, *robustness*, UMAP/PCA & SHAP |

---

## Pembagian Kontribusi Tim (Kelompok 5)

| Bagian | Fokus | Berkas yang Dikelola |
|---|---|---|
| **1 — Lead / Setup** | Fondasi repo & dokumentasi | `.gitignore`, `requirements.txt`, `README.md`, `extract_features.py`, `src/setup.py` |
| **2 — Taksonomi & Threshold** | Inti metode & artefak model | `configs/taxonomy.json`, `configs/gt_unknown_taxonomy.json`, `src/taxonomy.py`, `src/thresholds.py`, `src/backbone_selection.py`, `outputs/artifacts/` |
| **3 — Prediksi & Gerbang Hewan** | Pipeline inferensi & *animal gate* | `src/predict.py`, `configs/animal_gate.json`, `app/__init__.py`, `app/animal_gate.py`, `app/inference.py`, `app/src_loader.py` |
| **4 — Web App & Explainability** | Aplikasi Gradio & SHAP | `app/main.py`, `app/formatting.py`, `app/explain.py`, `app/README.md`, `app/requirements.txt` |
| **5 — Evaluasi & Hasil** | Notebook eksekusi & seluruh output | `notebook_hosr_executed.ipynb`, `outputs/FINAL_REPORT.md`, `outputs/config.json`, `outputs/*.csv`, `outputs/tables/`, `outputs/figures/` |
