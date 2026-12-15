# HOSR — Hierarchical Open-Set Recognition pada Gambar Hewan (60 Kelas)

Final Project **Data Mining — Kelompok 5**.

Sistem pengenalan citra *open-set* secara hierarkis untuk **60 spesies hewan *known*** dengan prinsip ***Graceful Abstraction*** — alih-alih memaksa gambar spesies asing (*unknown*) menjadi spesies yang salah atau sekadar menolaknya sebagai `"Unknown"`, sistem mengabstraksikan prediksi secara bertingkat mengikuti pohon taksonomi biologi.

| Level Keluaran | Arti | Contoh |
|---|---|---|
| `leaf` | Spesies *known* spesifik (lolos *threshold* spesies) | `leopard`, `hippopotamus`, `squid` |
| `sub_cluster` | Kelompok taksonomi hasil *voting* tetangga terdekat | `Mamalia`, `Burung`, `Karnivora`, `Ungulata`, `Serangga` |
| `root` | Masih terdeteksi sebagai hewan, tetapi kelompok belum sepakat | `Hewan` |
| `out_of_domain` | Di luar domain hewan (melampaui batas *root* / ditolak gerbang) | `Non-Hewan` |

> **Cakupan Gerbang Hewan (*Animal Gate*):** Web app Gradio menerapkan gerbang hewan *zero-shot* CLIP `ViT-B-16/openai` (`configs/animal_gate.json`) secara **OR** dengan *pipeline* inti. Seluruh **Tabel A–E, evaluasi Ground Truth (Seksi 14), dan `outputs/results_test.csv`** dihitung **tanpa gerbang** agar hasil inti konsisten; evaluasi gerbang dilaporkan terpisah pada Seksi 15 notebook dan `outputs/tables/table_clip_animal_gate_*.csv`.

---

## Arsitektur & Alur Metode

Seluruh *backbone* bersifat **beku (*frozen*)** tanpa *training* ulang jaringan (**0 epoch *training***):

```text
Foto Uji (RGB, EXIF-corrected)
  │
  ▼  [1] Ekstraksi Fitur Leaf — DINOv2 ViT-S/14 beku (518×518, L2-norm, 384-dim)
  │
  ├──► Jarak ke 3 prototipe KMeans terdekat ≤ τ_kelas ?  ── Ya ──► LEAF (Nama Spesies)
  │
  ▼ Tidak
  │
  ├──► Jarak ke centroid semua hewan > τ_root (0,9932)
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

**Kalibrasi Parameter Inti (12 *Class-Fold* *Nested CV* pada Data Latih):**
- **Leaf (`dinov2_vits14`, tanpa PCA):** `k = 3` prototipe KMeans per kelas; `τ_kelas = mean + γ × std` jarak *out-of-fold* (`γ = 1,0`, meminimalkan *mislabeling* dengan syarat *leaf retention* ≥ `0,85`).
- **Root (`Non-Hewan`):** kuantil `0,99` jarak latih ke centroid seluruh kelas (`τ_root = 0,9932`).
- **Rute Taksonomi (`clip_vitb16`):** pohon biologi **81 node** (`configs/taxonomy.json`), `k = 5` tetangga terdekat, ambang konsensus `α = 0,8` (salah cabang ≤ `5%`).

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

**Perbandingan dengan *baseline* pohon Agglomerative Clustering (`outputs/baseline/`, 30 spesies *unknown* nyata GT):**
- Rute taksonomi meningkatkan ketepatan kelompok **73,9% → 78,6%** dan memangkas salah cabang **8,9% → 2,9%** (serta akurasi leaf *known* **80,5% → 86,5%**).

---

## Instalasi & Cara Menjalankan

### 1. Prasyarat & Instalasi Dependensi
Disarankan memakai Python **3.10–3.13** di dalam *virtual environment*. Instalasi bawaan berjalan di **CPU** (untuk akselerasi GPU, pasang `torch` dan `torchvision` sesuai versi CUDA dari [pytorch.org](https://pytorch.org)).

**Windows (PowerShell):**
```powershell
git clone https://github.com/Raihannhm/fp-dm-kel5.git
cd fp-dm-kel5

python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -r app\requirements.txt
```

**Linux / macOS:**
```bash
git clone https://github.com/Raihannhm/fp-dm-kel5.git
cd fp-dm-kel5

python -m venv .venv
.venv/bin/pip install -r requirements.txt -r app/requirements.txt
```

### 2. Menjalankan Web App Lokal (Gradio + SHAP)
Web app hanya membutuhkan artefak siap pakai di repositori (`outputs/artifacts/`, `configs/taxonomy.json`, `configs/animal_gate.json`) dan **tidak membutuhkan folder `data/` maupun cache fitur**.

```powershell
# Windows (PowerShell)
.\.venv\Scripts\python.exe app\main.py

# Linux / macOS
.venv/bin/python app/main.py
```

Buka alamat lokal yang tampil di terminal: **`http://127.0.0.1:7860`** (`share=False`).
- **Run pertama memerlukan koneksi internet** untuk mengunduh bobot pretrained `dinov2_vits14`, `clip_vitb16` (`timm`), dan `ViT-B-16/openai` (`open_clip`) ke cache lokal; run berikutnya dapat berjalan *offline*.
- Tombol **Klasifikasi** berjalan cepat tanpa SHAP (memakai Gerbang CLIP secara OR). Tombol **Jelaskan** menghitung *heatmap* **SHAP** (*partition explainer* + *blur masker*) secara *on-demand* dengan default `max_evals = 50` (di CPU, `max_evals = 100` rata-rata memakan `54,8` detik/gambar).

### 3. Ekstraksi Fitur Ulang & Tinjauan Notebook (Opsional)
Dataset gambar mentah (`data/`, `animals/`) tidak di-commit ke Git. Seluruh hasil eksekusi (Setup + Seksi 1–15) beserta tabel dan grafik sudah tersimpan utuh di **`notebook_hosr_executed.ipynb`**.

Jika ingin menjalankan ekstraksi fitur ulang secara lokal:
1. Siapkan `data/train/<kelas>/*.jpg` (2.598 gambar, 60 kelas) dan `data/test/*.jpg` (2.323 gambar) dari *Animal Image Dataset (90 Different Animals)* (Banerjee, 2022), serta `outputs/cache/meta.pkl` dari Seksi 1 notebook.
2. Jalankan `extract_features.py` (resumable & ter-cache di `outputs/cache/features/<backbone>/`):

```bash
python extract_features.py --backbone dinov2_vits14 --batch-size 32
python extract_features.py --backbone clip_vitb16 --batch-size 32
# Kandidat lain: resnet50, efficientnet_b0, bioclip, bioclip2, dinov2_vitb14
```

---

## Skenario Uji Coba & Evaluasi

Seluruh hasil skenario evaluasi tersimpan di `notebook_hosr_executed.ipynb`, `outputs/tables/`, dan `outputs/figures/`:

### Evaluasi Inti Pipeline (Tanpa Gerbang Zero-Shot)
1. **Closed-Set 5-Fold Grouped CV (`table_A_closed_set.csv`)** — Menguji akurasi & macro-F1 pada 60 spesies *known* dengan `StratifiedGroupKFold` berbasis `dup_group` (MD5 + pHash Hamming ≤ 6) agar gambar kembar tidak bocor antar fold.
2. **Open-Set *Pseudo-Unknown* 12 Class-Fold *Nested CV* (`table_B_*.csv`, `table_C*.csv`)** — Menahan ±18 kelas per fold sebagai *pseudo-unknown* (`fit` / `probe` / `unknown` *anti-leakage*), mengukur *leaf retention* (`85,3%`), *mislabeling* (`7,4%`), AUROC (`0,951`), FPR95 (`27,3%`), *Hierarchical Appropriateness* (`0,835`), sebaran pendaratan, dan spesifisitas tingkat taksonomi.
3. **Out-of-Domain Nyata — CIFAR-10 Kendaraan (`table_D_ood_sanity.csv`)** — Menguji penolakan `Non-Hewan` pada 400 foto non-hewan nyata (`airplane`, `automobile`, `ship`, `truck`) terverifikasi MD5 → **84,5%** ditolak.
4. **Observasi Test Tanpa Label & *Sanity Probe* (`table_E_test_observation.csv`)** — Memantau distribusi level pada 2.323 gambar test tanpa label serta memverifikasi 200 gambar test *near-duplicate* train tetap mendarat di `leaf` (**98,0%**).
5. **Studi Ablasi A1–A4 (`ablation_summary.csv`)** — Membandingkan 6 backbone *leaf* (A1), jumlah prototipe KMeans `k` (A2), backbone *rute* (A3), dan target *retention* `0,80 / 0,85 / 0,90` (A4).
6. **Evaluasi Ground Truth 90 Kelas (`table_GT_*.csv`, Seksi 14)** — Pengujian akhir **tanpa *tuning* ulang** lewat pemetaan MD5 ke 2.323/2.323 gambar GT (60 *known* + 30 *unknown* nyata, tervalidasi 30/30 terhadap GBIF di `gt_taxonomy_gbif_check.csv`) dibandingkan dengan *baseline* pohon clustering (`outputs/baseline/`).

### Analisis Lanjutan, Ketahanan & Aplikasi (Seksi 15)
7. **Uji OOD Nyata 5 Kategori (`table_ood_categories.csv`, `ood_rejection_by_category.png`)** — Menguji penolakan `Non-Hewan` *pipeline* inti (tanpa gerbang) pada **2.189 foto OOD nyata** (*Food, Human, Plant, Room And Street, Vehicle*) → **25,2%** ditolak (tertinggi *Room And Street* `41,8%`, tersulit *Human* `9,9%` dan *Plant* `13,9%`).
8. **Gerbang Hewan Zero-Shot CLIP (`table_clip_animal_gate_*.csv`)** — Split 50/50 OOD terkelompok duplikat (`1.089` kalibrasi / `1.100` uji) dengan ambang margin `-0,0251` (≥99% hewan train lolos). Penolakan OOD uji melonjak dari `24,6%` menjadi **`82,4%`** (*Food* `99,5%`, *Human* `60,8%`, *Plant* `96,1%`, *Room And Street* `97,9%`, *Vehicle* `68,2%`), dengan tambahan *false reject* pada hewan GT hanya `+1,81` poin (`1,29% → 3,10%`).
9. **Ketahanan Prediksi (*Robustness*, `robustness_report.csv`)** — Menguji 4 gangguan deterministik (`gelap`, `crop`, `blur`, `rotasi`) pada `n = 200` gambar uji (`seed = 42`): prediksi berubah `9,5%–19,5%`, perubahan level hanya `2,0%–13,0%`.
10. **Visualisasi Ruang Fitur PCA & UMAP 2D (`pca_*.png`, `umap_*.png`, `known_vs_ood_*.png`)** — Diagnostik geometri ruang *leaf* (`DINOv2`), *rute* (`CLIP`), serta *Known vs OOD 5 Kategori* (hanya untuk visualisasi; PCA & UMAP tidak dipakai untuk prediksi).
11. **Explainability SHAP (`shap_*.png`, `shap_timing.csv`)** — *Partition explainer* + *image masker blur* per level prediksi pada antarmuka Gradio (`app/explain.py`).

---

## Struktur Repositori

```text
fp-dm-kel5/
├── .gitignore                        # Pengecualian .venv, data/, animals/, cache & log lokal
├── README.md                         # Dokumentasi proyek, instalasi, hasil & pembagian kerja
├── requirements.txt                  # Dependensi inti Python / PyTorch / ML / SHAP
├── extract_features.py               # Ekstraktor fitur pretrained beku (resumable + cache)
├── notebook_hosr_executed.ipynb      # Notebook lengkap hasil eksekusi (Seksi 0–15)
├── configs/                          # Konfigurasi taksonomi & gerbang hewan
│   ├── taxonomy.json                 # Taksonomi 60 spesies known (dipakai inferensi)
│   ├── gt_unknown_taxonomy.json      # Taksonomi 30 spesies unknown (khusus Seksi 14)
│   └── animal_gate.json              # Prompt & ambang gerbang hewan zero-shot CLIP
├── src/                              # Paket inti metode & mesin inferensi (4 berkas)
│   ├── __init__.py                   # Inisialisasi paket src
│   ├── taxonomy.py                   # Pembentukan pohon taksonomi 81 node & voting rute CLIP
│   ├── thresholds.py                 # Jarak multi-prototipe KMeans, keputusan leaf & centroid root
│   └── predict.py                    # Runtime & predict_batch (leaf / sub_cluster / root / OOD)
├── app/                              # Web App lokal berbasis Gradio + SHAP (9 berkas)
│   ├── README.md                     # Panduan khusus menjalankan web app
│   ├── requirements.txt              # Dependensi tambahan web app (gradio, shap, opencv)
│   ├── __init__.py                   # Inisialisasi paket app
│   ├── animal_gate.py                # Skor zero-shot CLIP & penerapan gerbang (OR)
│   ├── inference.py                  # HosrEngine (muat model sekali + predict_file)
│   ├── formatting.py                 # Pemformatan label, jalur & rincian jarak hasil prediksi
│   ├── explain.py                    # ShapExplainer untuk tombol Jelaskan (SHAP on-demand)
│   ├── main.py                       # Entry point UI Gradio (127.0.0.1:7860)
│   └── src_loader.py                 # Utilitas loader fungsi bantu AST dari src/
└── outputs/                          # Artefak, baseline, tabel evaluasi & visualisasi
    ├── FINAL_REPORT.md               # Ringkasan akhir metrik, evaluasi GT & Seksi 15
    ├── config.json                   # Konfigurasi final pipeline & indeks artefak
    ├── results_test.csv              # Prediksi pipeline pada 2.323 gambar test tanpa label
    ├── summary_by_level.csv          # Ringkasan distribusi level prediksi
    ├── artifacts/                    # 7 berkas artefak ringan (~0,55 MB) untuk inferensi
    ├── baseline/                     # 3 berkas pembanding metode awal (pohon clustering)
    ├── tables/                       # 29 berkas tabel metrik, kalibrasi, ablasi, GT, OOD & SHAP
    └── figures/                      # 28 berkas grafik EDA, taksonomi, PCA/UMAP & SHAP
```

---

## Ringkasan Seksi Notebook (`notebook_hosr_executed.ipynb`)

Seluruh 15 seksi (`Seksi 1`–`15`, diawali sel setup global) telah dieksekusi di `notebook_hosr_executed.ipynb`:

| Bagian | Fokus |
|---:|---|
| **Setup** | Import global, seed (`42`), konfigurasi path & utilitas tampilan awal |
| 1 | Scan dataset, metadata & pemuatan taksonomi 60 spesies (`configs/taxonomy.json`) |
| 2 | EDA distribusi gambar & deteksi duplikat (`MD5` + `pHash`) |
| 3 | Desain validasi anti-kebocoran: 5-fold grouped & 12 class-fold (`fit/probe/unknown`) |
| 4 | Validasi cache fitur multi-backbone (`order_hash`, norma L2) |
| 5 | Pemilihan backbone *leaf* (M1–M3) tanpa PCA → `dinov2_vits14` |
| 6 | Pohon taksonomi 81 node & pemilihan backbone *rute* (M6) → `clip_vitb16` |
| 7 | Kalibrasi threshold *leaf* (`k × γ`), *root*, dan parameter rute (`k, α`) |
| 8 | Mesin inferensi hierarkis (`build_runtime`, `predict_batch`, `predict_image`) |
| 9 | Evaluasi Tabel A–E (*proxy nested* & CIFAR-10 non-hewan) |
| 10 | Visualisasi distribusi jarak, level & contoh *scope widening* |
| 11 | Export `outputs/artifacts/`, `outputs/results_test.csv`, dan `outputs/config.json` |
| 12 | Studi ablasi A1–A4 |
| 13 | Diskusi, batasan & pembuatan `outputs/FINAL_REPORT.md` |
| 14 | Evaluasi akhir Ground Truth 90 kelas (60 *known* + 30 *unknown* nyata via MD5) |
| 15 | Analisis tambahan: Gerbang CLIP, OOD 5 kategori, UMAP/PCA 2D, SHAP & Robustness |

---

## Pembagian Kontribusi Tim (Kelompok 5)

| Bagian | Fokus | Berkas yang Dikelola | Ketergantungan |
|---|---|---|---|
| **1 — Setup dan EDA (Seksi 1–3)** | Fondasi repo, taksonomi & hasil EDA | `.gitignore`, `README.md`, `requirements.txt`, `configs/taxonomy.json`, `outputs/tables/taxonomy.csv`, gambar `eda_class_distribution`, `eda_train_test_stats`, `eda_duplicate_groups`, `eda_class_folds` | Tidak ada (fondasi repo) |
| **2 — Preprocess dan Backbone (Seksi 4–5)** | Ekstraksi fitur, pemilihan backbone & diagnostik PCA/UMAP | `extract_features.py`, `outputs/artifacts/{leaf_space.json, route_space.json}`, tabel `backbone_comparison.csv` & `route_backbone_comparison.csv`, gambar `backbone_comparison`, `{pca,umap}_leaf_dinov2_vits14`, `{pca,umap}_route_clip_vitb16` | Taksonomi dari Bagian 1 |
| **3 — Inti Metode dan Prediksi (Seksi 6–8, 10–11)** | Kode inti `src/`, kalibrasi threshold & hasil prediksi | Seluruh `src/` (4 berkas), `outputs/config.json`, `outputs/artifacts/{class_prototype_bank.npy, class_prototypes.npy, route_prototypes.npy, taxonomy_tree.json, thresholds.json}`, tabel kalibrasi & ablasi, `outputs/{results_test,summary_by_level}.csv`, gambar taksonomi, kalibrasi, distribusi & contoh *scope widening* | Bagian 1 dan 2 (`src/` memakai taksonomi & ruang fitur) |
| **4 & 5 — Evaluasi Lanjutan, Ground Truth, Web App & Notebook (Seksi 9, 12–15 + `app/`)** | Evaluasi A–E, GT 90 kelas, OOD 5 kategori, Gerbang CLIP, Web App Gradio+SHAP & notebook akhir | Sisa `configs/` (`animal_gate.json`, `gt_unknown_taxonomy.json`), `outputs/FINAL_REPORT.md`, `outputs/baseline/`, sisa tabel & figur (OOD, GT, *robustness*, SHAP), `app/`, serta `notebook_hosr_executed.ipynb` | Bagian 1–3 (`src/` & artefak) |
