# Hierarchical Open-Set Recognition pada Dataset Gambar Hewan

Proyek Final Data Mining untuk melakukan pengenalan citra secara *open-set* dengan pendekatan **Graceful Abstraction** menggunakan **Agglomerative Clustering** dan **Adaptive Scope Widening** di atas fitur *pretrained backbone* beku (*frozen*), tanpa melatih ulang jaringan.

Alih-alih memaksa gambar *unknown class* masuk ke spesies *known* yang salah atau sekadar menolaknya sebagai `"Unknown"`, sistem melakukan abstraksi bertingkat secara *bottom-up* ke tiga jenis keluaran:
1. **Leaf** — Kelas spesifik (*known class*, misal: `zebra`, `gorilla`).
2. **Sub-cluster** — Klaster taksonomi/visual yang lebih umum untuk *unknown class* yang masih berkerabat (misal: kelompok unggas, serangga, mamalia laut).
3. **Out-of-Domain (OOD)** — Objek di luar domain hewan (misal: benda non-hewan).

---

## Tim & Pembagian Skenario Teknis (5 Orang)

Dokumen ini berfokus **murni pada pembagian kerja teknis & eksperimental** (tanpa tugas penyusunan PPT/presentasi).

| Skenario | Modul / Fokus Utama | Rekomendasi PIC (Sesuai Daftar Kelompok) | Output Utama |
| :--- | :--- | :--- | :--- |
| **Skenario 1** | Data Curation, Deduplication & Open-Set Split Pipeline | **Daffa** (`5054251022`) | Manifest bersih (`train`/`val_known`/`val_unknown`/`test`/`ood`) + transformasi `resize+pad 224×224` |
| **Skenario 2** | Frozen Feature Extraction, Backbone Benchmark & PCA Whitening | **Farid** (`5054251042`) | Ekstraktor fitur (`ResNet18`, `EfficientNet-B0`, opsi `BioCLIP`) + L2 Norm + PCA-256 Whitening & cache embedding |
| **Skenario 3** | Class Prototypes & Agglomerative Hierarchy Builder | **Vincent** (`5054251016`) | Konstruksi prototipe kelas, pohon hierarki klaster, evaluasi koherensi taksonomi & fungsi jarak pohon |
| **Skenario 4** | Adaptive Quantile Threshold & Bottom-Up Scope Widening | **Barus** (`5054251014`) | Kalibrasi threshold per node, mesin inferensi *bottom-up* (`Leaf` / `Sub-cluster` / `OOD`), analisis sensitivitas |
| **Skenario 5** | Evaluation Suite, OOD/Ablation Benchmark & Model Export | **Raihan** (`5054251030`) | Skrip metrik lengkap (`Acc`, `F1`, `AUROC`, `FPR95`, `Mislabel`, `HA`, `LRR`), ablation study, & paket export inferensi |

> **Catatan:** Penugasan nama PIC di atas dapat disesuaikan kembali berdasarkan kesepakatan internal kelompok; batasan kontrak data antar-skenario tetap sama.

---

## Ringkasan Dataset & Temuan EDA

- **Sumber Asal:** Banerjee, S. (2022), *Animal Image Dataset (90 different animals)*, yang telah difilter menjadi split *labeled* dan *unlabeled*.
- **Distribusi Data:**
  - **Training (Labeled):** `2.598` gambar, `60` kelas (`min = 24` gambar/kelas, `max = 59` gambar/kelas, rasio ketimpangan $\approx 2{,}46$).
  - **Testing (Unlabeled):** `2.323` gambar (berisi campuran kelas *known* maupun kelas dari 30 hewan lain yang tidak ada di *training*).
- **Temuan Kualitas & Duplikasi Data:**
  - `0` *missing value*; gambar rusak dilewati saat pemindaian.
  - **Exact duplicate (MD5):** `1` file identik.
  - **Near-duplicate (pHash):** `337` grup gambar mirip dari `2.261` grup pada data *training*.
  - **Cross-split near-duplicate:** `201` gambar *testing* sangat mirip dengan gambar di *training* (perlu dipisahkan flag-nya agar pengujian bebas *data leakage*).

---

## Alur Pipeline Sistem

```text
Gambar Asli
  │
  ▼  [Skenario 1] Validasi RGB -> Resize + Letterbox Padding (224×224) -> Normalisasi ImageNet
  │
  ▼  [Skenario 2] Frozen Backbone (ResNet18 / EfficientNet-B0 / BioCLIP) -> L2 Norm -> PCA-256 Whitening
  │
  ▼  [Skenario 3] 1 Prototipe per Kelas Known -> Agglomerative Clustering -> Pohon Hierarki Kelas
  │
  ▼  [Skenario 4] Kalibrasi Adaptive Quantile Threshold per Node -> Bottom-Up Scope Widening
  │
  ├──► Leaf (Known Class)
  ├──► Sub-cluster (Unknown In-Domain)
  └──► Out-of-Domain (Non-Hewan / Asing)
  │
  ▼  [Skenario 5] Evaluasi Metrik + Ablation Study + Inferensi Unlabeled (2.323) + Export Model
```

---

## Rincian Pembagian Kerja per Skenario Teknis

### Skenario 1 — Data Curation, Deduplication & Open-Set Split Pipeline
**Tujuan:** Menyediakan dataset yang bersih, bebas *leakage*, terstandarisasi ukurannya, serta memiliki skema validasi *known* vs *unknown* vs *out-of-domain* untuk melatih dan menguji tahap berikutnya.

- **Lingkup Tugas Teknis:**
  1. Finalisasi skrip pemindaian citra rusak (*corrupted image filtering*) dan konversi seluruh gambar ke format `RGB`.
  2. Terapkan **MD5** (hapus 1 *exact duplicate*) dan **pHash** untuk menandai:
     - duplikat internal di *training* (menghindari bias bobot prototipe), dan
     - **201 *cross-split near-duplicate*** (buat flag `is_near_dup_train` pada split *test/unlabeled* agar bisa diuji terpisah).
  3. Implementasikan fungsi preprocessing deterministik: **Resize + Letterbox Padding** ke `224 × 224` (menjaga *aspect ratio*) + normalisasi statistik ImageNet.
  4. Rancang skema **Open-Set Validation Split** dari 60 kelas *labeled* (misal: `45` kelas sebagai *Simulated Known* dan `15` kelas sebagai *Simulated Unknown* dengan skenario beberapa *random seed* / *fold* untuk kalibrasi threshold), plus siapkan sampel kecil dataset **Out-of-Domain (OOD)** non-hewan (misal objek rumah tangga/kendaraan dari dataset publik).
- **Output / Kontrak Data ke Tim:**
  - `manifest.parquet` / `manifest.csv` berisi kolom: `image_id`, `file_path`, `split` (`train_known`, `val_known`, `val_unknown`, `test_unlabeled`, `ood`), `label`, `phash_group`, `is_cross_split_dup`.
  - Modul `preprocessing.py` (fungsi/transform `preprocess_image(path) -> Tensor[3, 224, 224]`).
- **Kriteria Selesai (DoD):** Seluruh gambar terbaca tanpa error, 0 duplikat identik tersisa di train, flag 201 *cross-split near-duplicate* tercatat, dan manifest split reproducible (memakai fixed seed).

---

### Skenario 2 — Frozen Feature Extraction, Backbone Benchmark & PCA Whitening
**Tujuan:** Mengekstrak representasi fitur berdimensi ringkas (`256` dimensi) dari *pretrained backbone* beku (*frozen*) dan memilih kombinasi *backbone* + reduksi dimensi terbaik.

- **Lingkup Tugas Teknis:**
  1. Bangun *feature extractor* tanpa *fine-tuning* (`eval()` + `torch.no_grad()`) untuk minimal kandidat utama:
     - **ResNet18**
     - **EfficientNet-B0**
     - *(Opsional/Kandidat Tinjauan Pustaka)* **BioCLIP** (`ViT-B/16`) atau **DINOv2** sebagai pembanding fitur semantik biologi.
  2. Terapkan **L2 Normalization** sebelum (dan sesudah, sesuai pengujian) **PCA-256 Whitening**.
  3. **Aturan Anti-Leakage:** `PCA(n_components=256, whiten=True)` wajib di-`fit` **hanya pada fitur `train_known`**, lalu di-`transform` ke `val_known`, `val_unknown`, `test_unlabeled`, dan `ood`.
  4. Lakukan eksperimen perbandingan representasi: *raw normalized features* vs *PCA-128* vs *PCA-256* (dengan dan tanpa *whitening*), cek *explained variance ratio* dan separabilitas awal antar-kelas (misal Silhouette Score / *intra-vs-inter class cosine distance*).
- **Output / Kontrak Data ke Tim:**
  - Cache embedding `.npz` / `.npy` per backbone (`features_train.npy`, `features_val.npy`, `features_test.npy`, `features_ood.npy`) sejajar dengan urutan `manifest.csv`.
  - Objek `pca_model.joblib` yang sudah ter-fit + modul `feature_extractor.py`.
- **Kriteria Selesai (DoD):** Embedding berdimensi `(N, 256)` tervalidasi bebas `NaN/Inf`, tersimpan rapi, dan perbandingan performa antar-backbone terdokumentasi secara kuantitatif.

---

### Skenario 3 — Class Prototypes & Agglomerative Hierarchy Builder
**Tujuan:** Membangun pohon hierarki kelas secara *data-driven* dari fitur beku menggunakan prototipe kelas dan Agglomerative Clustering.

- **Lingkup Tugas Teknis:**
  1. Hitung **1 prototipe per kelas *known*** (mean/centroid dari embedding `train_known` milik masing-masing kelas, diikuti L2-normalization jika menggunakan jarak kosinus/euklidian ternormalisasi).
  2. Jalankan **Agglomerative Clustering** di atas matriks prototipe kelas (`K = 60` atau `45` pada skenario validasi) dengan menguji variasi:
     - *Linkage:* `ward`, `complete`, `average`
     - *Metric:* `euclidean`, `cosine`
  3. Bangun struktur data pohon hierarki (`HierarchyTree` / `Node` berformat JSON & Python object) yang menyimpan:
     - `node_id`, `parent_id`, `children_ids`, `is_leaf`, `depth`
     - `member_classes` (himpunan kelas daun di bawah node tersebut)
     - `node_prototype` (centroid gabungan anggota subtree) dan statistik jarak intra-subtree
     - `merge_distance` (ketinggian pada dendrogram)
  4. Sediakan utilitas **penamaan/label semantik sub-cluster** (inspeksi anggota klaster apakah mengelompok secara bermakna, misal unggas, serangga, mamalia, hewan laut) serta fungsi perhitungan **jarak pohon $d(y, \hat{y})$** dan **$d_{\max}$** untuk kebutuhan metrik **Hierarchical Accuracy (`HA`)**.
- **Output / Kontrak Data ke Tim:**
  - Modul `hierarchy.py` (pembangunan pohon, traversal *bottom-up*, perhitungan jarak pohon).
  - File `hierarchy_tree.json` & visualisasi dendrogram awal.
- **Kriteria Selesai (DoD):** Struktur pohon valid (terhubung penuh hingga 1 root), mendukung traversal dari *leaf* ke *root*, dan hasil clustering antar-linkage/metric sudah dibandingkan secara koherensi klaster.

---

### Skenario 4 — Adaptive Quantile Threshold & Bottom-Up Scope Widening Engine
**Tujuan:** Merancang inti mekanisme keputusan *Open-Set* yang mampu menyeimbangkan presisi di level *leaf* dan *graceful abstraction* ke *sub-cluster* atau *out-of-domain*.

- **Lingkup Tugas Teknis:**
  1. **Kalibrasi Adaptive Threshold per Node:**
     - Untuk setiap *leaf node* dan *internal/sub-cluster node*, hitung distribusi jarak sampel validasi/out-of-fold milik anggota node tersebut terhadap `node_prototype` (atau jarak terdekat ke salah satu *child*/anggota).
     - Tentukan threshold penerimaan $\tau_{\text{node}}$ berbasis **kuantil** (misal uji rentang kuantil $q \in \{0.85, 0.90, 0.95, 0.975, 0.99\}$) sehingga setiap kelompok memiliki batas adaptif sesuai kepadatan/varians klasternya.
  2. **Implementasi Mesin Inferensi Bottom-Up Scope Widening:**
     - Langkah 1: Cari *leaf node* dengan jarak terkecil ke fitur gambar uji $x$.
     - Langkah 2: Jika $d(x, \text{leaf}) \le \tau_{\text{leaf}}$, kembalikan prediksi **`Leaf` (kelas spesifik)**.
     - Langkah 3: Jika ditolak, naik ke `parent` (*sub-cluster*) secara *bottom-up* dan cek $d(x, \text{parent}) \le \tau_{\text{parent}}$. Ulangi hingga menemukan node yang memenuhi threshold $\rightarrow$ kembalikan **`Sub-cluster` + daftar kelas/label semantiknya**.
     - Langkah 4: Jika sampai `root` tetap melewati batas threshold $\rightarrow$ kembalikan **`Out-of-Domain`**.
  3. Eksperimen **kalibrasi kuantil & aturan keputusan** (misal membandingkan jarak ke centroid subtree vs *min-distance* ke leaf di dalam subtree, serta menjaga agar sampel *known* tidak terlalu sering naik ke sub-cluster).
- **Output / Kontrak Data ke Tim:**
  - Modul `scope_widening.py` berisi kelas `HierarchicalOSRPredictor` (`fit_thresholds(...)`, `predict_single(feat)`, `predict_batch(feats)`).
  - Hasil kalibrasi `thresholds.json` & kurva trade-off kuantil terhadap akurasi leaf vs penolakan unknown.
- **Kriteria Selesai (DoD):** Fungsi inferensi deterministic, mampu mengembalikan struktur keluaran lengkap (`pred_type`: `leaf`/`subcluster`/`ood`, `pred_node`, `confidence/distance`, `path_traversed`), dan teruji lewat unit test pada kasus batas.

---

### Skenario 5 — Evaluation Suite, Open-Set/OOD Benchmarking & Model Export
**Tujuan:** Mengevaluasi seluruh performa sistem menggunakan metrik resmi proyek, melakukan *ablation study*, menguji data *unlabeled*, serta membungkus model siap pakai.

- **Lingkup Tugas Teknis:**
  1. Implementasikan seluruh **7 metrik evaluasi** (sesuai Slide 14):
     - **Klasifikasi Kelas:** `Accuracy`, `F1 Score` (macro & weighted)
     - **Deteksi Unknown:** `AUROC`, `FPR95` ($\frac{FP}{FP+TN} \times 100\%$ saat $TPR = 95\%$), `Mislabeling Rate`
     - **Kualitas & Prediksi Hierarki:**
       - `HA` (Hierarchical Accuracy): $1 - \frac{d(y, \hat{y})}{d_{\max}}$
       - `LRR` (Leaf Retention Rate): persentase node/sampel daun yang dipertahankan dengan benar
  2. Jalankan **Ablation & Stress-Test Scenarios**:
     - Baseline *Flat Classifier / Flat Threshold* vs *Agglomerative + Adaptive Scope Widening*.
     - Dampak **PCA-256 Whitening** vs fitur tanpa PCA/whitening.
     - Perbandingan performa pada data uji **bersih vs yang mengandung 201 *cross-split near-duplicate*** (mengukur dampak *leakage*).
     - Uji inferensi pada **2.323 data *unlabeled*** dan sampel **Out-of-Domain** (melihat distribusi proporsi `Leaf` vs `Sub-cluster` vs `OOD` serta *error analysis* contoh gambar yang salah klasifikasi).
  3. Buat visualisasi teknis hasil eksperimen (dendrogram hierarki dengan label klaster, kurva ROC, kurva *trade-off* `LRR` vs `Mislabeling Rate`, *confusion/error gallery*) dan **export pipeline inferensi terpadu** (`.joblib` / `.json` + skrip `predict.py` end-to-end dari path gambar ke prediksi).
- **Output / Kontrak Data ke Tim:**
  - Modul `evaluate.py` + `benchmark_results.csv` / laporan angka eksperimen.
  - Artefak model ter-export di `artifacts/` + skrip inferensi `predict.py`.
- **Kriteria Selesai (DoD):** Seluruh metrik terhitung otomatis pada skenario validasi & test, hasil *ablation* lengkap terdokumentasi, dan model hasil export dapat memprediksi gambar baru dalam 1 pemanggilan fungsi.

---

## Strategi Kerja Paralel (Agar Tidak Saling Menunggu)

Agar ke-5 orang dapat mulai coding di hari pertama tanpa menunggu Skenario 1 & 2 selesai penuh:

1. **Hari 1 (Kontrak & Stub):**
   - **Skenario 1 & 2** merilis *sample subset* mini (misal 5 kelas × 10 gambar) atau *dummy embedding* `(N, 256)` L2-normalized beserta format `manifest.csv` baku.
   - **Skenario 3, 4, dan 5** langsung membangun `hierarchy.py`, `scope_widening.py`, dan `evaluate.py` menggunakan kontrak tersebut + unit test.
2. **Integrasi Bertahap:**
   - Begitu Skenario 1 merilis `manifest.csv` final (dengan split *known/unknown/OOD* & flag duplikat), Skenario 2 menjalankan ekstraksi penuh untuk semua kandidat backbone.
   - Skenario 3–5 langsung mengganti input dari *dummy* ke embedding asli tanpa mengubah antarmuka kode.

---

## Struktur Direktori Proyek yang Direkomendasikan

*(Rancangan struktur kode yang dapat digunakan bersama saat implementasi Fase 1–5 dimulai)*

```text
Final Project DM/
├── README.md
├── Zebra (1).pdf                  # Dokumen rancangan & EDA awal
├── configs/
│   └── config.yaml                # Path dataset, seed, backbone, quantile grid
├── data/                          # Manifest split & metadata (bukan raw image jika besar)
│   └── manifest.csv
├── embeddings/                    # Cache fitur 256-dim per backbone (.npy / .npz)
├── artifacts/                     # Model tersimpan (pca.joblib, tree.json, thresholds.json)
├── src/
│   ├── preprocessing.py           # Skenario 1: validasi, dedup MD5/pHash, resize+pad, split
│   ├── feature_extractor.py       # Skenario 2: frozen backbone, L2 norm, PCA-256 whitening
│   ├── hierarchy.py               # Skenario 3: class prototypes & Agglomerative Clustering
│   ├── scope_widening.py          # Skenario 4: quantile threshold & bottom-up inference
│   ├── evaluate.py                # Skenario 5: 7 metrik, ablation study, plotting
│   └── predict.py                 # Skenario 5: skrip inferensi end-to-end hasil export
└── notebooks/                     # Eksperimen eksploratif & analisis error per skenario
```

---

## Peta Keterkaitan dengan Roadmap Proyek (Slide 15)

| Fase di Slide 15 | Status Awal | Ditangani Oleh |
| :--- | :--- | :--- |
| **Fase 1:** Setup, EDA, deteksi duplikasi, preprocessing | Selesai sebagian | **Skenario 1** (finalisasi & split open-set) |
| **Fase 2:** Ekstraksi fitur, pemilihan backbone, dan PCA | Berikutnya | **Skenario 2** |
| **Fase 3:** Agglomerative Clustering dan pembentukan hierarki kelas | Belum | **Skenario 3** |
| **Fase 4:** Adaptive Threshold dan implementasi Scope Widening | Belum | **Skenario 4** |
| **Fase 5:** Evaluasi, visualisasi, analisis hasil, dan export model | Belum | **Skenario 5** |
