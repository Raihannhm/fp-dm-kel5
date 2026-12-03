# Pembagian Tugas Teknis Proyek (5 Orang)

## Apakah bisa dikerjakan paralel?

**Bisa.** Kelima orang dapat mulai mengerjakan bagiannya secara bersamaan, asalkan sejak awal menyepakati format input-output (kontrak data) dan menggunakan data dummy/stub untuk bagian yang belum selesai.

Yang perlu dibedakan:
- **Pengerjaan:** bisa paralel sejak hari pertama.
- **Integrasi dan pengujian end-to-end:** tetap membutuhkan hasil modul lain, tetapi dilakukan setelah modul masing-masing siap.
- Jadi, tidak perlu menunggu satu orang menyelesaikan seluruh pekerjaannya baru orang berikutnya mulai.

## Pembagian PIC

| PIC | Tanggung jawab utama | Output utama |
|---|---|---|
| **P1** | Data Curation, Deduplication & Open-Set Split | `manifest.csv/parquet`, `preprocessing.py`, data split dan flag duplikasi |
| **P2** | Frozen Feature Extraction, Backbone Benchmark & PCA Whitening | Ekstraktor fitur, embedding cache, konfigurasi backbone dan PCA terpilih |
| **P3** | Class Prototypes & Agglomerative Hierarchy Builder | Prototipe kelas, pohon hierarki, fungsi jarak pohon dan evaluasi koherensi |
| **P4** | Adaptive Quantile Threshold & Bottom-Up Scope Widening | Threshold per node, mesin prediksi `Leaf` / `Sub-cluster` / `OOD`, analisis sensitivitas |
| **P5** | Deployment & Pengembangan Aplikasi | Aplikasi yang menghubungkan preprocessing, model, hasil prediksi, dan visualisasi |

**Catatan pembagian:** tugas evaluasi tidak dijadikan satu pekerjaan besar yang menunggu di akhir. Setiap PIC mengevaluasi modul yang menjadi tanggung jawabnya. P5 difokuskan pada aplikasi dan deployment agar beban pengembangan aplikasi tidak bercampur dengan eksperimen model.

## Detail pekerjaan dan batas tanggung jawab

### P1 — Data Curation, Deduplication & Open-Set Split

**Pekerjaan:**
1. Memindai gambar rusak dan memastikan gambar yang digunakan dapat dibaca.
2. Mengonversi gambar ke RGB.
3. Menghapus exact duplicate menggunakan MD5.
4. Menggunakan pHash untuk mendeteksi near-duplicate, termasuk menandai cross-split near-duplicate agar dapat dianalisis terpisah.
5. Membuat preprocessing deterministik: resize dan letterbox padding ke `224 × 224`, menjaga aspect ratio.
6. Menyiapkan skema split `train_known`, `val_known`, `val_unknown`, `test_unlabeled`, dan `ood`, dengan seed yang tetap.
7. Menyediakan manifest dataset.

**Output:**
- `manifest.csv` atau `manifest.parquet`
- `preprocessing.py` dengan fungsi `preprocess_image(path)`
- Catatan jumlah gambar valid, duplikat, dan distribusi split

**Evaluasi oleh P1:** validitas manifest, keberhasilan pembacaan gambar, duplikasi, konsistensi split, dan reproducibility.

**Agar bisa mulai paralel:** tetapkan struktur folder dan kolom manifest sejak awal. P1 dapat memberikan manifest sementara berisi sampel kecil agar P2 dan P5 mulai mengembangkan modulnya.

### P2 — Frozen Feature Extraction, Backbone Benchmark & PCA Whitening

**Pekerjaan:**
1. Membuat feature extractor dengan backbone beku (`eval()` dan `torch.no_grad()`), minimal ResNet18 dan EfficientNet-B0. BioCLIP atau DINOv2 dapat menjadi kandidat tambahan jika sumber daya memungkinkan.
2. Mengekstrak fitur untuk setiap split.
3. Menerapkan L2 normalization sesuai konfigurasi eksperimen.
4. Menguji PCA hingga 256 dimensi dengan dan tanpa whitening.
5. Memastikan PCA hanya di-fit pada fitur `train_known`, kemudian digunakan untuk transform split lainnya.
6. Membandingkan hasil backbone dan konfigurasi fitur.
7. Menyimpan embedding agar tidak perlu ekstraksi ulang.

**Output:**
- Modul ekstraksi fitur
- Embedding cache per split
- Objek/config PCA yang sudah di-fit pada `train_known`
- Ringkasan perbandingan backbone dan konfigurasi fitur

**Evaluasi oleh P2:** keberhasilan ekstraksi, konsistensi dimensi dan normalisasi, kepatuhan anti-leakage PCA, serta hasil benchmark fitur.

**Agar bisa mulai paralel:** P2 dapat memakai sampel gambar sementara atau tensor dummy dengan bentuk output embedding yang sudah disepakati. Tidak perlu menunggu seluruh proses kurasi P1 selesai.

### P3 — Class Prototypes & Agglomerative Hierarchy Builder

**Pekerjaan:**
1. Menghitung centroid/prototipe untuk setiap kelas dari embedding `train_known`.
2. Membangun hierarki menggunakan Agglomerative Clustering.
3. Menguji konfigurasi linkage dan distance metric yang ditetapkan dalam eksperimen.
4. Menyimpan struktur pohon hierarki ke format yang dapat dibaca P4 dan P5.
5. Menyediakan fungsi jarak antarnode/antarkelas pada pohon.
6. Mengevaluasi koherensi hierarki dan konsistensi pengelompokan.

**Output:**
- Modul pembentukan prototipe dan hierarki
- File pohon hierarki, misalnya `hierarchy.json`
- Fungsi untuk mengambil parent, child, dan jarak pada pohon
- Ringkasan evaluasi koherensi

**Evaluasi oleh P3:** struktur pohon valid, setiap kelas terpetakan, fungsi traversal/jarak berjalan, dan koherensi hierarki.

**Agar bisa mulai paralel:** P3 dapat mengembangkan algoritma menggunakan embedding dummy dengan jumlah dimensi dan format yang disepakati. Setelah embedding P2 tersedia, P3 tinggal menjalankan pipeline pada data sebenarnya.

### P4 — Adaptive Quantile Threshold & Bottom-Up Scope Widening

**Pekerjaan:**
1. Menentukan skor/jarak gambar terhadap prototipe atau node hierarki.
2. Mengkalibrasi threshold kuantil per node menggunakan data validasi yang ditetapkan.
3. Menguji grid kuantil yang digunakan dalam rancangan eksperimen.
4. Membuat inferensi bottom-up: mulai dari prediksi `Leaf`, naik ke `Sub-cluster` jika tidak cukup yakin, lalu menghasilkan `OOD` jika tidak cocok dengan domain.
5. Melakukan analisis sensitivitas threshold.
6. Menyediakan fungsi prediksi yang dapat dipanggil oleh aplikasi.

**Output:**
- `scope_widening.py`
- File konfigurasi threshold
- Fungsi prediksi dengan keluaran terstruktur, minimal label, level keluaran (`Leaf` / `Sub-cluster` / `OOD`), dan skor yang relevan
- Ringkasan evaluasi threshold

**Evaluasi oleh P4:** kalibrasi threshold, perilaku scope widening, AUROC, FPR95, Mislabeling Rate, HA, LRR, dan sensitivitas kuantil sesuai definisi metrik dalam rancangan proyek.

**Agar bisa mulai paralel:** P4 dapat membuat antarmuka fungsi dan menguji alur bottom-up dengan pohon serta skor dummy. P4 belum perlu menunggu hasil akhir P3 untuk mulai menulis logika inferensi.

### P5 — Deployment & Pengembangan Aplikasi

**Pekerjaan:**
1. Membuat aplikasi untuk menjalankan prediksi gambar.
2. Menyediakan fitur unggah gambar dan menampilkan gambar yang diproses.
3. Menghubungkan preprocessing dari P1, ekstraksi fitur dari P2, hierarki dari P3, dan prediksi/threshold dari P4.
4. Menampilkan hasil prediksi dalam bentuk `Leaf`, `Sub-cluster`, atau `OOD`, beserta skor/keyakinan yang memang disediakan modul model.
5. Menampilkan informasi hierarki yang relevan jika tersedia.
6. Menangani input tidak valid, file gagal dibaca, dan error saat inferensi.
7. Menyiapkan konfigurasi dan proses deployment aplikasi.

**Output:**
- Source code aplikasi
- File konfigurasi/dependency aplikasi
- Instruksi menjalankan aplikasi
- Aplikasi yang sudah dapat diakses melalui target deployment yang disepakati

**Evaluasi oleh P5:** aplikasi dapat dijalankan, unggah gambar berfungsi, pipeline terhubung, hasil prediksi tampil, dan error ditangani dengan baik.

**Agar bisa mulai paralel:** P5 mulai membuat UI dan alur aplikasi menggunakan fungsi `predict()` dummy dengan format keluaran yang disepakati. Setelah modul P1–P4 siap, implementasi dummy diganti dengan modul asli.

## Kontrak input-output agar tidak saling menunggu

Sepakati bentuk data berikut sebelum coding berjalan jauh.

| Dari | Ke | Kontrak minimal |
|---|---|---|
| P1 | P2 | Manifest dengan `image_id`, `file_path`, `split`, `label`, dan flag duplikasi; preprocessing menghasilkan tensor `3 × 224 × 224` |
| P2 | P3 | Embedding numerik per gambar, label kelas, identitas split, dan informasi dimensi/konfigurasi fitur |
| P2 | P4 | Fungsi atau format untuk menghasilkan embedding gambar baru dengan preprocessing dan transformasi fitur yang sama |
| P3 | P4 | Hierarchy berisi node, parent-child, anggota kelas/node, prototipe, serta fungsi/skema jarak |
| P2 + P3 + P4 | P5 | Satu fungsi prediksi yang menerima gambar atau embedding sesuai kesepakatan dan mengembalikan hasil terstruktur |
| P1 | P5 | Fungsi preprocessing gambar yang sama dengan pipeline eksperimen |

**Contoh format keluaran prediksi untuk integrasi awal:**

```python
{
    "label": "zebra",
    "level": "Leaf",  # "Leaf", "Sub-cluster", atau "OOD"
    "score": 0.92,
    "node_id": "node_012"
}
```

Nilai di atas hanya contoh format/dummy, bukan hasil eksperimen. Nama field final boleh disepakati bersama, tetapi jangan berubah-ubah setelah integrasi dimulai.

## Urutan kerja paralel yang disarankan

| Tahap | P1 | P2 | P3 | P4 | P5 |
|---|---|---|---|---|---|
| **Mulai bersamaan** | Kurasi dan manifest awal | Buat extractor dan cache dummy | Buat builder dengan embedding dummy | Buat logika threshold dengan tree dummy | Buat UI dengan prediksi dummy |
| **Setelah kontrak tersedia** | Finalisasi split dan preprocessing | Ekstraksi fitur dataset | Jalankan hierarki dengan embedding P2 | Kalibrasi dengan output P2/P3 | Hubungkan modul asli secara bertahap |
| **Integrasi** | Verifikasi input gambar | Verifikasi embedding inferensi | Verifikasi struktur hierarki | Verifikasi hasil prediksi | Integrasi pipeline end-to-end |
| **Pengujian akhir** | Audit data | Audit fitur | Audit hierarki | Audit threshold dan metrik | Uji aplikasi dan deployment |

## Aturan kerja supaya tidak saling menunggu

1. **Hari pertama, sepakati kontrak data dan nama file/fungsi.** Jangan menunggu modul selesai untuk menyepakati format.
2. **Semua PIC membuat versi minimal lebih dulu.** Jika input asli belum ada, gunakan dummy/stub dengan format yang sama.
3. **Setiap PIC menyediakan contoh input dan output.** Dengan begitu PIC lain bisa mengembangkan integrasi tanpa menunggu eksperimen final.
4. **Pisahkan file kerja per modul.** Hindari mengubah file inti milik PIC lain tanpa koordinasi.
5. **Integrasi dilakukan bertahap.** Ganti dummy dengan output asli begitu modul terkait tersedia.
6. **Sisakan waktu khusus untuk uji end-to-end.** Walaupun coding paralel, aplikasi final tetap harus diuji memakai satu pipeline dan data yang konsisten.

## Kesimpulan

Pembagian ini memungkinkan **P1–P5 mulai bekerja secara paralel sejak awal**. Ketergantungan teknis tetap ada pada saat memakai hasil asli—terutama P3 membutuhkan embedding P2, P4 membutuhkan hasil P2/P3, dan P5 mengintegrasikan seluruh modul—tetapi ketergantungan tersebut tidak menghalangi mereka untuk mulai coding menggunakan kontrak data dan dummy terlebih dahulu.

Pembagian ini tidak mencakup penyusunan dokumentasi laporan maupun PPT/presentasi.
