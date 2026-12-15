# FINAL REPORT - Hierarchical Open-Set Recognition (60 hewan)

## Metode
1. **Leaf**: `dinov2_vits14` (tanpa PCA), bank 3 prototipe KMeans per kelas,
   threshold per kelas = mean + 1 x std jarak out-of-fold (z-score).
   Dipilih: mislabel minimum dengan retention >= 0.85.
2. **Non-Hewan**: jarak ke centroid semua kelas > kuantil 0.99 jarak train.
3. **Rute taksonomi**: 5 prototipe terdekat di ruang `clip_vitb16` voting pada
   pohon `configs/taxonomy.json`; tingkat paling spesifik dengan porsi suara >= 0.8
   menjadi label, selain itu "Hewan".

Semua backbone beku. Threshold dan parameter rute dikalibrasi pada 12 class-fold; gambar
`probe` yang dipakai mengukur retention tidak ikut membangun prototipe.

## Metrik utama
| Kelompok | Metrik | Nilai |
|---|---|---|
| A closed-set | Accuracy (5-fold) | 0.9627 |
| A closed-set | Macro-F1 (5-fold) | 0.9620 |
| A proxy | Leaf retention (probe) | 0.8529 |
| A proxy | LRR kelas (>=0.90) | 0.2667 |
| B proxy | Mislabeling | 0.0739 |
| B proxy | AUROC | 0.9512 |
| B proxy | FPR95 | 0.2728 |
| C proxy | Hierarchical Appropriateness | 0.8348 |
| C proxy | Unknown tepat | 0.6304 |
| D non-hewan | Foto non-hewan nyata (CIFAR) ditolak | 0.8450 |
| D non-hewan | Hewan pseudo-unknown ikut ditolak | 0.0646 |
| E observasi | Test di leaf | 0.4249 |
| E observasi | Sanity probe leaf | 0.9800 |

## Unknown masuk ke mana (pseudo-unknown, proxy nested)
- **tepat**: 6038 (63.0%) - diberi label kelompok taksonomi yang memang nenek moyangnya
- **salah_cabang**: 457 (4.8%) - diberi label kelompok taksonomi yang keliru
- **terlalu_umum**: 1759 (18.4%) - naik sampai root (Hewan)
- **mislabel**: 705 (7.4%) - dicap sebagai spesies known yang salah
- **ood**: 619 (6.5%) - ditolak sebagai Non-Hewan

Tingkat label yang tepat: subgroup 8.7%, coarse_group 42.3%, vertebrate_status 12.1%.

## Observasi data test
- sub_cluster: 1173 gambar
- leaf: 987 gambar
- root: 133 gambar
- out_of_domain: 30 gambar

Label kelompok penerima test terbanyak: Mamalia (480), Burung (220), Serangga (130), Ungulata (124), Vertebrata (79).

## Cakupan gerbang hewan
- **App** memakai gerbang zero-shot CLIP ViT-B/16 (`configs/animal_gate.json`) sebagai OR dengan pipeline.
- **Semua angka di laporan ini** (Tabel A-E, evaluasi GT, dan `outputs/results_test.csv`) dihitung **tanpa gerbang**.
- Evaluasi gerbang terpisah ada di Seksi 15; ambang dan prompt gerbang tidak dipilih dari hasil OOD uji.

## Batasan
- Angka B/C adalah **proxy** dari train, dinilai nested (konfigurasi tiap fold dipilih dari 11 fold lain); pemilihan backbone masih memakai fold yang sama.
- Penolakan Non-Hewan: foto kendaraan CIFAR-10 ditolak 84.5%; tetapi 6.5% hewan pseudo-unknown ikut ditolak.
- Taksonomi ditulis manual; backbone tidak di-fine-tune; `dinov2_vitb14` tidak diekstrak (CPU).


## Evaluasi Ground Truth (Seksi 14)

- Gambar test terpetakan via MD5: 2323/2323.
- Known leaf accuracy: 0.8653; leaf retention: 0.8782; akurasi kondisional di leaf: 0.9852; tanpa near-duplicate train: 0.8392.
- Proxy vs GT: retention known proxy 0.8529 vs GT 0.8653; mislabel proxy 0.0739 vs GT 0.0810.
- Unknown, pohon clustering (lama): tepat 0.7388, salah cabang 0.0886, root 0.1234, mislabel 0.0492, OOD 0.0000.
- Unknown, rute taksonomi (baru): tepat 0.7858, salah cabang 0.0288, root 0.0833, mislabel 0.0810, OOD 0.0212.
- Aturan Non-Hewan: hewan unknown nyata salah ditolak 0.0212; foto kendaraan CIFAR-10 ditolak 0.8450 (Tabel D).
- HA sebenarnya 0.8791 vs proxy 0.8348 (selisih +0.0443).


## Analisis Tambahan (Seksi 15)

- **App memakai gerbang hewan zero-shot CLIP ViT-B/16** (`configs/animal_gate.json`) sebagai OR dengan pipeline.
- **Tabel A-E, evaluasi GT, dan `results_test.csv` tetap dihitung tanpa gerbang.**
- Ambang/prompt gerbang tidak dipilih dari hasil OOD uji.

### Gerbang pada bagian uji OOD
- Food: 19.5% -> 99.5% (gerbang 99.5%)
- Human: 9.1% -> 60.8% (gerbang 57.4%)
- Plant: 14.0% -> 96.1% (gerbang 93.9%)
- Room And Street: 39.9% -> 97.9% (gerbang 97.9%)
- Vehicle: 36.1% -> 68.2% (gerbang 57.7%)

### Hewan yang salah ditolak
- GT known: gerbang 3.19%, gabungan 3.39%
- GT unknown: gerbang 0.83%, gabungan 2.88%
- GT semua: gerbang 1.85%, gabungan 3.10%

### Robustness (n=200)
- blur: prediksi berubah 19.0%, level berubah 13.0%
- gelap: prediksi berubah 9.5%, level berubah 2.0%
- crop: prediksi berubah 12.5%, level berubah 6.0%
- rotasi: prediksi berubah 19.5%, level berubah 11.0%

### Batas
- Human dan Vehicle masih lemah (60,8% dan 68,2% pada bagian uji).
- UMAP/PCA dan SHAP hanya visualisasi; robustness adalah laporan perubahan, bukan akurasi.
