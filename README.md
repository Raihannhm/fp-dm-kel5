# Final Project KK — Pembagian Kerja & Skenario (5 Orang)

**Judul:** Optimasi Kontrol Sinyal Lalu Lintas Real-Time Berbasis PSO + Shannon Entropy Menggunakan Simulasi SUMO pada Kondisi Lalu Lintas Dinamis
**Mata kuliah:** Kecerdasan Komputasional Optimasi
**Deadline presentasi / laporan:** `__ / __ / ____` ← isi, lalu sesuaikan timeline di bagian 6

> Dokumen ini adalah kontrak kerja tim. Semua keputusan desain di bagian 2 berstatus **usulan** sampai
> disepakati di kickoff (Fase 0). Kalau ada yang diubah, ubah di sini dulu, baru di kode dan slide.

---

## 1. Ringkasan satu paragraf

PSO mencari durasi hijau `g = [g1, g2, g3, g4]` tiap akhir siklus. Fungsi objektifnya
`max Z = H(k) / D^α(x)`: `H` adalah Shannon Entropy dari proporsi delay antar fase (keadilan),
`D` adalah delay rata-rata terbobot (efisiensi), dan `α(x)` adalah bobot sigmoid yang naik seiring saturasi.
Kandidat `g` dinilai dengan **model analitik HCM** (cepat, valid saat oversaturated). **SUMO tidak dijalankan
ulang per partikel**. SUMO hanya menyuplai data arus live lewat TraCI dan mengeksekusi `g*` terbaik. Semua metrik akhir
diukur dari output aktual SUMO. Pembanding: **Fixed-Time** dan **PSO Murni** (delay saja).

---

## 2. Keputusan desain (hasil perbaikan 8 catatan review)

| # | Keputusan | Isi | Status |
|---|---|---|---|
| 1 | Baseline | Dua pembanding: **Fixed-Time** dan **PSO Murni** (min D, tanpa entropy, ala Celtek 2020) | Usulan |
| 2 | Metrik komputasi | Waktu hitung PSO per siklus (detik); syarat real-time: `< C` (target `< 60 s`, acuan Celtek: 35 s) | Usulan |
| 3 | Evaluasi kandidat `g` | HCM control delay (`d1 + d2`, opsional `d3` antrean awal) per fase + `H(k)`; **bukan** simulasi ulang SUMO | Usulan |
| 4 | Definisi `D'` (guardrail) | Delay minimum solusi PSO Murni pada siklus yang sama (konsep Zhu 2024), **bukan** Fixed-Time. Hanya aktif saat `x < 0,8`: `D ≤ 1,05 × D'`. Berlaku sebagai hard constraint, di samping penalti `D^α(x)` | **Perlu dikonfirmasi** |
| 5 | Parameter awal | Lihat tabel di bawah | Usulan |
| 6 | Fairness independen | Tambah **Jain's Index** dan **rasio max/min** delay antar fase (tidak ikut dioptimalkan) | Usulan |
| 7 | Cakupan saturasi | **4 skenario**; skenario ke-4 Dynamic menutup celah x = 0,50–0,85 | Usulan |
| 8 | Slide | Perbaiki sitasi TomTom dan urutan halaman | Usulan |

### Parameter awal

| Komponen | Nilai |
|---|---|
| Sigmoid `α(x)` | `α_min = 0,3`, `α_max = 1,5`, `x0 = 0,70`, `k = 10` |
| Nilai α hasil hitung | α(0,30)=0,32 · α(0,50)=0,44 · α(0,65)=0,75 · α(0,85)=1,28 · α(0,90)=1,36 · α(1,0)=1,44 |
| PSO | `N = 10` partikel, 25 iterasi (= 250 evaluasi), `w` turun linear 0,9 → 0,1, `c1 = c2 = 1,5` |
| Constraint | `10 ≤ g_i ≤ 60`; `C = Σg_i + 16`; `56 ≤ C ≤ 130` (jadi `Σg_i ≤ 114`) |
| Simulasi | 3600 s per run, 5–10 random seed per kombinasi, laporkan mean ± std |
| Jaringan | Simpang 4 lengan, 4 fase, sintetis (alternatif: adaptasi RESCO cologne1) |

### Dua hal yang perlu diputuskan bersama di kickoff

**(a) Definisi `x`.** Catatan review mengusulkan `x = max_i(q_i / S_i)`. Itu *flow ratio*, bukan derajat kejenuhan.
Pada simpang 4 fase, satu lengan hampir tidak mungkin mencapai 0,85, karena jumlah flow ratio semua fase
sudah harus `< 1 − 16/C`. Akibatnya ambang skenario (0,25–0,35 / 0,50 / 0,85) tidak akan pernah tercapai.
**Usulan:** pakai derajat kejenuhan kritis dengan rencana sinyal siklus sebelumnya,
`x = max_i [ q_i · C / (S_i · g_i) ]` (sejalan dengan DJ = Q/C di PKJI yang sudah kalian sitasi).
Karena `x` bergantung pada `g`, **bekukan `α(x)` selama PSO berjalan** pada satu siklus. `x` dihitung sekali
dari data siklus sebelumnya.

**(b) Hubungan penalti `D^α(x)` dan guardrail `D'`.** Keduanya aktif bersamaan saat `x < 0,8`.
Menghitung `D'` berarti menjalankan satu PSO delay-saja per siklus (biayanya 2× komputasi, tapi model analitik
cepat, jadi aman). Kode PSO Murni dipakai ulang untuk ini.

---

## 3. Matriks eksperimen

**4 skenario × 3 kontroler × 5–10 seed = 60–120 run** (masing-masing 3600 detik simulasi).

| ID | Skenario | Karakteristik | Perilaku `α(x)` | Tujuan uji |
|---|---|---|---|---|
| **S1** | Balanced | x ≈ 0,25–0,35, arus merata 4 arah | ≈ 0,32–0,34 (rendah) | Stabilitas siklus dan efisiensi dasar |
| **S2** | Unbalanced | x < 0,50, jalur utama padat, minor sepi | ≤ 0,44 (rendah) → `H` dominan | Menekan ketimpangan jalur minor dengan kenaikan delay minimal |
| **S3** | High-Volume | x ≥ 0,85 (oversaturated), mirip jam sibuk | 1,28 → 1,44 (tinggi) → `D` dominan | Mengurai antrean, mencegah gridlock |
| **S4** | Dynamic / Transitional | volume naik bertahap dalam 1 simulasi: x ≈ 0,3 → 0,65 → 0,90 | ikut naik halus | Menutup celah 0,50–0,85, membuktikan kata "dinamis", menunjukkan transisi sigmoid |

| Kontroler | Fungsi objektif | Peran |
|---|---|---|
| **C0 Fixed-Time** | durasi tetap (Webster dari arus rata-rata, tanpa adaptasi) | baseline konvensional |
| **C1 PSO Murni** | min `D` (HCM) | baseline efisiensi, ala Celtek 2020 |
| **C2 Proposed** | max `H / D^α(x)` + guardrail | usulan kita |

**Metrik** (semua dari output aktual SUMO, kecuali waktu komputasi):

| Metrik | Sumber | Catatan |
|---|---|---|
| Average Waiting Time | tripinfo / TraCI | efisiensi |
| Average Queue Length (per lengan) | TraCI / detektor | efisiensi |
| Throughput (kendaraan/jam) | tripinfo | efisiensi |
| Waiting-Time Disparity (`H` aktual) | delay aktual per fase | fairness (ikut dioptimalkan) |
| **Jain's Index** `J = (Σd_i)² / (m·Σd_i²)` | delay aktual per fase | fairness **independen** (0–1, makin 1 makin adil) |
| **Rasio max/min delay antar fase** | delay aktual per fase | fairness **independen** |
| **Waktu komputasi per siklus** | timer di Python | kelayakan real-time (`< C`) |

Uji statistik: bandingkan C2 vs C0 dan C2 vs C1 per skenario (paired, antar seed), misalnya Wilcoxon signed-rank.

---

## 4. Pembagian peran

Nama di tabel adalah **tebakan awal berdasarkan urutan di slide**. Tukar sesuai keahlian masing-masing di kickoff.

| Peran | PIC | Fokus |
|---|---|---|
| **P1 — Integrasi & TraCI (Lead)** | Daffa | Repo, config, loop TraCI, kontroler, runner |
| **P2 — SUMO & Skenario** | Farid | Jaringan, demand, kalibrasi `x` dan `S` |
| **P3 — Optimizer Core** | Vincent | HCM, entropy, sigmoid, PSO, guardrail |
| **P4 — Metrik & Analisis** | Barus | Parser metrik, agregasi, statistik, grafik |
| **P5 — Dokumen & Presentasi** | Raihan | Perbaikan slide, laporan, referensi, demo |

### P1 — Integrasi & TraCI (Lead)
- Setup repo dan struktur folder (lihat bagian 5), `config.yaml` sebagai satu-satunya sumber parameter.
- Loop TraCI: di akhir siklus ambil `q_i`, antrean, hitung `x`, panggil optimizer, terapkan `g*` ke program sinyal.
- Kontroler `FixedTime`, `PSOPure`, `PSOEntropy` di balik satu interface yang sama.
- `run_experiment.py --scenario S1 --controller C2 --seed 3` → tulis hasil ke `results/`.
- Timer waktu komputasi per siklus.
- Review dan merge semua PR.

### P2 — SUMO & Skenario
- Jaringan simpang 4 lengan, 4 fase (`.net.xml`, program sinyal, detektor).
- File demand (`.rou.xml`) untuk S1–S4 dan generator seed. S4 dibuat dengan flow bertahap per segmen waktu.
- **Kalibrasi `S_i`** (saturation flow) dari SUMO dengan mengukur discharge rate saat hijau penuh. Nilai ini dipakai model HCM oleh P3. Tanpa kalibrasi, model dan simulasi tidak akan sinkron.
- **Validasi skenario**: tiap skenario harus benar-benar jatuh di rentang `x` yang diklaim (ukur dengan definisi `x` dari keputusan 2a), dan hasilnya didokumentasikan.
- Rancang rencana Fixed-Time (C0) bersama P1.

### P3 — Optimizer Core
- `objective.py`: HCM control delay per fase (`d1 + d2`, opsional `d3`), `D` terbobot, `H(k)`, `α(x)`, `Z`.
- `pso.py`: PSO dengan `w` linear, clamp ke `[10, 60]`, penalti / repair untuk `56 ≤ C ≤ 130`.
- PSO Murni (objektif min `D`) dan perhitungan `D'` untuk guardrail.
- **Unit test dengan input sintetis**: entropy maksimum saat delay merata, `α(x)` sesuai tabel, `g*` selalu feasible, guardrail tidak pernah dilanggar saat `x < 0,8`.
- Studi sensitivitas kecil: `N`, iterasi, `x0`, `k`.

### P4 — Metrik & Analisis
- Parser output SUMO → Average Waiting Time, Queue Length, Throughput, delay aktual per fase.
- Hitung `H` aktual, **Jain's Index**, **rasio max/min**; tabel waktu komputasi.
- Agregasi seed (mean ± std), uji statistik C2 vs C0 / C1, tabel dan grafik per skenario.
- Grafik khusus S4: `x(t)`, `α(t)`, dan `g(t)` per fase sepanjang simulasi.
- Mulai dari file contoh output SUMO pada Fase 1, jangan menunggu kontroler selesai.

### P5 — Dokumen & Presentasi
- Eksekusi checklist perbaikan slide (bagian 7).
- Gambar ulang diagram Slide 8 dan 9: panah ke loop PSO = estimasi HCM dari data TraCI, SUMO = eksekutor `g*`.
- Tabel parameter di slide, referensi (pisahkan tahun laporan dan tanggal akses), laporan tertulis.
- Naskah presentasi dan **daftar pertanyaan penguji + jawaban** (titik lemah yang sudah diketahui: poin 3, 4, 6).
- Rekam demo SUMO-GUI (perbandingan C0 vs C2 di S3).

### Penulis bab hasil per skenario
Setiap orang menulis pembahasan satu skenario supaya semua paham datanya.

| Skenario | Penulis | Skenario | Penulis |
|---|---|---|---|
| S1 Balanced | P1 | S4 Dynamic | P4 |
| S2 Unbalanced | P2 | Ringkasan lintas skenario, diskusi, kesimpulan | P5 |
| S3 High-Volume | P3 | | |

---

## 5. Struktur repo & kontrak antar-modul

Supaya 5 orang bisa kerja paralel, sepakati interface ini dulu:

```
FP KK/
├─ README.md
├─ config.yaml                 # SEMUA parameter (P1 pemilik)
├─ sumo/                       # P2
│  ├─ net/  junction.net.xml, tls.add.xml, detectors.add.xml
│  └─ routes/  S1_balanced.rou.xml ... S4_dynamic.rou.xml
├─ src/
│  ├─ objective.py             # P3: hcm_delay(), entropy(), alpha(), objective()
│  ├─ pso.py                   # P3: pso(objective_fn, bounds, constraints, cfg) -> g*, info
│  ├─ controllers.py           # P1: FixedTime, PSOPure, PSOEntropy
│  ├─ traci_loop.py            # P1
│  └─ metrics.py               # P4
├─ run_experiment.py           # P1
├─ results/{skenario}/{kontroler}/seed{N}.csv
├─ analysis/                   # P4: aggregate.py, plots.py, stats.py
├─ tests/                      # P3 (+ smoke test P1)
├─ slides/ dan report/         # P5
```

**Interface wajib:**
- `objective.evaluate(g, state, alpha) -> (Z, D, H, d_i)`. `state` berisi `q_i`, `S_i`, antrean awal, `C` dan `T` (periode analisis).
- `pso.optimize(...) -> (g_star, info)`, dengan `info` memuat waktu hitung dan jumlah evaluasi.
- Satu baris CSV per siklus: `t, cycle, x, alpha, g1..g4, D_model, H_model, compute_ms`. Lalu per run: ringkasan metrik SUMO.
- Dua orang tidak boleh mengedit file yang sama tanpa lewat PR.

---

## 6. Timeline (relatif, sesuaikan dengan deadline)

| Fase | Durasi | Isi | Gerbang keluar (harus lolos) |
|---|---|---|---|
| **0 Kickoff** | Hari 1–2 | Putuskan 2 hal di bagian 2, tukar PIC, setup repo, sepakati interface | Keputusan 2a & 2b tertulis di README |
| **1 Fondasi paralel** | Minggu 1 | P2 jaringan + S1 jalan di SUMO-GUI · P3 objective + PSO lolos unit test · P1 loop TraCI + Fixed-Time · P4 parser di data contoh · P5 perbaikan slide | **M1:** Fixed-Time jalan di S1 dan menghasilkan CSV metrik |
| **2 Integrasi** | Minggu 2 | Kalibrasi `S_i`, validasi `x` tiap skenario, PSO Murni dan Proposed dipasang ke TraCI, smoke test 1 seed × 3 kontroler × 4 skenario | **M2:** C0/C1/C2 jalan end-to-end di semua skenario, waktu komputasi `< C` |
| **3 Eksperimen penuh** | Minggu 3 | Batch run seluruh matriks (60–120 run), sensitivitas parameter, perbaiki bug | **M3:** `results/` lengkap, tidak ada run gagal |
| **4 Analisis & laporan** | Minggu 3–4 | Agregasi, uji statistik, grafik, tiap penulis menulis bab skenarionya | **M4:** semua grafik/tabel final, draft laporan lengkap |
| **5 Finalisasi** | Minggu 4 | Update slide dengan hasil, latihan presentasi 2×, simulasi tanya-jawab penguji | Slide final, laporan final, demo siap |

Kalau waktu mepet, potong dalam urutan ini: (1) sensitivitas parameter, (2) seed turun ke 5, (3) S4 jadi kerja opsional. **Jangan** potong baseline PSO Murni atau metrik fairness independen.

---

## 7. Checklist perbaikan slide (P5)

- [ ] Slide 10: tambahkan **PSO Murni** ke kotak Baseline Pembanding.
- [ ] Slide 10: tambahkan skenario ke-4 **Dynamic/Transitional**.
- [ ] Slide 11: tambahkan **Waktu Komputasi per Siklus**, **Jain's Index**, **rasio max/min**.
- [ ] Slide 8 & 9: perjelas bahwa loop PSO memakai estimasi **HCM** dari data live TraCI, SUMO hanya mengeksekusi `g*`.
- [ ] Slide 9: tulis definisi `x`, definisi `D'`, dan status guardrail (hard constraint).
- [ ] Slide 9/10: tabel parameter (sigmoid, PSO, simulasi, jaringan).
- [ ] Slide 10: ganti "α → 1,5" dengan nilai terhitung (α(0,85)=1,28; α(0,90)=1,36), karena 1,5 hanya batas asimtotik.
- [ ] Referensi [1]: "TomTom (2025). TomTom Traffic Index: Surabaya. Diakses 28 November 2026."
- [ ] Urutan slide: Cover → Anggota → Latar Belakang, lalu ekspor ulang PDF.

---

## 8. Risiko utama

| Risiko | Dampak | Mitigasi | Pemilik |
|---|---|---|---|
| Model HCM tidak cocok dengan perilaku SUMO | PSO mengoptimalkan hal yang salah | Kalibrasi `S_i`; bandingkan `D_model` vs `D_sumo` per siklus di smoke test | P2 + P3 |
| Skenario tidak jatuh di rentang `x` yang diklaim | Klaim di slide tidak valid | Validasi `x` sebelum Fase 3 | P2 |
| Proposed kalah di efisiensi saat `x < 0,8` | Hasil tidak mendukung hipotesis | Guardrail 5% sebagai pengaman; laporkan trade-off apa adanya | P3 |
| Waktu batch run membengkak | Telat Fase 3 | Mulai batch kecil lebih awal, jalankan paralel di beberapa laptop | P1 |
| Fairness menang hanya karena `H` ada di objektif | Klaim dipertanyakan penguji | Jain's Index dan rasio max/min sebagai bukti independen | P4 |

---

## 9. Definition of Done

- [ ] 3 kontroler × 4 skenario × ≥5 seed berhasil jalan, hasil tersimpan di `results/`.
- [ ] Waktu komputasi per siklus `< C` untuk semua run (atau dilaporkan jujur jika ada yang tidak).
- [ ] Tabel perbandingan C0 vs C1 vs C2 per skenario untuk 7 metrik, dengan mean ± std dan uji statistik.
- [ ] Semua checklist slide (bagian 7) tercentang.
- [ ] Setiap anggota bisa menjelaskan fungsi objektif, definisi `x`, `D'`, dan alasan memakai HCM, bukan simulasi ulang.
- [ ] Kode bisa dijalankan ulang dari nol dengan satu README singkat cara run (tambahkan setelah kode ada).
