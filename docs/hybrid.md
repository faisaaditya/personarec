# Ranker LightGBM dan hybrid (19 Des 2026)

## Yang ditetapkan PRD

- Arsitektur butir 4: LightGBM LambdaRank dengan fitur skor kandidat, fitur film, dan lima skor kepribadian. Pola kode ranker RetailRocket dipakai ulang.
- Placebo: vektor sifat dipermutasi sekali per seed, dipakai di latih dan inferensi untuk ketiga segmen. Semua komponen lain sama. Jumlah seed sama dengan model utama.
- Mode tanpa kepribadian: fitur kepribadian dan generator kuis dibuang, dan ada tes. K = 5 tetap memakai CF dari konteks.
- AC11: hybrid vs hybrid-placebo, K = 0, semua item, NDCG@10, bootstrap berpasangan, interval 95% di atas 0.
- Pendukung: 18 interval NDCG@10 (17 eksploratif) ditambah Recall dan HR, dengan koreksi Holm. AC2: hybrid vs popularity pada K = 0 dan K = 5, dipisah per bagian sebelum dan sesudah T. AC5, AC6, AC10.

## Keputusan (Faisa, 19 Des 2026; sebelum kode ditulis)

**Tafsiran PRD (disetujui):** untuk K = 0 pada mode tanpa kepribadian, kandidatnya **popularity saja**. Kalimat PRD menyebut "popularity dan kemiripan konten", tetapi generator konten butuh riwayat, dan pada K = 0 tidak ada riwayat. Kalimat PRD tidak diubah.

1. **Dependensi:** lightgbm 4.6.0 dan scipy 1.18.1, versi yang dipakai di `~/venvs/ecomrec` (retail-two-stage-recsys). Tidak memakai 4.7.0 dari `~/venvs/ai`, supaya tanpa narwhals. Versi dipatok di `requirements/constraints-ranker.txt`, dengan extra `ranker` di `pyproject.toml`.
2. **Tiga ranker:** K = 0, K = 5, dan hangat.
3. **Kandidat:** top-50 dari setiap sumber yang berlaku, lalu digabung. K = 0: popularity + kuis. K = 5 dan hangat: popularity + ItemKNN (k = 20) + konten (N = 5) + kuis (k = 100). Angka ini tetap, tidak dituning. Recall kandidat per sumber dilaporkan (AC6).
4. **Data latih ranker:** hanya rating latih (t < T). Pengguna latih (1.431) dibagi menjadi R (1.145) dan V (286, pseudo-cold yang sama dengan langkah kuis).
   - Cold: pseudo-cold 5 fold di dalam R. Target = 5 rating latih terakhir; konteks K = 5 = 5 pertama.
   - Hangat: temporal di dalam R. Fit pada t < T_val; target = 5 terakhir dalam [T_val, T).
   - V tidak pernah masuk data fit untuk grup latih.
5. **Label:** label = rating × 2 untuk film target di antara kandidat, dengan `label_gain[i] = i / 2` (gain = rating, sama dengan NDCG evaluasi). Kandidat lain berlabel 0. Grup tanpa target di antara kandidat dibuang dari latih.
6. **Fitur:**
   - Kandidat: skor, peringkat, dan indikator per sumber.
   - Film: log jumlah rating, rata-rata rating (dari data fit), tahun dari judul `movies.csv`, 18 genre, dan punya embedding atau tidak.
   - Pengguna: 5 sifat ter-z-score dan panjang riwayat.
   - Mode tanpa kepribadian: sifat dan skor kuis dihapus.
7. **Hiperparameter** (diubah 19 Des 2026, lihat "Perubahan butir 7" di bawah; teks asli): `num_leaves` {15, 31, 63} × `min_data_in_leaf` {20, 50, 100}, learning rate 0,05, maksimal 1.000 round, early stopping 50. Dipilih per segmen dengan NDCG@10 (semua item) pada V, dengan kepribadian asli. Dipakai sama persis untuk placebo dan mode tanpa kepribadian.
8. **Model akhir:** ranker dilatih ulang pada grup dari R ∪ V, dengan round = best iteration dari V. Generator di-fit ulang pada seluruh data latih untuk inferensi uji.
9. **Seed:** 42–46. Setiap seed mengatur LightGBM (`bagging_fraction` 0,8, `bagging_freq` 1, `feature_fraction` 0,8), pembagian fold, dan permutasi placebo.
10. **AC11:** NDCG@10 per pengguna dirata-rata atas 5 seed, untuk hybrid dan placebo masing-masing. Lalu bootstrap berpasangan (10.000, seed 42). Hasil per seed dilaporkan sebagai informasi.
11. **Pembekuan:** konfigurasi, hiperparameter, dan hash artefak ditulis ke `configs/hybrid_frozen.json`, lalu Faisa commit. Skrip uji menolak jalan kalau working tree kotor atau hash tidak cocok. Uji dijalankan sekali untuk semua pembanding, **hanya setelah izin terpisah dari Faisa**.
12. **AC10:** ditunda ke langkah tersendiri.
13. **Tes sintetis:** grup latih tanpa rating V, cold, atau ≥ T; placebo konsisten; mode tanpa kepribadian bersih; label = gain; penolakan tanpa file beku.

### Rincian penerapan (bukan aturan baru)

- **Pemilihan V:** sama dengan langkah kuis. Dari 1.431 userid latih yang diurutkan, `default_rng(42).choice(1431, 286)`. V tetap sama untuk semua seed; fold di dalam R bergantung pada seed.
- **Eligibility grup cold:** mengikuti aturan cold start PRD, yaitu minimal 15 rating latih. Untuk validasi juga minimal satu film relevan (≥ 4) di 5 target.
- **Hangat:** T_val sama dengan validasi ItemKNN (`validation_split`, kuantil 80% timestamp latih). Pengguna hangat butuh minimal satu rating < T_val dan minimal satu target. Untuk grup latih, data fit = rating R dengan t < T_val. Untuk validasi V, data fit = rating semua 1.431 pengguna dengan t < T_val (seperti uji, rating latih pengguna hangat sendiri ikut fit), dan target V = 5 terakhir dalam [T_val, T). Pada generator kuis, diri sendiri dikeluarkan dari tetangga.
- **Film yang dikeluarkan dari kandidat (D18):** semua film lain yang dirating pengguna itu di data latih, di luar target.
- **Urutan akhir:** skor ranker menurun, lalu movieId menaik. Diambil top-10.
- **Pemilihan hiperparameter:** rata-rata NDCG@10 V atas 5 seed, dengan early stopping per seed. Jika seri, dipilih yang lebih sederhana (num_leaves lebih kecil, lalu min_data_in_leaf lebih besar).
- ~~**Round untuk placebo dan mode tanpa kepribadian:** sama dengan round model asli per seed dan segmen.~~ Digantikan oleh perubahan butir 7: setiap mode punya konfigurasi dan round sendiri. Round termasuk hiperparameter yang dibekukan.
- **z-score sifat:** memakai statistik pengguna di data fit dari peta yang dipakai (asli atau placebo).
- **Artefak:** model ada di `data/processed/hybrid_v6/` (turunan Personality 2018, tidak masuk git, Aturan 1). `configs/hybrid_frozen.json` hanya memuat konfigurasi, hash, dan angka agregat, tanpa userid.

## Perubahan butir 7 (Faisa, 19 Des 2026; sebelum uji, sebelum pelatihan ulang)

**Keputusan:** setiap mode disetel sendiri per segmen, yaitu hybrid (kepribadian asli), placebo, dan tanpa kepribadian. Grid, prosedur, kriteria (NDCG@10 semua item di V), dan early stopping sama untuk semua mode. Placebo disetel memakai permutasinya sendiri untuk tiap seed.

**Alasan:** jika hanya hybrid yang disetel, placebo dan mode tanpa kepribadian dirugikan di uji, sehingga selisih AC11 bisa terlihat lebih besar dari aslinya. Pada run pertama hal ini sudah terlihat. Ranker K = 0 tanpa kepribadian (round dari model asli) lebih buruk dari popularity, padahal kandidatnya sama.

**Penerapan (prosedur yang sama dengan hybrid):**
- Untuk setiap segmen dan mode, setiap konfigurasi grid dilatih per seed dengan early stopping di V.
- Konfigurasi dipilih dengan rata-rata NDCG@10 V atas 5 seed. Jika seri, dipilih yang lebih sederhana.
- Round per seed = best iteration seed itu.
- Untuk placebo, seed s memakai permutasi s di grup latih maupun V.
- **Keputusan Faisa (19 Des 2026): "Tetap begitu".** Konfigurasi placebo dipilih **sekali per segmen** dari rata-rata NDCG@10 V atas 5 seed (setiap seed dengan permutasinya sendiri). Prosedurnya sama dengan hybrid, bukan konfigurasi terpisah per seed. Round tetap per seed. `configs/hybrid_frozen.json` sudah mengikuti ini, jadi tidak ada pelatihan ulang.
- Model akhir setiap mode memakai konfigurasi dan round miliknya sendiri.

Keterbatasan dari run pertama tetap berlaku dan tidak diubah: ranker K = 0 nyaris tidak belajar, dan recall kandidat rendah.

## Hasil validasi dan pembekuan, run pertama (19 Des 2026; DIGANTIKAN oleh run setelah perubahan butir 7)

Dijalankan dengan `scripts/run_hybrid_validation.py` (26 menit). Hasil ada di `data/processed/results_hybrid_validation_v6.json`. Pembekuan ditulis ke `configs/hybrid_frozen.json`, berisi 62 hash: 45 model, kode `src/personarec/*.py`, skrip, `pyproject.toml`, constraints, split, dan embedding. File beku tidak memuat userid.

**Pengguna.** R berisi 1.145 pengguna dan V berisi 286. Pengguna V yang eligible: 241 untuk K = 0 dan K = 5, dan 115 untuk hangat (pengguna V dengan target dalam [T_val, T)).

### Hiperparameter terpilih (rata-rata NDCG@10 V atas 5 seed)

| Segmen | num_leaves | min_data_in_leaf | NDCG@10 V | Round per seed (42–46) |
| --- | --- | --- | --- | --- |
| K = 0 | 15 | 100 | 0,0520 | 2, 7, 42, 4, 3 |
| K = 5 | 31 | 100 | 0,0519 | 36, 13, 14, 28, 44 |
| Hangat | 63 | 50 | 0,0408 | 50, 84, 76, 64, 50 |

Pada K = 0, konfigurasi terpilih berada di tepi grid (pohon paling kecil, data per daun paling banyak), dan early stopping berhenti sangat awal (2–7 round untuk 4 dari 5 seed). Artinya ranker K = 0 nyaris tidak belajar melampaui urutan awal fiturnya.

### Perbandingan di V (eksploratif; rata-rata per pengguna atas 5 seed, bootstrap berpasangan)

| Segmen | n | Hybrid | Placebo | Tanpa kepribadian | Popularity | Hybrid − placebo | Hybrid − tanpa kepribadian | Hybrid − popularity |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| K = 0 | 241 | 0,0520 | 0,0418 | 0,0407 | 0,0461 | +0,0103 [+0,0037, +0,0172] | +0,0113 [+0,0041, +0,0191] | +0,0059 [−0,0049, +0,0170] |
| K = 5 | 241 | 0,0519 | 0,0430 | 0,0414 | 0,0461 | +0,0089 [+0,0036, +0,0145] | +0,0105 [+0,0033, +0,0185] | +0,0058 [−0,0061, +0,0179] |
| Hangat | 115 | 0,0408 | 0,0301 | 0,0345 | 0,0329 | +0,0106 [+0,0030, +0,0185] | +0,0063 [−0,0006, +0,0135] | +0,0079 [−0,0087, +0,0249] |

NDCG@10 V per seed untuk hybrid K = 0: 0,0503, 0,0503, 0,0495, 0,0550, 0,0549. Untuk placebo K = 0: 0,0419, 0,0389, 0,0440, 0,0410, 0,0430.

**Recall kandidat untuk film relevan (AC6, V, seed 42):**
- K = 0: popularity 0,194, kuis 0,204, gabungan 0,241.
- K = 5: popularity 0,194, ItemKNN 0,091, konten 0,033, kuis 0,204, gabungan 0,287.
- Hangat: popularity 0,173, ItemKNN 0,170, konten 0,021, kuis 0,180, gabungan 0,265.

### Peringatan untuk membaca angka V

- **Bias optimistis yang besar untuk hybrid.** Early stopping (jumlah round) dan pemilihan hiperparameter keduanya memakai V dengan kepribadian asli. Placebo dan mode tanpa kepribadian memakai hiperparameter dan round yang sama tanpa penyesuaian di V. Jadi selisih hybrid − placebo dan hybrid − tanpa kepribadian di V **dilebih-lebihkan** dan tidak boleh dibaca sebagai perkiraan AC11. Sesuai keputusan (butir 7), perbedaan perlakuan ini sengaja; konsekuensinya dicatat di sini.
- Mode tanpa kepribadian pada K = 0 (0,0407) lebih rendah dari popularity (0,0461), padahal kandidatnya sama (top-50 popularity). Ranker yang dilatih dengan round model asli (2–42) justru merusak urutan popularity. Ini konsisten dengan peringatan di atas.
- Recall kandidat gabungan hanya 0,24–0,29. Sebagian besar film relevan tidak masuk kandidat sama sekali, jadi batas atas ranker rendah.
- Angka ini bukan hasil uji, dan bukan AC11. Uji hanya dijalankan setelah Faisa commit file beku dan memberi izin terpisah.

### Status

- Belum ada skrip uji. Skrip uji akan memanggil `hybrid.verify_frozen`, yang menolak jalan jika file beku belum di-commit, working tree kotor, atau salah satu dari 62 hash berbeda. Penolakan sebelum commit sudah dicek.
- Setelah pembekuan, file yang di-hash tidak boleh diubah. Itu mencakup semua `src/personarec/*.py`, `scripts/run_hybrid_validation.py`, `pyproject.toml`, dan `requirements/constraints-ranker.txt`.

## Hasil validasi dan pembekuan setelah perubahan butir 7 (19 Des 2026; berlaku; data uji tidak disentuh)

Dijalankan ulang dengan `scripts/run_hybrid_validation.py` (23 menit). File `configs/hybrid_frozen.json` dibuat ulang (62 hash, tanpa userid) dan menggantikan file beku run pertama. Grup latih dan V identik dengan run pertama: hybrid K = 0 menghasilkan angka dan round yang sama persis.

### Hiperparameter dan round terpilih per segmen dan mode

| Segmen | Mode | num_leaves / min_data_in_leaf | NDCG@10 V | Round per seed (42–46) |
| --- | --- | --- | --- | --- |
| K = 0 | hybrid | 15 / 100 | 0,0520 | 2, 7, 42, 4, 3 |
| K = 0 | placebo | 15 / 50 | 0,0503 | 24, 11, 11, 32, 25 |
| K = 0 | tanpa kepribadian | 15 / 100 | 0,0454 | 39, 72, 10, 19, 125 |
| K = 5 | hybrid | 31 / 100 | 0,0519 | 36, 13, 14, 28, 44 |
| K = 5 | placebo | 15 / 20 | 0,0503 | 19, 51, 16, 9, 44 |
| K = 5 | tanpa kepribadian | 15 / 100 | 0,0470 | 21, 20, 5, 57, 8 |
| Hangat | hybrid | 63 / 50 | 0,0408 | 50, 84, 76, 64, 50 |
| Hangat | placebo | 31 / 50 | 0,0387 | 5, 6, 69, 73, 105 |
| Hangat | tanpa kepribadian | 63 / 50 | 0,0392 | 30, 92, 51, 23, 36 |

### Perbandingan di V (eksploratif; rata-rata per pengguna atas 5 seed, bootstrap berpasangan)

| Segmen | n | Hybrid | Placebo | Tanpa kepribadian | Popularity |
| --- | --- | --- | --- | --- | --- |
| K = 0 | 241 | 0,0520 [0,0393, 0,0656] | 0,0503 | 0,0454 | 0,0461 |
| K = 5 | 241 | 0,0519 [0,0396, 0,0651] | 0,0503 | 0,0470 | 0,0461 |
| Hangat | 115 | 0,0408 [0,0250, 0,0588] | 0,0387 | 0,0392 | 0,0329 |

| Segmen | Hybrid − placebo | Hybrid − tanpa kepribadian | Hybrid − popularity |
| --- | --- | --- | --- |
| K = 0 | +0,0017 [−0,0040, +0,0075] | +0,0066 [−0,0008, +0,0144] | +0,0059 [−0,0049, +0,0170] |
| K = 5 | +0,0016 [−0,0043, +0,0076] | +0,0049 [−0,0020, +0,0126] | +0,0058 [−0,0061, +0,0179] |
| Hangat | +0,0021 [−0,0049, +0,0092] | +0,0016 [−0,0058, +0,0087] | +0,0079 [−0,0087, +0,0249] |

NDCG@10 V per seed pada K = 0:
- Hybrid: 0,0503, 0,0503, 0,0495, 0,0550, 0,0549.
- Placebo: 0,0488, 0,0507, 0,0452, 0,0511, 0,0556.
- Tanpa kepribadian: 0,0446, 0,0467, 0,0426, 0,0478, 0,0454.

Recall kandidat tidak berubah (lihat run pertama).

### Catatan

- Setelah setiap mode disetel sendiri, selisih hybrid − placebo di V turun dari +0,0103 menjadi +0,0017 (K = 0), dan intervalnya kini memuat 0 di ketiga segmen. Jadi sebagian besar selisih pada run pertama berasal dari perbedaan penyetelan, bukan dari isi skor kepribadian. Pada satu seed (46), placebo K = 0 bahkan lebih tinggi dari hybrid.
- Semua mode kini sama-sama dioptimalkan di V, sehingga bias optimistisnya berlaku untuk semua mode. Angka V tetap bukan perkiraan AC11, karena V dipakai untuk memilih konfigurasi dan round.
- **Keterbatasan (tetap, tidak diubah):**
  - Ranker hybrid K = 0 nyaris tidak belajar: early stopping di 2–7 round untuk 4 dari 5 seed, dengan konfigurasi di tepi grid.
  - Recall kandidat gabungan untuk film relevan hanya 0,24–0,29.
- Uji belum dijalankan. Skrip uji sudah ditulis (`scripts/run_main_test.py`, lihat `docs/main_test.md`) dan menunggu commit Faisa.
