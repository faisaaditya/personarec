# Uji utama (19 Des 2026)

Izin Faisa: "Lanjut uji utama", lalu "Sudah commit, jalankan". Skrip di-commit di 2ab2fd1 dan dijalankan **sekali** pada 19 Des 2026 (sekitar 2 menit). Hasil agregat ada di `data/processed/results_main_test_v6.json`, tanpa userid dan tidak masuk git. Tidak ada penyetelan ulang atau run ulang.

## Pengaman

`scripts/run_main_test.py` memeriksa tiga hal sebelum membaca rating atau data uji:

1. Jika `data/processed/results_main_test_v6.json` atau penanda `data/processed/main_test_v6.started` sudah ada, skrip berhenti. Uji hanya boleh dijalankan sekali. Penanda dibuat tepat sebelum data dibaca. Jika run gagal di tengah, penanda tetap ada, dan Faisa yang memutuskan langkah berikutnya.
2. `hybrid.verify_frozen(configs/hybrid_frozen.json)`: file beku ter-commit, working tree bersih, dan 62 hash cocok.
3. Hash input mentah cocok dengan PRD.

Karena working tree harus bersih, skrip ini, `src/personarec/final_eval.py`, dan tesnya harus di-commit lebih dulu. Ketiga file itu bukan file yang di-hash, jadi file beku tidak berubah.

## Yang dijalankan (tanpa penyetelan)

- Generator di-fit ulang pada seluruh data latih (t < T, pengguna hangat), sesuai butir 8. Peta kepribadian dan permutasi placebo per seed sama dengan validasi.
- 45 ranker beku dimuat dari `data/processed/hybrid_v6/`. Untuk tiap segmen dan seed, mode hybrid, placebo, dan tanpa kepribadian masing-masing memakai model miliknya.
- Kueri uji:
  - K = 0 tanpa riwayat.
  - K = 5 dengan riwayat lima rating konteks.
  - Hangat dengan riwayat rating latih. Generator kuis mengeluarkan diri sendiri dari tetangga.
  - Film yang dikeluarkan mengikuti aturan D18 dari set evaluasi.
  - Target tidak diberikan ke ranker.
- Popularity di-fit pada data latih. Skrip berhenti jika NDCG@10 popularity tidak sama persis dengan `results_popularity_v6.json` di keenam sel (selisih di atas 1e-12).
- Setiap daftar harus berisi tepat 10 film unik, tanpa film yang dikeluarkan.

## Laporan

1. **AC11 (uji utama):** hybrid − placebo, K = 0, semua item, NDCG@10. NDCG per pengguna dirata-rata atas 5 seed. Bootstrap berpasangan 10.000 kali, seed 42, interval persentil 95%. Lulus jika batas bawah > 0. Angka per seed dilaporkan sebagai informasi.
2. **Pendukung PRD:** hybrid − {placebo, tanpa kepribadian, popularity} × {K = 0, K = 5, hangat} × {semua item, item terlihat}. Setiap sel memakai NDCG@10, Recall@10, dan HR@10. Totalnya 54 interval; satu di antaranya AC11, jadi 53 eksploratif. Nilai mutlak semua metrik sekunder (NDCG dan HR @3/5/10, Recall@10, MAP@10) juga dilaporkan.
3. **Sensitivitas sebelum dan sesudah T (PRD, AC2):** baris uji cold start dipisah t < T dan t ≥ T. Pengguna eligible per bagian jika punya minimal satu film relevan di bagian itu. Daftar rekomendasinya sama. Untuk K = 0 dan K = 5, semua item, NDCG@10, dihitung hybrid − popularity dan hybrid − placebo. Totalnya 8 interval.
4. **Generator kuis di uji cold start** (evaluasi yang ditunda dari `docs/quiz_candidates.md`, butir 10): kuis (k = 100) − placebo-kuis dan kuis − popularity, untuk semua item dan item terlihat, dengan NDCG@10, Recall@10, dan HR@10. Placebo-kuis memakai 5 seed (42–46), dirata-rata per pengguna. Totalnya 12 interval. Jumlah daftar yang diisi popularity juga dilaporkan.
5. **Recall kandidat di uji (AC6):** per sumber dan gabungan, per segmen, dengan kepribadian asli dan semua item.

## Rincian penerapan yang perlu dicek Faisa sebelum commit

Ini bukan ambang baru, tetapi PRD tidak merinci cara menghitungnya:

- **p-value untuk Holm.** PRD menyebut Holm untuk interval eksploratif, tetapi interval bootstrap tidak punya p-value. Skrip memakai p dua sisi dari distribusi bootstrap yang sama dengan interval: 2 × min(porsi rata-rata ≤ 0, porsi ≥ 0), maksimal 1. Dengan cara ini, p < 0,05 setara dengan interval 95% yang tidak memuat 0.
- **Satu keluarga Holm.** Semua interval eksploratif masuk satu keluarga, mengikuti kalimat PRD bahwa koreksi berlaku untuk semua interval eksploratif. Jumlahnya 53 + 8 + 12 = 73. AC11 tidak termasuk dan tidak dikoreksi.
- **Generator kuis** hanya dievaluasi pada uji cold start. Pada K = 0 dan K = 5 hasilnya identik, karena generator hanya memakai kepribadian. Ini mengikuti desain validasinya, yang memakai pengguna pseudo-cold.

Keputusan Faisa: kedua cara hitung di atas dipakai apa adanya, sebelum run.

## Hasil (19 Des 2026, run tunggal)

Pengaman lolos: 62 hash cocok, file beku ter-commit, dan working tree bersih. Popularity mereproduksi keenam angka uji sebelumnya.

### AC11 (uji utama): TIDAK LULUS

Hybrid − placebo, cold start K = 0, semua item, NDCG@10, n = 324:

**−0,0010 [−0,0057, +0,0037]**

Batas bawah interval tidak di atas 0. Selisihnya juga negatif.

| Seed | 42 | 43 | 44 | 45 | 46 |
| --- | --- | --- | --- | --- | --- |
| Hybrid | 0,0315 | 0,0363 | 0,0349 | 0,0308 | 0,0284 |
| Placebo | 0,0353 | 0,0321 | 0,0335 | 0,0324 | 0,0337 |

Angka per seed hanya informasi. Hybrid lebih tinggi pada 2 dari 5 seed.

### Pendukung (eksploratif; tidak ada yang signifikan setelah Holm)

Holm atas 73 interval. p_Holm terkecil 0,131, jadi **tidak ada satu pun interval eksploratif yang signifikan setelah koreksi**. Interval di tabel tidak dikoreksi.

NDCG@10 per model (rata-rata per pengguna atas 5 seed):

| Sel | n | Hybrid | Placebo | Tanpa kepribadian | Popularity |
| --- | --- | --- | --- | --- | --- |
| K = 0, semua | 324 | 0,0324 | 0,0334 | 0,0312 | 0,0254 |
| K = 0, terlihat | 274 | 0,0417 | 0,0427 | 0,0402 | 0,0318 |
| K = 5, semua | 324 | 0,0346 | 0,0333 | 0,0323 | 0,0254 |
| K = 5, terlihat | 274 | 0,0448 | 0,0430 | 0,0416 | 0,0318 |
| Hangat, semua | 869 | 0,0190 | 0,0176 | 0,0183 | 0,0217 |
| Hangat, terlihat | 667 | 0,0277 | 0,0262 | 0,0267 | 0,0321 |

Selisih NDCG@10 (interval 95% tanpa koreksi; semua p_Holm ≥ 0,8):

| Sel | Hybrid − placebo | Hybrid − tanpa kepribadian | Hybrid − popularity |
| --- | --- | --- | --- |
| K = 0, semua | −0,0010 [−0,0057, +0,0037] (AC11) | +0,0012 [−0,0038, +0,0065] | +0,0070 [−0,0006, +0,0147] |
| K = 0, terlihat | −0,0011 [−0,0069, +0,0051] | +0,0014 [−0,0053, +0,0086] | +0,0099 [−0,0001, +0,0200] |
| K = 5, semua | +0,0013 [−0,0034, +0,0063] | +0,0023 [−0,0027, +0,0077] | +0,0092 [+0,0017, +0,0170] |
| K = 5, terlihat | +0,0019 [−0,0041, +0,0080] | +0,0032 [−0,0032, +0,0101] | +0,0130 [+0,0029, +0,0237] |
| Hangat, semua | +0,0014 [−0,0011, +0,0039] | +0,0007 [−0,0022, +0,0037] | −0,0028 [−0,0086, +0,0028] |
| Hangat, terlihat | +0,0015 [−0,0022, +0,0053] | +0,0009 [−0,0034, +0,0053] | −0,0044 [−0,0136, +0,0039] |

**Interval tanpa koreksi yang tidak memuat 0** (tidak satu pun bertahan setelah Holm):
- Hybrid − popularity:
  - NDCG@10 untuk K = 5, semua item dan item terlihat.
  - Recall@10 untuk K = 5, semua item: +0,0137 [+0,0007, +0,0265].
  - HR@10 pada keempat sel cold start, dari +0,0321 sampai +0,0431 (p_Holm terkecil 0,131).
- Hybrid − placebo, HR@10 hangat, semua item: +0,0085 [+0,0002, +0,0173].
- Kasus di batas: hybrid − placebo HR@10 hangat untuk item terlihat (+0,0111) dan kuis − popularity HR@10 (cold start, kedua versi) punya batas bawah tepat 0 (untuk yang pertama, 1e-18, sisa pembulatan). Ketiganya tidak dihitung "di atas 0".

**AC2** (hybrid lebih baik dari popularity, cold start, NDCG@10):
- K = 0: interval memuat 0.
- K = 5: interval di atas 0 tanpa koreksi, tetapi tidak setelah Holm (p_Holm 0,80 untuk semua item).

Pada segmen hangat, hybrid lebih rendah dari popularity, dengan interval memuat 0.

### Sensitivitas sebelum dan sesudah T (cold start, semua item, NDCG@10)

| Bagian | n | Hybrid | Placebo | Popularity | Hybrid − popularity | Hybrid − placebo |
| --- | --- | --- | --- | --- | --- | --- |
| K = 0, sebelum T | 103 | 0,0471 | 0,0545 | 0,0419 | +0,0052 [−0,0105, +0,0217] | −0,0074 [−0,0172, +0,0023] |
| K = 0, sesudah T | 231 | 0,0247 | 0,0239 | 0,0175 | +0,0072 [−0,0016, +0,0160] | +0,0008 [−0,0038, +0,0057] |
| K = 5, sebelum T | 103 | 0,0503 | 0,0518 | 0,0419 | +0,0084 [−0,0067, +0,0241] | −0,0014 [−0,0104, +0,0069] |
| K = 5, sesudah T | 231 | 0,0264 | 0,0248 | 0,0175 | +0,0089 [+0,0001, +0,0180] | +0,0016 [−0,0031, +0,0069] |

Seorang pengguna bisa masuk kedua bagian, jadi 103 + 231 > 324. Semua p_Holm = 1. Angka mutlak pada bagian sebelum T lebih tinggi, sesuai keterbatasan PRD: data latih lebih baru dari baris uji itu.

### Generator kuis di uji cold start

| Versi | n | Kuis | Placebo-kuis | Popularity | Kuis − placebo | Kuis − popularity |
| --- | --- | --- | --- | --- | --- | --- |
| Semua | 324 | 0,0263 | 0,0270 | 0,0254 | −0,0007 [−0,0046, +0,0032] | +0,0009 [−0,0040, +0,0059] |
| Terlihat | 274 | 0,0338 | 0,0335 | 0,0318 | +0,0002 [−0,0050, +0,0055] | +0,0020 [−0,0045, +0,0083] |

Tidak ada daftar yang diisi popularity. Semua p_Holm = 1.

### Recall kandidat di uji (AC6, semua item, kepribadian asli)

| Segmen | Popularity | ItemKNN | Konten | Kuis | Gabungan |
| --- | --- | --- | --- | --- | --- |
| K = 0 | 0,124 | – | – | 0,125 | 0,151 |
| K = 5 | 0,124 | 0,059 | 0,019 | 0,125 | 0,172 |
| Hangat | 0,086 | 0,084 | 0,016 | 0,093 | 0,139 |

Recall kandidat di uji lebih rendah dari V (0,24–0,29). Lebih dari 83% film relevan uji tidak masuk kandidat sama sekali.

### Bacaan

- Uji utama yang didaftarkan sebelumnya tidak menunjukkan bahwa skor kepribadian asli lebih baik dari placebo pada K = 0. Pada K = 0, hasil hybrid tidak dapat dibedakan dari model dengan sifat yang dipermutasi.
- Hybrid lebih tinggi dari popularity di cold start (sekitar +0,007 sampai +0,013 NDCG@10). Pola sama muncul untuk placebo dan mode tanpa kepribadian, jadi kenaikan itu berasal dari pipeline (ranker dan fitur film), bukan dari kepribadian. Kenaikan ini juga tidak signifikan setelah Holm.
- **Ketegangan dengan AC1 (wajib dilaporkan, PRD):** AC1 positif di data latih, dengan efek kecil (R² rata-rata sekitar 0,02). Di uji, informasi itu tidak menghasilkan perbaikan rekomendasi yang terukur.
- Keterbatasan yang sudah dicatat tetap berlaku: ranker K = 0 nyaris tidak belajar, dan recall kandidat rendah.
- AC10 masih ditunda. Hasil ini tidak boleh dipakai untuk menyetel ulang atau menjalankan ulang uji.
