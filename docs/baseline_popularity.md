# Baseline popularity (19 Des 2026)

## Sudah dikerjakan

- `src/personarec/evaluation.py`: set evaluasi per segmen (`warm`, `cold_k0`, `cold_k5`). Isinya uji 5 rating terakhir, film yang dikeluarkan dari kandidat (aturan 6 / D18), item terlihat, eligibility dua versi, dan pengaman data latih (`training_ratings`: hanya rating hangat dengan t < T, tanpa pengguna cold start).
- Pada data asli (rating terdeduplikasi + split beku):

| Segmen | Pengguna uji | Eligible (semua item) | Eligible (item terlihat) | PRD |
| --- | --- | --- | --- | --- |
| Hangat | 1.030 | 869 | 667 | 869 / 667 |
| Cold start K = 0 | 364 | 324 | 274 | 324 / 274 |
| Cold start K = 5 | 364 | 324 | 274 | 324 / 274 |

- Data latih: 646.552 rating, 1.431 pengguna hangat, 24.137 film. Tidak ada film uji yang termasuk film yang dikeluarkan dari kandidat.


## Keputusan (Faisa, 19 Des 2026; diambil sebelum angka metrik dihitung)

PRD tidak menjelaskan enam hal berikut. Semuanya diputuskan sebelum ada angka metrik yang dihitung.

1. **Skor popularity:** jumlah rating per film di data latih (rating hangat dengan t < T, terdeduplikasi). Seri dipecah menurut movieId menaik.
2. **NDCG@K:** gain = rating untuk kelima film uji (termasuk yang < 4); film lain gain 0. Diskon log2(posisi + 1), posisi mulai 1. IDCG dari rating uji pengguna itu, diurutkan menurun, dipotong di K.
3. **Versi item terlihat:** film uji yang tidak terlihat di latih dibuang dari uji (relevansi dan gain). Kandidat tetap semua film.
4. **Bootstrap:** 10.000 resample pengguna dengan pengembalian, interval persentil 95%, seed 42 (`np.random.default_rng(42)`). Untuk perbandingan: berpasangan, yaitu indeks resample yang sama untuk kedua model.
5. **Metrik sekunder:** Recall@K = film relevan di top-K ÷ film relevan di uji; HR@K = 1 jika ada film relevan di top-K; MAP@10 = jumlah precision@k pada posisi relevan ÷ min(jumlah relevan, 10).
6. **Katalog "semua film":** 35.196 movieId Personality 2018 (dari rating terdeduplikasi). Kandidat per pengguna = katalog dikurangi film yang dirating di luar 5 uji.

Ditunda (juga disetujui): evaluasi 99 negatif (D19) dikerjakan bersama AC4, dan koreksi Holm diterapkan setelah ada perbandingan model.

Metrik dihitung hanya pada pengguna eligible versi yang bersangkutan. Pengguna eligible punya minimal satu film relevan di uji, jadi Recall dan MAP tidak pernah dibagi nol.

## Hasil baseline popularity (19 Des 2026)

Dijalankan dengan `scripts/run_popularity.py` pada rating terdeduplikasi dan split v6 beku (hash `cff0a085…`). Data latih: 646.552 rating hangat dengan t < T. Bootstrap: 10.000 resample, persentil 95%, seed 42; indeks resample yang sama dipakai untuk semua metrik dalam satu baris. Hasil lengkap ada di `data/processed/results_popularity_v6.json` (tidak masuk git).

Nilai ditulis sebagai rata-rata per pengguna [interval 95%]. Kolom "Film unik" adalah jumlah film berbeda di semua daftar top-10 (catalog coverage = film unik ÷ 35.196).

| Segmen | Versi | Pengguna | NDCG@10 | Recall@10 | HR@10 | MAP@10 | Film unik |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Hangat | semua item | 869 | 0,0217 [0,0163, 0,0277] | 0,0278 [0,0200, 0,0362] | 0,0621 [0,0472, 0,0783] | 0,0125 [0,0080, 0,0177] | 257 |
| Hangat | item terlihat | 667 | 0,0321 [0,0240, 0,0413] | 0,0459 [0,0334, 0,0601] | 0,0810 [0,0615, 0,1019] | 0,0209 [0,0135, 0,0295] | 218 |
| Cold start K = 0 | semua item | 324 | 0,0254 [0,0166, 0,0355] | 0,0312 [0,0185, 0,0459] | 0,0710 [0,0432, 0,0988] | 0,0138 [0,0068, 0,0223] | 173 |
| Cold start K = 0 | item terlihat | 274 | 0,0318 [0,0213, 0,0441] | 0,0421 [0,0251, 0,0613] | 0,0839 [0,0511, 0,1168] | 0,0173 [0,0089, 0,0277] | 144 |
| Cold start K = 5 | semua item | 324 | 0,0254 [0,0166, 0,0355] | 0,0312 [0,0185, 0,0459] | 0,0710 [0,0432, 0,0988] | 0,0138 [0,0068, 0,0223] | 173 |
| Cold start K = 5 | item terlihat | 274 | 0,0318 [0,0213, 0,0441] | 0,0421 [0,0251, 0,0613] | 0,0839 [0,0511, 0,1168] | 0,0173 [0,0089, 0,0277] | 144 |

Pembanding Lu dan Kan (rata-rata saja):

| Segmen | Versi | NDCG@3 | NDCG@5 | NDCG@10 | HR@3 | HR@5 | HR@10 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Hangat | semua item | 0,0165 | 0,0170 | 0,0217 | 0,0311 | 0,0449 | 0,0621 |
| Hangat | item terlihat | 0,0221 | 0,0256 | 0,0321 | 0,0405 | 0,0585 | 0,0810 |
| Cold start (K = 0 dan 5) | semua item | 0,0201 | 0,0187 | 0,0254 | 0,0401 | 0,0463 | 0,0710 |
| Cold start (K = 0 dan 5) | item terlihat | 0,0240 | 0,0229 | 0,0318 | 0,0474 | 0,0547 | 0,0839 |

Catatan:

- Jumlah pengguna eligible sama dengan PRD (869 / 667, 324 / 274). Skrip berhenti jika tidak sama.
- **Cold start K = 0 dan K = 5 identik**, sesuai dugaan: popularity tidak memakai konteks, dan film yang dikeluarkan dari kandidat sama di kedua segmen.
- **NDCG@5 bisa lebih kecil dari NDCG@3**, karena IDCG ikut naik ketika lebih banyak film uji masuk perhitungan ideal (gain = rating untuk kelima film uji).
- **Cek silang:** NDCG@10 dan HR@10 dihitung ulang dengan implementasi terpisah, dan hasilnya sama sampai 6 desimal untuk hangat dan cold start, kedua versi.
- **Belum dihitung:** porsi long-tail (PRD tidak mendefinisikan ambangnya), recall kandidat per sumber (baru relevan untuk pipeline two-stage), dan interval Holm (belum ada perbandingan).
- Angka ini baru baseline. Belum ada uji AC yang dijalankan.

## Pertanyaan yang dijawab keputusan di atas (arsip)

1. **Skor popularity.** PRD tidak mendefinisikannya. Pilihan: jumlah rating di latih; jumlah rating relevan (≥ 4) di latih; atau rata-rata rating dengan dukungan minimum (yang terakhir butuh ambang baru). Juga perlu aturan pemecah seri, misalnya movieId menaik.
2. **Gain NDCG.** PRD menulis "NDCG memakai rating sebagai gain". Belum jelas apakah gain = rating untuk kelima film uji (termasuk yang < 4), gain = rating hanya untuk film relevan (lainnya 0), atau 2^rating − 1. Diskon log2(posisi + 1) dan IDCG dari film uji juga perlu ditetapkan.
3. **Versi "item terlihat".** Eligibility sudah jelas. Untuk metrik belum jelas apakah film uji yang tidak terlihat dibuang dari uji saja (kandidat tetap semua film), atau kandidat juga dibatasi ke item terlihat. Hasil popularity sama di kedua pilihan, karena film tak terlihat bernilai 0, tetapi model lain akan berbeda.
4. **Bootstrap.** PRD menetapkan 95% dan resampling berpasangan per pengguna (AC11). Jumlah resample, metode interval (persentil atau lainnya), dan seed belum ditetapkan.
5. **Definisi metrik sekunder.** Recall@10 = jumlah film relevan di top-10 ÷ jumlah film relevan di uji; HR@10 = minimal satu film relevan di top-10; MAP@10 dengan pembagi min(jumlah relevan, 10). Ini definisi umum, tetapi belum tertulis di PRD.
6. **Katalog "semua film".** Kemungkinan: 35.196 film Personality 2018, atau hanya film di latih. Tidak mengubah top-10 popularity, tetapi berpengaruh pada coverage dan pada model lain.

Catatan, bukan pertanyaan:

- Untuk popularity, K = 0 dan K = 5 memberi daftar yang sama, karena konteks K = 5 hanya dipakai lewat aturan pengecualian, dan aturan itu sudah memakai semua rating pengguna di luar uji.
- Holm tidak relevan untuk popularity sendiri, karena belum ada perbandingan.
- Evaluasi 99 negatif (D19) hanya dipakai AC4 (kepribadian vs placebo, split leave-last-out terpisah), bukan baseline popularity. Universe "film yang tidak dirating pengguna itu" juga belum ditetapkan. Usulan: dikerjakan bersama AC4.
