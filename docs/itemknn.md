# ItemKNN (19 Des 2026)

## Keputusan (Faisa, 19 Des 2026; sebelum angka ItemKNN dihitung)

ItemKNN dibuat baru di repo ini, tidak memakai kode atau konfigurasi skripsi, karena skripsi memakai dataset dan protokol sekuensial yang berbeda. Implementasi yang sama dipakai sebagai generator kandidat CF (Arsitektur butir 3) dan sebagai pembanding hangat (AC3).

1. **Kemiripan:** cosine pada interaksi biner (sudah merating atau belum), dihitung hanya dari data latih (rating hangat dengan t < T, terdeduplikasi).
2. **Skor:** biner. Untuk setiap film di riwayat pengguna, ambil k tetangganya (kemiripan > 0). Skor kandidat = jumlah kemiripan dari film-film riwayat yang menyertakannya sebagai tetangga (gaya Deshpande dan Karypis).
3. **Jumlah tetangga k:** dipilih dari {20, 50, 100, 200}, tanpa shrinkage dan tanpa ambang dukungan minimum.
4. **Pemecah seri:** skor menurun, lalu movieId menaik. Ini berlaku juga untuk urutan tetangga.
5. **Pemilihan k:** validasi temporal di dalam data latih saja.
   - T_val = kuantil 80% timestamp latih (dibulatkan ke bawah ke detik).
   - Fit pada t < T_val. Validasi pada 5 rating terakhir dengan T_val ≤ t < T.
   - Kandidat validasi tidak mencakup film yang sudah dirating pengguna di latih di luar 5 uji validasi. Rating ≥ T tidak dipakai sama sekali.
   - Kriteria: NDCG@10, versi semua item, pengguna eligible validasi. Jika seri, dipilih k terkecil.
   - Setelah itu fit ulang pada seluruh latih, lalu evaluasi pada uji satu kali.
6. **Riwayat saat inferensi:** hangat memakai rating sebelum T saja. Cold start K = 5 memakai 5 rating konteks saja. Rating lain hanya dipakai untuk mengecualikan kandidat (D18).
7. **Cold start K = 0:** "tidak berlaku", tanpa fallback popularity.
8. **Daftar kurang dari 10:** sisanya diisi dengan urutan popularity dari data fit yang sama. Jumlah pengguna yang daftarnya diisi dilaporkan.
9. **Dependensi:** numpy dan pandas saja. Kemiripan dihitung per blok film.

Perbandingan ItemKNN vs popularity bersifat eksploratif: bukan salah satu pembanding yang didaftarkan di PRD, dan tidak dipakai untuk AC.

## Hasil (19 Des 2026)

Dijalankan dengan `scripts/run_itemknn.py`, sekitar 80 detik. Hasil lengkap ada di `data/processed/results_itemknn_v6.json` (tidak masuk git).

### Pemilihan k (hanya data latih)

T_val = 2015-06-25 16:29:41. Ada 613 pengguna eligible validasi (minimal satu film relevan di 5 uji validasi).

| k | NDCG@10 validasi | Pengguna dengan pengisi popularity |
| --- | --- | --- |
| 20 | 0,0265 | 0 |
| 50 | 0,0258 | 0 |
| 100 | 0,0232 | 0 |
| 200 | 0,0203 | 0 |

**k terpilih: 20.** k = 20 adalah nilai terkecil di grid, dan NDCG validasi naik terus saat k mengecil. Jadi optimum mungkin berada di bawah 20. **Keputusan Faisa (19 Des 2026): k = 20 dipakai apa adanya, grid tidak diperluas.** Grid sengaja tidak diperluas karena angka uji sudah terlihat. Memilih ulang k setelah itu berarti uji dipakai dua kali. Konsekuensinya, nilai terbaik k mungkin berada di bawah 20, dan ini dicatat sebagai keterbatasan ItemKNN di proyek ini.

### Uji (evaluasi satu kali, k = 20, fit pada seluruh latih)

Rata-rata per pengguna, dengan interval 95% untuk NDCG@10. Cold start K = 0: tidak berlaku.

| Segmen | Versi | Pengguna | NDCG@10 | Recall@10 | HR@10 | MAP@10 | Pengguna diisi popularity | Film unik |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Hangat | semua item | 869 | 0,0209 [0,0159, 0,0265] | 0,0269 | 0,0667 | 0,0117 | 0 | 357 |
| Hangat | item terlihat | 667 | 0,0308 [0,0233, 0,0392] | 0,0430 | 0,0870 | 0,0186 | 0 | 314 |
| Cold start K = 5 | semua item | 324 | 0,0197 [0,0123, 0,0289] | 0,0325 | 0,0710 | 0,0109 | 44 | 699 |
| Cold start K = 5 | item terlihat | 274 | 0,0243 [0,0153, 0,0355] | 0,0392 | 0,0839 | 0,0131 | 34 | 596 |

### ItemKNN − popularity (eksploratif, bootstrap berpasangan, tanpa koreksi berganda)

| Segmen | Versi | Δ NDCG@10 | Δ Recall@10 | Δ HR@10 |
| --- | --- | --- | --- | --- |
| Hangat | semua item | -0,0009 [-0,0049, +0,0031] | -0,0009 [-0,0076, +0,0060] | +0,0046 [-0,0081, +0,0184] |
| Hangat | item terlihat | -0,0013 [-0,0078, +0,0050] | -0,0029 [-0,0148, +0,0087] | +0,0060 [-0,0105, +0,0225] |
| Cold start K = 5 | semua item | -0,0057 [-0,0110, -0,0007] | +0,0012 [-0,0100, +0,0133] | +0,0000 [-0,0247, +0,0247] |
| Cold start K = 5 | item terlihat | -0,0075 [-0,0144, -0,0011] | -0,0029 [-0,0195, +0,0135] | +0,0000 [-0,0292, +0,0292] |

Catatan:

- **Hangat:** ItemKNN dan popularity praktis setara. Semua interval selisih memuat 0. ItemKNN merekomendasikan lebih banyak film berbeda (357 vs 257 pada versi semua item).
- **Cold start K = 5:** NDCG@10 ItemKNN lebih rendah dari popularity, dan intervalnya tidak memuat 0 (tanpa koreksi berganda). Recall dan HR setara. Dengan hanya 5 film konteks, 44 dari 324 pengguna (versi semua item) mendapat daftar yang sebagian diisi popularity. Ini terjadi karena tetangga dari 5 film itu banyak yang sudah dirating pengguna, jadi dikeluarkan menurut D18.
- Hasil ini eksploratif, bukan bagian AC. Koreksi Holm belum diterapkan.
- **Cek:** tetangga ItemKNN untuk 6 film (5 acak dan film yang paling banyak dirating) dihitung ulang dengan pandas secara terpisah, dan hasilnya sama, termasuk urutan seri. Tes sintetis mencakup cosine yang dihitung tangan, pemecah seri, pemotongan k, pengisi popularity, kesamaan hasil antar ukuran blok, dan kebocoran (fit dan validasi hanya membaca data latih).
