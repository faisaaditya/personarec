# AC1: uji hipotesis kepribadian vs selera film (19 Des 2026)

## Yang ditetapkan PRD

- Goal 1 dan AC1: hipotesis "kepribadian memprediksi selera film" diuji langsung di data Personality 2018, berdiri sendiri, sebelum model dibangun. Tidak ada ambang angka, dan hasilnya wajib ditulis, positif atau negatif.
- Catatan review: bias rating per pengguna dinormalisasi dulu, lalu pilihan implisit diuji terpisah dari deviasi rating. Normalisasi ini pilihan desain kita dan belum diverifikasi dari Karumur dkk. 2018.
- AC1 terpisah dari AC11. Kalau AC1 negatif tetapi AC11 positif, hal itu dilaporkan sebagai ketegangan.
- Kolom `is_personalized`, `enjoy_watching`, dan `predicted_rating_x` tidak dipakai. Rating 32M tidak dipakai.

## Keputusan (Faisa, 19 Des 2026; sebelum data AC1 dibaca)

Ke-13 pilihan disetujui apa adanya.

1. **Data:** hanya data latih, yaitu rating pengguna hangat dengan t < T (terdeduplikasi, `training_ratings(split)`). Rating cold start dan rating ≥ T tidak disentuh.
2. **Satuan:** 18 genre dari `movies.csv` 32M. IMAX (format, bukan isi) dan `(no genres listed)` tidak dipakai. Film multi-genre dihitung di setiap genrenya. Film D14 dan tag tidak dipakai.
3. **Pilihan implisit:** per pengguna dan genre, porsi film yang dirating pengguna itu yang termasuk genre tersebut.
4. **Deviasi rating:** per pengguna dan genre, rata-rata (rating − rata-rata rating pengguna). Sel dipakai hanya jika pengguna merating minimal 5 film di genre itu; jika kurang, sel dianggap kosong.
5. **Sifat:** lima skor apa adanya, di-z-score dengan pengguna analisis (pengguna latih). Tidak ada kovariat lain.
6. **Uji utama AC1:** dua uji omnibus permutasi, satu untuk pilihan implisit dan satu untuk deviasi rating. Statistiknya rata-rata R² regresi OLS (intersep + 5 sifat) atas 18 genre. Null: vektor 5 sifat dipermutasi antar pengguna. 10.000 permutasi, seed 42.
7. **Ukuran efek:** rata-rata R² teramati dikurangi rata-rata R² di bawah null.
8. **Rincian (deskriptif):** Spearman per sifat × genre × ukuran (5 × 18 × 2 = 180), interval bootstrap 95% (10.000, seed 42), p permutasi dengan koreksi Holm atas 180 sel.
9. **Definisi hasil (ditetapkan sebelum dijalankan):** positif jika setidaknya satu dari dua uji omnibus p < 0,05 setelah koreksi Holm atas dua uji itu. Selain itu negatif.
10. **Hasil negatif** ditulis sebagai "tidak ada bukti hubungan di data ini", dengan ukuran efek, interval, sel Spearman terbesar, dan efek terkecil yang bisa terdeteksi. Tidak ada uji tambahan atau perubahan ukuran setelah hasil terlihat.
11. **Konsekuensi:** AC1 tidak mengubah AC11 maupun aturan evaluasi, dan tidak memblokir generator kuis.
12. **Karumur dkk.:** tidak dibandingkan per sifat, karena isi paper belum diverifikasi selain abstraknya.
13. **Teknis:** numpy dan pandas saja, dengan tes sintetis. Keluaran hanya berisi agregat tanpa userid.

### Rincian penerapan (bukan aturan baru)

- **Film yang dipakai:** film yang dirating di data latih, ada di `movies.csv` 32M, dan punya minimal satu dari 18 genre. Film lain tidak masuk penyebut porsi (butir 3) maupun rata-rata pengguna (butir 4).
- **Rata-rata pengguna (butir 4)** dihitung dari film yang dipakai itu, untuk pengguna yang sama.
- **Pengguna analisis:** pengguna hangat yang punya minimal satu film terpakai di data latih.
- **Permutasi:** satu set 10.000 permutasi baris sifat (`default_rng(42)`) dipakai bersama untuk kedua uji omnibus dan p per sel Spearman. Kekosongan sel (butir 4) melekat pada pengguna, bukan pada sifat, jadi tidak ikut dipermutasi.
- **p permutasi** = (1 + jumlah null ≥ teramati) / (1 + 10.000). Untuk Spearman dipakai |ρ| (dua arah).
- **Bootstrap Spearman:** indeks resample pengguna analisis (`metrics.bootstrap_indices`, seed 42). Untuk sel deviasi, dipakai pengguna resample yang selnya terisi.
- **Efek terkecil yang terdeteksi:** kuantil 97,5% rata-rata R² null (ambang Holm terketat, α/2 untuk uji yang lebih kecil) dikurangi rata-rata R² null. Dilaporkan dalam satuan R² berlebih.
- **Peringkat Spearman:** rata-rata untuk nilai seri.

## Hasil (19 Des 2026)

Dijalankan dengan `scripts/run_ac1.py` (267 detik). Hasil lengkap ada di `data/processed/results_ac1_v6.json` (agregat tanpa userid, tidak masuk git). Hash `personality-data.csv`, `movies.csv`, dan `ratings.csv` cocok dengan PRD.

**Data.** Ada 1.430 pengguna analisis, yaitu pengguna hangat dengan rating latih. Satu pengguna latih lain hanya punya satu rating, untuk film di luar 18 genre, jadi tidak ikut. Dari 646.552 rating latih, 636.415 terpakai (98,4%).

### Uji omnibus (hasil AC1)

| Ukuran | Rata-rata R² teramati | Rata-rata R² null | Efek (R² berlebih) | Efek terkecil terdeteksi | p | p Holm |
| --- | --- | --- | --- | --- | --- | --- |
| Pilihan implisit (porsi genre) | 0,0218 | 0,0035 | +0,0183 | 0,0019 | 0,0001 | 0,0002 |
| Deviasi rating per genre | 0,0192 | 0,0052 | +0,0140 | 0,0022 | 0,0001 | 0,0002 |

**Hasil AC1: positif** menurut aturan yang ditetapkan sebelum dijalankan (butir 9). Kedua uji omnibus signifikan setelah Holm.

- **Resolusi p:** p = 0,0001 adalah batas bawah dengan 10.000 permutasi. Tidak satu pun dari 10.000 permutasi mencapai statistik teramati.
- **Besar efek:** kecil. Kepribadian menjelaskan rata-rata sekitar 1,4–1,8 poin persen varians per genre di atas kebetulan. R² per genre berkisar 0,003–0,045.
- **Jumlah pengguna per sel deviasi** (minimal 5 film): dari 373 (Film-Noir) sampai 1.425 (Drama).

### Rincian Spearman (deskriptif, 180 sel)

16 dari 180 sel signifikan setelah Holm. Batas bawah p Holm dengan 10.000 permutasi adalah 180 × 0,0001 = 0,018. |ρ| terbesar di semua sel adalah 0,189.

| Ukuran | Sifat | Genre | n | ρ [95%] | p Holm |
| --- | --- | --- | --- | --- | --- |
| deviasi | agreeableness | Children | 1.141 | +0,189 [0,133, 0,245] | 0,018 |
| deviasi | agreeableness | Adventure | 1.390 | +0,171 [0,118, 0,223] | 0,018 |
| porsi | agreeableness | Romance | 1.430 | +0,159 [0,107, 0,211] | 0,018 |
| porsi | agreeableness | Thriller | 1.430 | −0,153 [−0,203, −0,102] | 0,018 |
| deviasi | agreeableness | Fantasy | 1.289 | +0,145 [0,092, 0,197] | 0,018 |
| porsi | agreeableness | Crime | 1.430 | −0,143 [−0,193, −0,093] | 0,018 |
| porsi | emotional_stability | Action | 1.430 | +0,137 [0,086, 0,187] | 0,018 |
| deviasi | agreeableness | Crime | 1.349 | −0,129 [−0,180, −0,077] | 0,018 |
| deviasi | agreeableness | Animation | 1.148 | +0,125 [0,067, 0,184] | 0,034 |
| porsi | emotional_stability | War | 1.430 | +0,125 [0,071, 0,176] | 0,018 |
| porsi | agreeableness | Musical | 1.430 | +0,122 [0,071, 0,173] | 0,018 |
| porsi | emotional_stability | Western | 1.430 | +0,116 [0,064, 0,167] | 0,018 |
| porsi | agreeableness | Mystery | 1.430 | −0,108 [−0,159, −0,056] | 0,018 |
| deviasi | conscientiousness | Mystery | 1.220 | −0,105 [−0,162, −0,047] | 0,050 |
| deviasi | conscientiousness | Adventure | 1.390 | +0,105 [0,052, 0,157] | 0,050 |
| deviasi | emotional_stability | Action | 1.400 | +0,104 [0,051, 0,157] | 0,034 |

Agreeableness muncul di 10 dari 16 sel, emotional stability di 4, dan conscientiousness di 2. Openness dan extraversion tidak punya sel yang signifikan setelah Holm.

### Catatan

- Hasil positif ini berarti ada hubungan yang terdeteksi di data latih, dan hubungannya lemah. Ini bukan klaim sebab-akibat, dan bukan klaim psikologis tentang pengguna (Non-goals).
- AC1 tidak mengubah AC11 (butir 11). AC1 positif tidak menjamin hybrid lebih baik dari placebo. Begitu juga sebaliknya: kalau AC11 nanti negatif, itu dilaporkan sebagai ketegangan dengan AC1.
- Tanpa kovariat (butir 5), porsi genre bisa ikut menangkap perbedaan aktivitas pengguna. Ini dicatat sebagai keterbatasan, bukan diuji ulang.
- Tidak ada uji tambahan dan tidak ada perubahan ukuran setelah hasil terlihat. Perbandingan per sifat dengan Karumur dkk. tidak dilakukan (butir 12).
