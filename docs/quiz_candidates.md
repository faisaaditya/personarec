# Kandidat dari profil kuis kepribadian (19 Des 2026)

## Yang ditetapkan PRD

- Arsitektur butir 3: generator "kandidat dari profil kuis". Metodenya tidak disebut.
- Model kepribadian hanya dilatih pada pengguna latih (Split 7, AC5). Cold start K = 0 hanya melihat skor kepribadian.
- Placebo: skor kepribadian dipermutasi antar pengguna, sekali per seed, dipakai di latih dan inferensi untuk ketiga segmen. Jumlah seed sama dengan model utama.
- Mode tanpa kepribadian: generator kuis dibuang, dan ada tes bahwa skornya absen.
- AC11 (uji utama): hybrid vs hybrid-placebo, K = 0, semua item, NDCG@10.
- D12 dan AC10: 3 tingkat per sifat untuk demo, diukur kemudian.
- AC1 sudah dikerjakan lebih dulu, dengan hasil positif tetapi efek kecil (`docs/ac1.md`).

## Keputusan (Faisa, 19 Des 2026; sebelum kode ditulis)

Rencana butir 2–12 disetujui apa adanya.

2. **Metode:** kNN kepribadian. Film yang disukai tetangga yang kepribadiannya mirip.
3. **Jarak:** Euclidean pada lima skor yang di-z-score dengan rata-rata dan simpangan baku pengguna latih.
4. **Tetangga:** pengguna hangat dengan rating latih (t < T). Untuk pengguna hangat, dirinya sendiri dikeluarkan.
5. **Skor film:** jumlah tetangga yang memberi rating ≥ 4 di data latih, bobot biner. Seri dipecah movieId menaik. Daftar yang kurang dari 10 diisi popularity, dan jumlahnya dilaporkan.
6. **k:** dari {10, 50, 100, 200, 500}, lewat validasi. Jika seri, dipilih k terkecil.
7. **Validasi pseudo-cold** di dalam data latih: 20% pengguna hangat (seed 42) dijadikan pseudo-cold. Targetnya 5 rating terakhir mereka sebelum T. Tetangga diambil dari 80% sisanya (t < T). Kriteria NDCG@10, versi semua item. Pengguna cold start dan rating ≥ T tidak disentuh.
8. **Segmen:** generator kuis memakai kepribadian saja di semua segmen. Rating konteks K = 5 hanya untuk generator CF dan konten, ranker, dan D18.
9. **Placebo:** permutasi seluruh vektor 5 sifat antar 1.819 pengguna eligible. Seed menjadi parameter; jumlah seed diputuskan di tahap ranker.
10. **Data uji: ditunda.** Langkah ini hanya melaporkan angka validasi (kuis vs placebo vs popularity pada pengguna pseudo-cold). Evaluasi uji generator dijalankan bersama hybrid yang sudah dibekukan, supaya AC11 tidak terintip.
11. **Skor kontinu** sekarang. Pembulatan 3 tingkat diukur di AC10.
12. **Tes sintetis:** tanpa rating cold start atau ≥ T saat fit, permutasi placebo konsisten di latih dan inferensi, mode tanpa kepribadian tanpa skor kuis, dan diri sendiri bukan tetangga.

### Rincian penerapan (bukan aturan baru; meniru aturan PRD untuk cold start)

- **Pemilihan pseudo-cold:** dari 1.431 pengguna hangat yang punya rating latih, dengan cara yang sama seperti split v6. userid diurutkan menaik, lalu `default_rng(42).choice(n, round(0,2 n))`.
- **Rating pseudo-cold:** rating latih mereka (t < T) diurutkan (t, movieId). Uji validasi adalah 5 rating terakhir. Film lain yang mereka rating dikeluarkan dari kandidat (D18). Rating mereka tidak masuk kumpulan tetangga, popularity, atau statistik z-score.
- **Eligibility validasi** mengikuti aturan cold start PRD: minimal 15 rating (di sini rating latih) dan minimal satu film relevan (≥ 4) di 5 uji validasi. Jumlah pseudo-cold yang tidak eligible dilaporkan.
- **Seri jarak:** tetangga diurutkan menurut jarak menaik, lalu userid menaik.
- **Placebo di validasi:** permutasi yang sama (1.819 pengguna eligible, seed 42) dipakai untuk tetangga dan pengguna pseudo-cold. Hanya vektor kepribadian yang dipermutasi, tidak ada rating cold start yang dibaca.
- **Popularity di validasi:** di-fit pada rating kumpulan tetangga (80%), sama seperti pengisi daftar.
- **Perbandingan validasi:** kuis (k terpilih) vs placebo (seed 42, k sama) vs popularity, dengan bootstrap berpasangan (10.000, seed 42). Eksploratif, dan bukan AC11.

## Hasil validasi (19 Des 2026; data uji tidak disentuh)

Dijalankan dengan `scripts/run_quiz_validation.py` (7 detik). Hasil ada di `data/processed/results_quiz_validation_v6.json` (agregat, tidak masuk git).

**Populasi.**
- Pseudo-cold: 286 dari 1.431 pengguna latih. 284 di antaranya punya ≥ 15 rating latih.
- Eligible: 241 (semua item) dan 239 (item terlihat).
- Kumpulan tetangga: 1.145 pengguna.

### Pemilihan k

| k | NDCG@10 validasi (semua item) | Pengguna diisi popularity |
| --- | --- | --- |
| 10 | 0,0248 | 0 |
| 50 | 0,0438 | 0 |
| **100** | **0,0485** | 0 |
| 200 | 0,0454 | 0 |
| 500 | 0,0438 | 0 |

**k terpilih: 100.** Nilai ini berada di tengah grid, bukan di tepi.

### Kuis vs placebo vs popularity (pseudo-cold, eksploratif)

| Versi | Model | NDCG@10 [95%] | Recall@10 | HR@10 |
| --- | --- | --- | --- | --- |
| Semua item (241) | kuis (k = 100) | 0,0485 [0,0347, 0,0635] | 0,0716 | 0,1701 |
| | placebo (seed 42, k = 100) | 0,0451 [0,0317, 0,0598] | 0,0575 | 0,1535 |
| | popularity | 0,0461 [0,0326, 0,0610] | 0,0591 | 0,1618 |
| Item terlihat (239) | kuis | 0,0497 | 0,0728 | 0,1715 |
| | placebo | 0,0460 | 0,0585 | 0,1548 |
| | popularity | 0,0468 | 0,0596 | 0,1632 |

| Versi | Δ NDCG@10 kuis − placebo | Δ NDCG@10 kuis − popularity | Δ Recall@10 kuis − placebo |
| --- | --- | --- | --- |
| Semua item | +0,0035 [−0,0054, +0,0122] | +0,0024 [−0,0060, +0,0110] | +0,0142 [−0,0020, +0,0315] |
| Item terlihat | +0,0038 [−0,0053, +0,0128] | +0,0029 [−0,0056, +0,0116] | +0,0143 [−0,0020, +0,0321] |

Catatan:

- Kuis sedikit di atas placebo dan popularity di semua metrik, tetapi semua interval selisih memuat 0. Dengan 241 pengguna, selisih sekecil ini tidak bisa dibedakan dari nol.
- **Bias optimistis:** angka kuis berasal dari k yang dipilih pada pengguna validasi yang sama. Placebo memakai k yang sama tanpa pemilihan sendiri. Jadi selisih kuis − placebo di sini cenderung sedikit dilebih-lebihkan.
- Placebo hanya satu seed (42). Jumlah seed diputuskan di tahap ranker.
- Angka ini bukan AC11 dan bukan hasil uji. Evaluasi uji generator ditunda sampai hybrid dibekukan.
- Tidak ada daftar yang perlu diisi popularity. Kuis merekomendasikan 153 film berbeda, jadi daftarnya cukup terkonsentrasi pada film populer di antara tetangga.
