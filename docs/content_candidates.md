# Kandidat konten dari embedding D13 (19 Des 2026)

## Keputusan (Faisa, 19 Des 2026; sebelum angka kandidat konten dihitung)

Generator kandidat konten (Arsitektur, sumber kandidat berbasis konten) memakai embedding D13 yang sudah dibuat (`docs/embedding_d13.md`). Kesebelas pilihan di bawah disetujui apa adanya.

1. **Profil:** rata-rata embedding film riwayat, lalu dinormalisasi L2. Skor = cosine (inner product) antara profil dan embedding film.
2. **Panjang riwayat hangat:** N film terakhir sebelum T, N ∈ {5, 20, 50, semua}, dipilih lewat validasi.
3. **Bobot:** biner (semua film riwayat berbobot sama, rating tidak dipakai), sama seperti ItemKNN.
4. **Film tanpa embedding:** dilewati di riwayat dan tidak pernah menjadi kandidat. Pengguna tanpa profil mendapat daftar dari popularity, dan jumlahnya dilaporkan.
5. **Pencarian:** eksak dengan numpy di 31.713 film ber-embedding. FAISS tetap ditunda.
6. **Seri:** skor menurun, lalu movieId menaik.
7. **Pemilihan N:** validasi temporal yang sama dengan ItemKNN (`validation_split`: T_val = kuantil 80% timestamp latih; fit pada t < T_val; validasi pada 5 rating terakhir dengan T_val ≤ t < T). Kriteria NDCG@10, versi semua item, pengguna hangat eligible validasi. Jika seri, dipilih N terkecil ("semua" dihitung sebagai yang terbesar). Uji dievaluasi satu kali.
8. **Riwayat saat inferensi:** hangat memakai rating sebelum T saja. Cold start K = 5 memakai 5 rating konteks saja. Rating lain hanya dipakai untuk mengecualikan kandidat (D18).
9. **Cold start K = 0:** tidak berlaku. Nanti diisi dari profil kuis.
10. **Pelaporan:** eksploratif terhadap popularity dan ItemKNN (k = 20), bootstrap berpasangan, tanpa koreksi Holm. Model konten bisa merekomendasikan film yang tidak ada di data latih, jadi ia diuntungkan pada versi "semua item" dibanding popularity dan ItemKNN, yang hanya bisa merekomendasikan film latih (kecuali lewat pengisi).
11. **Keterbatasan:** tag yang dipakai embedding adalah tag sampai T, sama seperti catatan 544 baris uji cold start sebelum T.

### Rincian penerapan (bukan aturan baru)

- **"N film terakhir":** riwayat diurutkan (t, movieId) menaik, seperti di split. Film tanpa embedding dilewati lebih dulu (butir 4), lalu diambil N film terakhir yang punya embedding. Pada data asli 98,4% rating latih menunjuk film ber-embedding, jadi pengaruh urutan ini kecil.
- **Daftar kurang dari 10:** diisi urutan popularity dari data fit yang sama, seperti ItemKNN. Dengan 31.713 kandidat ini praktis hanya terjadi pada pengguna tanpa profil.
- **Validasi dan tag:** embedding tidak dihitung ulang untuk validasi. Tag yang dipakai berasal dari sebelum T, bukan sebelum T_val. Ini perluasan keterbatasan di butir 11 ke tahap validasi.
- **Seri numerik:** film dengan teks identik mendapat embedding identik. Skrip memeriksa bahwa skor mereka identik (dihitung dalam float64), sehingga seri benar-benar dipecah oleh movieId.
- **Dependensi:** numpy dan pandas saja. Embedding dibaca dari `data/processed/movie_emb_d13.npy`, tanpa torch.

## Hasil (19 Des 2026)

Dijalankan dengan `scripts/run_content.py` (80 detik) setelah embedding D13 dibuat ulang dengan satu vektor per teks unik (`docs/embedding_d13.md`). Hasil lengkap ada di `data/processed/results_content_v6.json` (tidak masuk git). Angka popularity dan ItemKNN yang dihitung ulang di skrip ini sama dengan `results_popularity_v6.json` dan `results_itemknn_v6.json` sampai 6 desimal.

Run pertama berhenti di pemeriksa seri sebelum validasi, karena film dengan teks identik mendapat vektor yang berbeda. Tidak ada angka validasi atau uji yang dihitung pada run itu.

### Pemilihan N (hanya data latih)

T_val = 2015-06-25 16:29:41, dengan 613 pengguna eligible validasi.

| N | NDCG@10 validasi | Pengguna diisi popularity |
| --- | --- | --- |
| 5 | 0,0075 | 0 |
| 20 | 0,0037 | 0 |
| 50 | 0,0034 | 0 |
| semua | 0,0020 | 0 |

**N terpilih: 5.** Sama seperti k pada ItemKNN, N = 5 adalah nilai terkecil di grid dan NDCG validasi naik terus saat N mengecil, jadi optimumnya mungkin di bawah 5. Grid tidak diperluas karena angka uji sudah terlihat. Ini dicatat sebagai keterbatasan.

### Uji (evaluasi satu kali, N = 5)

Rata-rata per pengguna, interval 95% untuk NDCG@10. Cold start K = 0: tidak berlaku. Tidak ada pengguna eligible yang tanpa profil, dan tidak ada daftar yang diisi popularity.

| Segmen | Versi | Pengguna | NDCG@10 | Recall@10 | HR@10 | MAP@10 | Film unik | Rekomendasi di luar latih |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Hangat | semua item | 869 | 0,0025 [0,0011, 0,0040] | 0,0026 | 0,0069 | 0,0011 | 1.558 | 3,4% |
| Hangat | item terlihat | 667 | 0,0032 [0,0015, 0,0053] | 0,0034 | 0,0090 | 0,0014 | 1.304 | 2,9% |
| Cold start K = 5 | semua item | 324 | 0,0014 [0,0002, 0,0030] | 0,0024 | 0,0093 | 0,0004 | 720 | 1,1% |
| Cold start K = 5 | item terlihat | 274 | 0,0017 [0,0003, 0,0035] | 0,0029 | 0,0109 | 0,0005 | 636 | 1,1% |

### Selisih berpasangan (eksploratif, bootstrap berpasangan, tanpa koreksi berganda)

| Segmen | Versi | Δ NDCG@10 vs popularity | Δ NDCG@10 vs ItemKNN | Δ HR@10 vs popularity | Δ HR@10 vs ItemKNN |
| --- | --- | --- | --- | --- | --- |
| Hangat | semua item | -0,0193 [-0,0253, -0,0137] | -0,0184 [-0,0240, -0,0134] | -0,0552 [-0,0725, -0,0391] | -0,0598 [-0,0771, -0,0437] |
| Hangat | item terlihat | -0,0289 [-0,0382, -0,0206] | -0,0276 [-0,0359, -0,0199] | -0,0720 [-0,0945, -0,0510] | -0,0780 [-0,1004, -0,0570] |
| Cold start K = 5 | semua item | -0,0240 [-0,0339, -0,0153] | -0,0183 [-0,0276, -0,0107] | -0,0617 [-0,0926, -0,0340] | -0,0617 [-0,0926, -0,0340] |
| Cold start K = 5 | item terlihat | -0,0301 [-0,0422, -0,0197] | -0,0226 [-0,0338, -0,0134] | -0,0730 [-0,1095, -0,0401] | -0,0730 [-0,1095, -0,0401] |

Selisih Recall@10 ada di berkas hasil. Semuanya negatif, dan tidak ada intervalnya yang memuat 0.

Catatan:

- Sebagai kandidat tunggal, model konten jauh di bawah popularity dan ItemKNN di semua segmen dan versi. Semua interval selisih tidak memuat 0.
- Keuntungan versi "semua item" (butir 10) praktis tidak berperan. Hanya 1–3% rekomendasi yang berupa film di luar data latih.
- Hipotesis, belum diuji: profil dari genre+tag mengarah ke film yang mirip secara isi, yang banyak di antaranya sudah ditonton (lalu dikeluarkan menurut D18) atau kurang populer. Sementara itu, uji 5 rating terakhir didominasi film populer. Keterbatasan tag aktor (contoh Shawshank di `docs/embedding_d13.md`) juga berlaku di sini.
- Hasil ini eksploratif, bukan bagian AC. Koreksi Holm belum diterapkan.
