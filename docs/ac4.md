# AC4: implementasi ulang Lu dan Kan 2023 (20 Des 2026)

## Yang ditetapkan PRD (Protokol replikasi, D19)

- **Populasi:** 1.819 pengguna penuh, bukan subset 678 pengguna di paper.
- **Split:** leave-last-out per pengguna. Rating terakhir menurut (timestamp, movieId) menjadi uji.
- **Negatif:** 99 negatif per uji, diambil acak dari film yang belum dirating pengguna itu, dengan seed 42.
- **Metrik:** HR dan NDCG pada K = 3, 5, 10.
- **Pembanding:** kepribadian asli vs placebo permutasi. AC4 hanya menilai arah temuan.
- **Batas interpretasi:** metrik dengan negatif sampel bisa tidak konsisten dengan metrik penuh (Krichene dan Rendle 2020). Angka di sini tidak dipakai untuk AC11 atau klaim absolut.
- **AC8:** puncak VRAM ≤ 80% dari VRAM yang tersedia.

## Isi paper (arXiv 2303.05039, HTML v2, dibaca 20 Des 2026)

- **Yang disebut paper:**
  - Model: NCF dengan MLP 4 lapis dan embedding pengguna/film 16 dimensi. Kepribadian digabung (concat) ke vektor pengguna sebelum MLP.
  - Varian: Most-Salient, Soft-labeled (softmax atas lima skor, dipakai sebagai bobot rata-rata lima vektor sifat yang dipelajari), dan Hard-coded.
  - Pembanding: Random (label sifat acak) dan Same (semua pengguna diberi "open"). Paper tidak memakai permutasi.
  - Hasil Personality 2018 (678 pengguna, Tabel 5): varian terbaik Soft-labeled, NDCG@10 0,511 vs Same 0,502, HR@10 0,805 vs 0,777.
- **Yang tidak disebut:** split, sampling negatif, learning rate, epoch, batch, optimizer, loss, ukuran lapisan, jumlah run, seed, dan uji signifikansi. Filter 678 pengguna juga tidak dijelaskan. Kode tidak dirilis.
- **Keterbatasan acuan:**
  - Rentang "3–28%" di abstrak tidak cocok dengan tabelnya sendiri.
  - Klaim bahwa model kepribadian "mengungguli kedua baseline" tidak berlaku di semua sel.
  - Beberapa angka per sifat di teks tidak cocok dengan Tabel 6.
  - Dimensi vektor Soft-labeled tidak disebut. Kami memakai 4, seperti varian Most-Salient.

## Keputusan (Faisa, 20 Des 2026; sebelum kode ditulis)

Butir 1–9 usulan disetujui apa adanya.

1. **Data:** rating terdeduplikasi dari 1.819 pengguna eligible. Katalog = semua movieId di Personality 2018 (35.196).
   - Rating uji split v6 ikut terpakai, termasuk di data latih protokol ini. Ini aman karena AC11 dan AC10 sudah dijalankan dan terkunci, dan hasil AC4 tidak dipakai untuk menyetel apa pun di PersonaRec. Protokol ini terpisah, sesuai PRD.
2. **Positif:** semua rating diperlakukan sebagai interaksi implisit (cara standar NCF, He dkk. 2017). Film terakhir menjadi positif uji, apa pun nilai ratingnya.
3. **Negatif uji:** dibuat sekali dengan `default_rng(42)`, untuk pengguna yang diurutkan menurut userid. Film diambil seragam tanpa pengembalian dari film yang belum pernah dirating pengguna itu. Negatif yang sama dipakai untuk semua model dan seed. Skor yang seri dihitung merugikan positif.
4. **Model:**
   - NCF-MLP + Soft-labeled: softmax atas lima skor mentah 1–7, dikalikan matriks 5 × 4 yang dipelajari, lalu digabung ke embedding pengguna.
   - Placebo: model yang sama dengan vektor sifat dipermutasi antar pengguna per seed (`placebo_map`).
   - NCF tanpa kepribadian hanya sebagai informasi.
5. **Hiperparameter** (asumsi dari He dkk. 2017, karena paper tidak menyebutnya):
   - Arsitektur: embedding 16, MLP [64, 32, 16, 8] dengan ReLU, lalu satu logit. Loss BCE.
   - Pelatihan: 4 negatif latih per positif, diambil ulang setiap epoch dari film yang tidak ada di data latih pengguna itu. Adam dengan learning rate 0,001, batch 256.
   - Epoch maksimal 30, dipilih **per mode** dari rata-rata NDCG@10 validasi atas 5 seed. Validasi memakai film kedua dari akhir, dengan 99 negatif sendiri (seed 43). Jika seri, dipilih epoch yang lebih kecil.
   - Model akhir dilatih ulang pada semua data kecuali film uji, dengan jumlah epoch terpilih. Film uji tidak dipakai untuk memilih apa pun.
6. **Seed:** 42–46. Setiap seed mengatur inisialisasi, negatif latih, urutan batch, dan permutasi placebo. Skor per pengguna dirata-rata atas 5 seed, lalu bootstrap berpasangan 10.000 kali dengan seed 42.
7. **Aturan, ditetapkan sebelum run:**
   - **"Arah sama"** jika rata-rata selisih NDCG@10 kepribadian − placebo > 0.
   - **"Didukung"** hanya jika batas bawah interval 95% selisih itu > 0.
   - HR dan NDCG @3/5/10 lainnya, serta kepribadian − tanpa kepribadian, dilaporkan sebagai informasi.
   - Angka paper tidak dibandingkan, dan tidak ada toleransi terhadap angka paper.
8. **Dependensi:** tidak ada install baru. Torch 2.14.1+cu132 sudah ada di venv. AC8 diukur seperti D13: VRAM bebas sebelum dan sesudah tahap, ditambah `max_memory_reserved`.
9. **Pelaksanaan:** modul `src/personarec/ncf.py` dan skrip `scripts/run_ac4.py`, dengan tes sintetis. Hasil agregat tanpa userid. Skrip dijalankan sekali setelah commit. File yang di-hash tidak diubah.

### Rincian penerapan (bukan aturan baru)

- **CUDA graph.** Dengan batch 256, satu epoch berisi sekitar 20 ribu langkah. Langkah biasa memakan waktu 68 detik per epoch (diukur pada data sintetis berukuran sama), sehingga seluruh run diperkirakan sekitar 17 jam. Karena itu satu langkah (forward, backward, Adam fused) direkam sebagai CUDA graph lalu diputar ulang. Operasi dan hiperparameternya sama; batch terakhir yang lebih kecil punya graph sendiri. Pada data sintetis, parameter hasil graph dan hasil langkah biasa berbeda paling banyak 1e-6 setelah 2 epoch, dan ini diuji. Waktunya sekitar 10 detik per epoch, sehingga seluruh run diperkirakan 1,5–2,5 jam.
- **Negatif latih** hanya menghindari film di data latih pengguna itu (cara He dkk.). Film uji tidak dipakai untuk menyaring negatif latih.
- **Pemilihan epoch:** NDCG@10 validasi dihitung setelah setiap epoch (1–30). Model akhir dilatih dari awal dengan seed yang sama.
- **Determinisme:** backward embedding di GPU memakai operasi atomik, jadi run ulang bisa berbeda pada digit floating point terakhir. Ini tidak berpengaruh karena run hanya sekali.
- **Penanda run:** kalau run gagal di tengah, penanda `data/processed/ac4_v6.started` tetap ada, dan Faisa yang memutuskan langkah berikutnya.

## Status

Kode dan tes (`src/personarec/ncf.py`, `scripts/run_ac4.py`, `tests/test_ncf.py`) sudah ditulis, tetapi belum dijalankan. Data belum dibaca. Skrip menunggu commit dan izin Faisa.
