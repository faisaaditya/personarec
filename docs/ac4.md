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

## Percobaan run yang dihentikan (20 Des 2026)

- Run pertama dari 9e811e8 dimulai pukul 11:54 dan dihentikan sendiri oleh sesi pada 11:56. Waktu itu run baru lolos pengaman dan memuat data (1.819 pengguna, 35.196 film, 1.018.608 baris latih). Belum ada model yang dilatih dan belum ada metrik yang dihitung, jadi tidak ada hasil yang terlihat.
- **Alasan:** tugas latar belakang sesi terpotong di 2 jam, sedangkan run diperkirakan 1,5–2,5 jam.
- **Keputusan Faisa ("Setuju, jalankan ulang"):** penanda `ac4_v6.started` dihapus, lalu skrip yang sama dijalankan tanpa perubahan pukul 11:56 sebagai proses terpisah (setsid/nohup), dari commit yang sama. Guard lolos lagi.

## Hasil (20 Des 2026, run 11:56–15:04, 3 jam 8 menit)

Hasil agregat ada di `data/processed/results_ac4_v6.json`, tanpa userid. Tidak ada run ulang atau penyetelan setelah hasil terlihat. Waktu run melebihi perkiraan 1,5–2,5 jam, karena setiap epoch, termasuk evaluasi validasinya, memakan waktu sekitar 12–13 detik.

### Keputusan aturan: **arah berbeda**

Kepribadian − placebo permutasi, NDCG@10 (1 positif + 99 negatif), n = 1.819:

**−0,0013 [−0,0043, +0,0017]**

Rata-rata selisihnya tidak > 0, jadi AC4 **tidak** menghasilkan arah temuan yang sama dengan Lu dan Kan. Intervalnya memuat 0, artinya tidak ada perbedaan yang terukur ke arah mana pun.

### Metrik per mode (rata-rata per pengguna atas 5 seed)

| Mode | HR@3 | NDCG@3 | HR@5 | NDCG@5 | HR@10 | NDCG@10 |
| --- | --- | --- | --- | --- | --- | --- |
| Kepribadian (Soft-labeled) | 0,5615 | 0,4599 | 0,6627 | 0,5016 | 0,7915 | 0,5436 |
| Placebo permutasi | 0,5609 | 0,4613 | 0,6616 | 0,5029 | 0,7910 | 0,5449 |
| Tanpa kepribadian | 0,5633 | 0,4631 | 0,6654 | 0,5052 | 0,7926 | 0,5466 |

Selisih kepribadian − placebo (informasi): HR@3 +0,0007, HR@5 +0,0011, HR@10 +0,0005, NDCG@3 −0,0014, NDCG@5 −0,0012. Semua intervalnya memuat 0.

Selisih kepribadian − tanpa kepribadian: semuanya negatif, dengan interval yang memuat 0. Contohnya NDCG@10 −0,0030 [−0,0064, +0,0004].

NDCG@10 per seed:
- Kepribadian: 0,5412, 0,5450, 0,5408, 0,5425, 0,5485.
- Placebo: 0,5460, 0,5427, 0,5437, 0,5448, 0,5473.
- Kepribadian lebih tinggi pada 2 dari 5 seed.

### Epoch dan validasi

- Epoch terpilih: kepribadian 27, placebo 27, tanpa kepribadian 30.
- Kurva NDCG@10 validasi masih naik di dekat epoch 30. Puncaknya: kepribadian 0,5400, placebo 0,5386, tanpa kepribadian 0,5381.
- Jadi batas maksimal 30 epoch kemungkinan ikut membatasi pelatihan. Ini dicatat sebagai keterbatasan dan tidak diubah. Batas itu sama untuk semua mode, sehingga perbandingan antar mode tetap setara.

### AC8: lulus

Puncak VRAM 2.532 MiB dari 7.032 MiB yang tersedia, yaitu 36,0% (batas 80%). Torch mengalokasikan 2.162 MiB.

### Bacaan

- Pada protokol replikasi, kepribadian (Soft-labeled) tidak lebih baik dari placebo permutasi maupun model tanpa kepribadian. Ini sejalan dengan hasil nol AC11 pada protokol PersonaRec.
- Angka absolut tidak dibandingkan dengan paper (D19). Sebagai catatan saja: HR@10 di sini (sekitar 0,79) berada di rentang yang sama dengan paper (0,78–0,81), dan selisih yang dilaporkan paper (+0,009 NDCG@10 dibanding Same) masih berada di dalam lebar interval kita.
- Perbedaan dari paper yang bisa ikut menjelaskan hasil ini:
  - populasi 1.819 pengguna vs 678;
  - pembanding permutasi vs Random/Same;
  - hiperparameter yang diasumsikan;
  - tidak ada uji signifikansi di paper.
- Ketegangan dengan AC1 tetap berlaku: ada hubungan kecil antara kepribadian dan selera di data latih, tetapi tidak terlihat sebagai perbaikan rekomendasi di kedua protokol.

## Status

Selesai. Run dijalankan sekali dari 9e811e8 (setelah satu percobaan yang dihentikan sebelum ada hasil, lihat di atas).
