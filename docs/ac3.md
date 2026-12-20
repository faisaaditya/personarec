# AC3: hybrid vs ItemKNN dan SASRec pada pengguna hangat (20 Des 2026)

## Yang ditetapkan PRD

- AC3: "Untuk pengguna hangat, model hybrid dibandingkan dengan ItemKNN dan SASRec dari skripsi." Ambang belum diputuskan dan ditetapkan setelah pengukuran.
- Aturan split dan data: fitting hanya memakai rating pengguna hangat dengan t < T. Evaluasi memakai protokol PersonaRec (D18, dua versi eligibility).

## Temuan sebelum keputusan

- **Skripsi tidak punya kode SASRec.** Notebook skripsi (`simdcl-v2/legacy/fullcodeskripso.ipynb`) tidak memuat implementasi SASRec. Angka SASRec v1 hanya dikutip, dan `simdcl-v2/docs/RESULTS.md` menandainya tidak valid.
- Model yang paling dekat, `trm_only` di simdcl-v2, adalah Transformer dua arah tanpa causal mask. Itu bukan SASRec.
- Karena itu SASRec di sini adalah **implementasi ulang** Kang dan McAuley 2018. README dan CV tidak boleh menyebutnya "SASRec dari skripsi".
- Hybrid hangat dan ItemKNN sudah terlihat di uji sebelumnya: NDCG@10 semua item 0,0190 vs 0,0209. Bagian yang baru di AC3 hanya SASRec.

## Keputusan (Faisa, 20 Des 2026; sebelum kode ditulis)

Butir 1–8 usulan disetujui apa adanya.

1. **SASRec:** implementasi ulang Kang dan McAuley 2018 di `src/personarec/sasrec.py`, dengan setelan asli ML-1M.
   - Arsitektur: causal mask, embedding item dan posisi yang dipelajari, d = 50, 2 blok, 1 head, dropout 0,2, maxlen 200.
   - Pelatihan: BCE dengan 1 negatif per posisi, Adam dengan learning rate 0,001, batch 128.
2. **Data latih:** hanya rating pengguna hangat dengan t < T (`training_ratings`). Tidak ada pengguna cold start atau rating ≥ T.
3. **Penyetelan:** hanya jumlah epoch, di split validasi yang sama dengan ItemKNN.
   - Validasi: `validation_split`, fit pada t < T_val, target 5 rating terakhir dalam [T_val, T), NDCG@10 semua item.
   - Early stopping: patience 10, maksimal 200 epoch.
   - Setelah itu dilatih ulang pada seluruh data latih dengan seed 42–46, dan hasilnya dirata-rata per pengguna.
4. **Uji:** data uji hangat, **eksploratif**, untuk semua item (869) dan item terlihat (667). Data ini sudah dipakai uji utama. AC11 sudah terkunci, jadi tidak berubah.
5. **Pembanding:** protokol yang sama (D18, NDCG/Recall/HR/MAP).
   - Hybrid hangat (5 ranker beku, rata-rata seed) dan ItemKNN (k = 20) dihitung ulang. Hasilnya harus sama persis dengan 0,0190 (`results_main_test_v6.json`) dan 0,0209 (`results_itemknn_v6.json`). Kalau tidak, run berhenti.
6. **Aturan, ditetapkan SEBELUM run** (menyimpang dari kalimat PRD "ditetapkan setelah pengukuran", dengan persetujuan Faisa):
   - Keluarga Holm berisi 4 interval NDCG@10: hybrid − SASRec dan hybrid − ItemKNN, masing-masing untuk semua item dan item terlihat.
   - Semua interval memakai bootstrap berpasangan 10.000 kali, seed 42. p-value bootstrap dua sisi, sama seperti uji utama.
   - "Hybrid lebih baik" dari pembanding hanya jika batas bawah interval > 0 **dan** p_Holm < 0,05.
   - Metrik lain hanya informasi.
7. **Dependensi:** tidak ada install baru (torch sudah ada). Perkiraan di bawah 1 jam dan di bawah 1 GB VRAM. AC8 diukur.
8. **Pelaksanaan:**
   - `scripts/run_ac3.py`, dijalankan sekali dengan penanda, dan pengaman `verify_frozen` serta hash input.
   - Run berjalan sebagai proses terpisah (setsid), dengan tugas penunggu di latar yang memberi tahu saat selesai.
   - Hasil agregat tanpa userid.

## Rincian penerapan (bukan aturan baru)

- **Urutan per pengguna:** (t, movieId). Masukan model = 200 item terakhir. Pengguna dengan kurang dari 2 rating latih tidak ikut dilatih.
- **Kosakata:** film yang muncul di data fit. Hanya film ini yang bisa direkomendasikan (sama dengan ItemKNN). Film yang dikeluarkan mengikuti D18.
- **Negatif latih:** satu per posisi, seragam dari kosakata di luar film yang ada di urutan latih pengguna itu (seperti kode asli). Diambil ulang setiap epoch.
- **Optimizer:** Adam dengan β = (0,9; 0,98), seperti kode asli SASRec.
- **Satu epoch** = setiap pengguna latih muncul sekali, dengan urutan diacak.
- **Pemilihan epoch per seed:** setiap seed dilatih di validasi dengan early stopping. Epoch terbaik seed itu dipakai untuk melatih ulang seed yang sama pada seluruh data latih. Ini prosedur yang sama dengan round ranker hybrid.
- **Skor seri** dipecah dengan movieId menaik.

- **Urutan dalam run:** hybrid dan ItemKNN direproduksi lebih dulu. SASRec baru dilatih kalau reproduksi lolos.
- **Waktu:** pada data sintetis berukuran sama, setiap pemanggilan `fit` butuh sekitar 35 detik untuk persiapan, lalu sekitar 2 detik per epoch. Puncak VRAM sekitar 0,5 GB. Kasus terburuk (5 × 200 epoch plus evaluasi validasi) diperkirakan sekitar 45 menit.

## Status

Kode dan tes (`src/personarec/sasrec.py`, `scripts/run_ac3.py`, `tests/test_sasrec.py`; 8 tes, total 128) sudah ditulis, tetapi belum dijalankan. Data belum dibaca. Menunggu commit dan izin Faisa.
