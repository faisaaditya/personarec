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

## Hasil (20 Des 2026, run 19:15–19:26, 10 menit; dari a0eed01)

Hasil agregat ada di `data/processed/results_ac3_v6.json`, tanpa userid. Run berjalan sebagai proses terpisah (setsid). Tidak ada run ulang atau penyetelan. Pengaman lolos, dan hybrid hangat serta ItemKNN mereproduksi angka sebelumnya dengan tepat (0,0190 dan 0,0209).

### Aturan yang ditetapkan sebelum run (Holm atas 4 interval NDCG@10)

| Perbandingan | Selisih [interval 95%] | p_Holm | Hasil aturan |
| --- | --- | --- | --- |
| Hybrid − SASRec, semua item (n = 869) | +0,0091 [+0,0055, +0,0129] | < 0,001 | hybrid lebih baik |
| Hybrid − SASRec, item terlihat (n = 667) | +0,0131 [+0,0077, +0,0187] | < 0,001 | hybrid lebih baik |
| Hybrid − ItemKNN, semua item | −0,0019 [−0,0073, +0,0034] | 0,93 | tidak terbukti lebih baik |
| Hybrid − ItemKNN, item terlihat | −0,0031 [−0,0117, +0,0051] | 0,93 | tidak terbukti lebih baik |

NDCG@10, semua item: hybrid 0,0190, SASRec 0,0098, ItemKNN 0,0209, popularity 0,0217.

NDCG@10, item terlihat: hybrid 0,0277, SASRec 0,0146, ItemKNN 0,0308, popularity 0,0321.

### Peringatan utama: SASRec gagal belajar pada 3 dari 5 seed

- Epoch terbaik di validasi per seed: 113, 10, 7, 108, dan 3.
- NDCG@10 validasi terbaik per seed: 0,0335, 0,0010, 0,0005, 0,0328, dan 0,0017.
- Kurva validasi semua seed berada di dekat nol selama puluhan epoch pertama. Seed 42 dan 45 baru naik setelah sekitar 100 epoch. Seed 43, 44, dan 46 dihentikan oleh early stopping (patience 10) saat masih di dataran awal itu.
- NDCG@10 uji per seed (semua item): 0,0232, 0,0017, 0,0000, 0,0239, 0,0004.
  - Dua seed yang sempat belajar **lebih tinggi** dari hybrid (0,0190) dan ItemKNN (0,0209).
  - Tiga seed lainnya mendekati nol.
- **Akibatnya, "hybrid lebih baik dari SASRec" sebagian besar berasal dari kegagalan prosedur pelatihan SASRec** (patience 10 terlalu pendek untuk awal yang lambat), bukan dari keunggulan hybrid. Hasil aturan dicatat apa adanya, tetapi **tidak boleh diklaim** di README atau CV.
- Perbaikan apa pun, misalnya patience lebih panjang, warmup, atau jumlah epoch tetap, berarti penyetelan baru dan uji kedua pada data uji yang sama. Itu keputusan Faisa dan tidak dilakukan di sini.

### Lainnya

- **SASRec vs ItemKNN (informasi):** −0,0110 [−0,0154, −0,0070] untuk semua item. Angka ini terpengaruh peringatan di atas.
- **Hybrid vs popularity** di segmen hangat: −0,0028 [−0,0086, +0,0028], sama dengan uji utama.
- **AC8 lulus:** puncak 630 MiB dari 7.032 MiB (9,0%).
- **Bacaan:** untuk pengguna hangat, hybrid tidak lebih baik dari ItemKNN maupun popularity.

### Keputusan Faisa (20 Des 2026): "Catat tanpa kesimpulan"

- **Hybrid vs SASRec: TIDAK DISIMPULKAN.**
  - Hasil aturan ("hybrid lebih baik", di tabel di atas) tetap dicatat apa adanya. Hasil itu tidak dipakai sebagai temuan, karena early stopping menghentikan 3 dari 5 seed saat skor validasinya masih di dekat nol.
  - Dua seed yang terus belajar mencapai NDCG@10 uji sekitar 0,023. Angka ini hanya petunjuk, bukan hasil.
  - Klaim "hybrid lebih baik dari SASRec" tidak boleh masuk README atau CV.
- **Hybrid vs ItemKNN:** tidak terbukti lebih baik. Kesimpulan ini tetap berlaku.
- Tidak ada run ulang, penyetelan baru, atau pembukaan ulang data uji.

## Status

Selesai (run sekali dari a0eed01). Hybrid vs SASRec dicatat tanpa kesimpulan (keputusan Faisa); hybrid vs ItemKNN tidak terbukti lebih baik.
