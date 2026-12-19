# Uji utama (19 Des 2026)

Izin Faisa: "Lanjut uji utama". Skrip ditulis, tetapi **belum dijalankan**. Data uji belum disentuh.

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

## Status

Belum dijalankan. Langkah berikutnya: Faisa commit ketiga file baru dan dokumen ini, lalu skrip dijalankan sekali.
