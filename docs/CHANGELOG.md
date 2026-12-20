# Catatan perubahan

## 20 Des 2026: MiniLM untuk AC9 ditutup; repo privat di GitHub

- Faisa: "Setuju, catat di docs". Model card all-MiniLM-L6-v2 dicek di sesi utama:
  - Lisensi Apache-2.0.
  - 32 dataset latih (sekitar 1,17 miliar pasangan), tanpa lisensi atau batasan yang disebut.
  - Karena bobot model dan dataset latih tidak didistribusikan dan pemakaiannya non-komersial, bagian MiniLM dari AC9 dianggap selesai.
- Sebelum push pertama, seluruh riwayat git diaudit: tidak ada data mentah, userid, `profiles.json`, model, atau rahasia. Faisa membuat repo privat `faisaaditya/personarec` dan push sendiri.
- Satu-satunya yang tersisa sebelum demo publik adalah izin tertulis GroupLens. Email lanjutan dikirim 20 Des 2026 pukul 21.02 WIB, dan balasannya masih ditunggu.

## 20 Des 2026: TIPI dicek dan demo dicoba di browser

- Faisa: "Ya, catat di docs". Teks, skala, dan kunci skoring TIPI cocok dengan `tipi.pdf` Gosling, dan petunjuk di halaman adalah parafrase dengan makna yang sama. Ketentuan Gosling: "ANYONE CAN USE IT FOR ANY PURPOSE. NO NEED TO ASK ME FOR PERMISSION." Syarat D8 terpenuhi. Pengecekan dilakukan di sesi utama, karena situs Gosling tidak bisa dibuka dari mesin ini.
- Faisa mencoba demo di browser: kedua daftar dan kalimat "196 of 243" tampil, dan profil semua-tengah, semua-tinggi, serta semua-rendah dipetakan dengan benar.
- Masih terbuka sebelum demo publik: izin tertulis GroupLens dan lisensi dataset latih MiniLM. Rincian di `docs/demo.md`.

## 20 Des 2026: demo di-build

- Faisa menyetujui aturan sifat setengah diisi (tingkat tengah) dan halaman berbahasa Inggris, lalu commit f7f0ce2. `scripts/build_demo.py` dijalankan sekali (38 detik). Pengaman lolos dan tingkat sama persis dengan AC10.
- **Dari 243 profil, hanya 4 daftar hybrid yang berbeda** (196/35/10/2 profil), dan keempatnya hanya berbeda 1–2 film. Rata-rata overlap dengan popularity 3,8 dari 10. Ini sejalan dengan AC11: ranker K = 0 hampir mengabaikan sifat. Tidak ada perubahan setelah hasil terlihat. Rincian di `docs/demo.md`.
- Keputusan Faisa ("Tambahkan kalimatnya"): kotak hasil di `demo/index.html` menyebut berapa profil mendapat daftar yang sama persis (196 dari 243) dan jumlah daftar berbeda (4). Angkanya dihitung halaman dari `profiles.json`. Hanya teks, tanpa build ulang.

## 20 Des 2026: demo statis dan README bahasa Inggris (belum di-build)

- Keputusan Faisa: butir 1–9 usulan demo dipakai, dan README ditulis dalam bahasa Inggris (menyimpang dari aturan bahasa Indonesia, disetujui). Docs tetap bahasa Indonesia. Rincian di `docs/demo.md`.
- `src/personarec/demo.py` (file baru): skoring TIPI, 243 profil, dan tabel tingkat untuk halaman. `tests/test_demo.py`: 9 tes (total 137).
- `scripts/build_demo.py`: ranker K = 0 beku seed 42 dan popularity, tanpa data uji, dengan pengaman `verify_frozen` dan cek tingkat terhadap AC10. Belum dijalankan; butuh commit dan izin.
- `demo/index.html`: halaman statis dengan kotak hasil yang jujur. Tanpa data; `profiles.json` hanya ada di `data/processed/demo/` dan tidak dipublikasikan sebelum izin GroupLens.
- Terbuka: lisensi TIPI belum tercek (situs tidak bisa dibuka); teks dan kunci skoring TIPI belum diverifikasi dari sumber primer; aturan sifat setengah diisi perlu dikonfirmasi.

## 20 Des 2026: AC3 dijalankan sekali

- Reproduksi lolos: hybrid hangat 0,0190 dan ItemKNN 0,0209.
- Hasil aturan: hybrid − ItemKNN tidak terbukti lebih baik (−0,0019 [−0,0073, +0,0034] untuk semua item). Hybrid − SASRec masuk "hybrid lebih baik" (+0,0091 [+0,0055, +0,0129]).
- **Peringatan:** SASRec gagal belajar pada 3 dari 5 seed, karena early stopping (patience 10) berhenti di dataran awal. Dua seed yang sempat belajar (NDCG@10 sekitar 0,023) justru di atas hybrid. Jadi klaim hybrid > SASRec tidak boleh dipakai.
- Keputusan Faisa ("Catat tanpa kesimpulan"): hybrid vs SASRec **tidak disimpulkan**, tanpa run ulang atau penyetelan baru. Hasil aturan dicatat apa adanya. Klaim itu tidak masuk README atau CV. Hybrid vs ItemKNN tetap "tidak terbukti lebih baik".
- AC8 lulus: 630 MiB (9,0%). Rincian di `docs/ac3.md`.

## 20 Des 2026: keputusan AC3 (sebelum run)

- Temuan: skripsi tidak punya kode SASRec (angka v1 hanya dikutip). SASRec di sini adalah implementasi ulang Kang dan McAuley 2018 dengan setelan asli ML-1M.
- Keputusan Faisa: SASRec hanya dilatih pada rating hangat t < T. Hanya epoch yang disetel di validasi ItemKNN (patience 10, maksimal 200). Seed 42–46. Uji hangat eksploratif (869/667). Hybrid dan ItemKNN harus mereproduksi 0,0190 dan 0,0209.
- Aturan sebelum run: "hybrid lebih baik" hanya jika interval NDCG@10 terkoreksi Holm (4 interval) di atas 0. Rincian di `docs/ac3.md`.
- Kode: `src/personarec/sasrec.py` (file baru), `scripts/run_ac3.py`, dan `tests/test_sasrec.py` (8 tes; total 128). Belum dijalankan.

## 20 Des 2026: AC4 dijalankan

- Percobaan pertama dihentikan setelah 2,5 menit, sebelum ada model dilatih, karena batas 2 jam pada tugas latar belakang. Dengan izin Faisa, penanda dihapus dan skrip yang sama dijalankan sebagai proses terpisah (11:56–15:04).
- **AC4: arah berbeda.** Kepribadian − placebo, NDCG@10 = −0,0013 [−0,0043, +0,0017], n = 1.819. Model tanpa kepribadian sedikit lebih tinggi (interval memuat 0).
- Epoch terpilih 27/27/30. Kurva validasi masih naik di batas 30 epoch; dicatat sebagai keterbatasan.
- AC8 lulus: puncak 2.532 MiB dari 7.032 MiB (36,0%). Rincian di `docs/ac4.md`.

## 20 Des 2026: keputusan AC4 (sebelum run)

- Keputusan Faisa: implementasi ulang Lu dan Kan 2023 memakai NCF-MLP + Soft-labeled, dibandingkan dengan placebo permutasi per seed. Protokolnya leave-last-out pada 1.819 pengguna, positif implisit, dan 99 negatif (seed 42).
  - Hiperparameter diambil dari He dkk. 2017. Epoch dipilih per mode di validasi film kedua dari akhir. Seed 42–46.
- Aturan sebelum run: "arah sama" jika selisih NDCG@10 > 0; "didukung" jika batas bawah interval 95% > 0. Angka paper tidak dibandingkan.
- Isi paper, apa yang tidak disebutnya, dan keterbatasannya dicatat di `docs/ac4.md`. Tidak ada install baru.
- Kode: `src/personarec/ncf.py` (file baru), `scripts/run_ac4.py`, dan `tests/test_ncf.py` (11 tes). Total tes 120. Pelatihan di GPU memakai CUDA graph (operasi sama, sekitar 7 kali lebih cepat; diuji setara dengan langkah biasa). Belum dijalankan.

## 20 Des 2026: AC10 dijalankan sekali

- Izin Faisa: "Sudah commit, jalankan" (commit a76c8bd). Pengaman lolos, dan angka kontinu mereproduksi uji utama (0,0324 dan 0,0263).
- Hybrid K = 0, kehilangan 3 tingkat: +0,0006 [−0,0019, +0,0031], atau 1,9% dari NDCG@10 kontinu. Sesuai aturan yang ditetapkan sebelum run, kuis **tetap 3 tingkat**.
- 5 tingkat tidak lebih baik (hybrid 1,8%; generator kuis 5,8%). Rincian, ukuran kelompok, dan bacaan di `docs/ac10.md`.

## 20 Des 2026: keputusan AC10 (sebelum run)

- Keputusan Faisa: AC10 diukur pada 324 pengguna cold start uji, semua item, sebagai eksploratif.
  - Ukuran utama hybrid beku K = 0 (5 seed); ukuran sekunder generator kuis.
  - Tingkat = tertil skor mentah 1.431 pengguna latih; nilai yang mewakili = median tiap tingkat. 5 tingkat (kuintil) dihitung di run yang sama.
- Ambang ditetapkan sebelum run: pindah ke 5 tingkat jika kehilangan ≥ 10% dari NDCG@10 kontinu dan batas bawah interval 95% > 0. Ini menyimpang dari kalimat PRD ("ditetapkan setelah pengukuran"), dengan persetujuan Faisa. Teks PRD tidak diubah.
- Rincian di `docs/ac10.md`.
- `src/personarec/quiz_levels.py` (file baru): batas kuantil, aturan nilai sama ke tingkat bawah, dan median per tingkat. `scripts/run_ac10.py`: pengaman (run sekali, `verify_frozen`, hash input), cek reproduksi angka kontinu, dan aturan keputusan. `tests/test_quiz_levels.py`: 9 tes. Total tes 109. Belum dijalankan.

## 19 Des 2026: uji utama dijalankan sekali

- Izin Faisa: "Sudah commit, jalankan" (commit 2ab2fd1). Kedua cara hitung Holm dipakai apa adanya. Guard lolos, dan popularity mereproduksi angka sebelumnya.
- **AC11 tidak lulus:** hybrid − placebo, K = 0, semua item, NDCG@10 = −0,0010 [−0,0057, +0,0037], n = 324.
- Eksploratif: tidak ada dari 73 interval yang signifikan setelah Holm (p_Holm terkecil 0,131). Hybrid − popularity pada K = 5 di atas 0 hanya tanpa koreksi. Recall kandidat uji 0,14–0,17.
- Hasil lengkap dan ketegangan dengan AC1 dicatat di `docs/main_test.md`. Tidak ada penyetelan atau run ulang.

## 19 Des 2026: skrip uji utama (belum dijalankan)

- Izin Faisa: "Lanjut uji utama".
- `scripts/run_main_test.py`: urutan pengaman sebelum data dibaca adalah tolak run ulang, lalu `verify_frozen`, lalu hash input. Setelah itu skrip menjalankan AC11 dan 73 interval eksploratif dengan satu keluarga Holm (p-value bootstrap dua sisi), sensitivitas sebelum dan sesudah T, generator kuis di uji cold start, recall kandidat uji, dan cek reproduksi popularity.
- `src/personarec/final_eval.py` (file baru; file yang di-hash tidak diubah) dan `tests/test_final_eval.py` (9 tes). Total tes 100.
- Rincian dan dua hal yang perlu dicek sebelum commit (p-value untuk Holm, dan isi keluarga Holm) ada di `docs/main_test.md`. Data uji belum disentuh.

## 19 Des 2026: konfirmasi penyetelan placebo

- Keputusan Faisa ("Tetap begitu"): konfigurasi placebo dipilih sekali per segmen dari rata-rata 5 seed (tiap seed dengan permutasinya sendiri), dengan prosedur yang sama seperti hybrid, bukan per seed. Round tetap per seed. `configs/hybrid_frozen.json` sudah mengikuti ini, jadi tidak ada pelatihan ulang. Dicatat di `docs/hybrid.md`.

## 19 Des 2026: perubahan butir 7 hybrid (penyetelan per mode)

- Keputusan Faisa: hybrid, placebo (permutasi sendiri per seed), dan mode tanpa kepribadian masing-masing disetel per segmen, dengan grid, prosedur, kriteria (NDCG@10 semua item di V), dan early stopping yang sama.
- Alasan: menyetel hanya hybrid merugikan placebo dan mode tanpa kepribadian di uji, sehingga selisih AC11 bisa terlihat lebih besar dari aslinya.
- File beku run pertama digantikan. Keterbatasan (ranker K = 0 nyaris tidak belajar, recall kandidat rendah) tetap dicatat dan tidak diubah.
- `scripts/run_hybrid_validation.py`: pemilihan per segmen × mode; model akhir memakai konfigurasi dan round masing-masing mode. Dijalankan ulang, dan `configs/hybrid_frozen.json` dibuat ulang (62 hash).
- Hasil V: hybrid − placebo turun ke +0,0017 [−0,0040, +0,0075] (K = 0), +0,0016 (K = 5), dan +0,0021 (hangat). Semua intervalnya memuat 0. Rincian di `docs/hybrid.md`.

## 19 Des 2026: hybrid divalidasi dan dibekukan (uji belum dijalankan)

- `src/personarec/hybrid.py`: generator gabungan, fitur, label (rating × 2, `label_gain` = rating), partisi R/V/fold, `plan_fits`, ranker LambdaRank, `compact` (fitur float32), dan `verify_frozen`.
- `src/personarec/quiz.py`: matriks "disukai" menjadi bool (hemat memori). Hasil validasi kuis dijalankan ulang dan identik.
- `scripts/run_hybrid_validation.py`: grup latih dan validasi per seed (disimpan sementara di disk), pemilihan hiperparameter, perbandingan di V, 45 model akhir, dan `configs/hybrid_frozen.json` (62 hash).
- `tests/test_hybrid.py`: 6 tes. Total tes 91.
- Hasil V di `docs/hybrid.md`: hybrid lebih tinggi dari placebo di ketiga segmen (misalnya K = 0: +0,0103 [+0,0037, +0,0172]), **dengan bias optimistis besar**, karena round dan hiperparameter dipilih di V hanya untuk model asli. Ranker K = 0 berhenti di 2–42 round.

## 19 Des 2026: keputusan ranker dan hybrid

- Keputusan Faisa: tiga ranker LightGBM LambdaRank (K = 0, K = 5, hangat), top-50 per sumber, label = gain rating, data latih dari rating < T saja (R untuk latih, V untuk validasi), hiperparameter dipilih di V dan dipakai sama untuk placebo dan mode tanpa kepribadian, 5 seed (42–46), dan pembekuan di `configs/hybrid_frozen.json` sebelum uji. Uji menunggu commit dan izin terpisah.
- Tafsiran PRD: K = 0 pada mode tanpa kepribadian = kandidat popularity saja.
- Install disetujui: lightgbm 4.6.0 dan scipy 1.18.1 (versi `~/venvs/ecomrec`), dipatok di `requirements/constraints-ranker.txt`. Dry-run hanya menambah dua paket itu, tidak ada yang diganti; `pip check` bersih. Extra `ranker` ditambah di `pyproject.toml`.
- Rincian di `docs/hybrid.md`.

## 19 Des 2026: generator kuis (validasi saja)

- `src/personarec/quiz.py`: `PersonalityKNN`, `personality_map`, `placebo_map` (permutasi vektor utuh, per seed), `candidate_sources` (mode tanpa kepribadian tanpa kuis), dan `pseudo_cold_split`.
- `scripts/run_quiz_validation.py`: memilih k pada pengguna pseudo-cold, lalu membandingkan kuis, placebo (seed 42), dan popularity. Data uji tidak disentuh.
- `tests/test_quiz.py`: 6 tes. Total tes 85.
- Hasil di `docs/quiz_candidates.md`: k = 100 (tengah grid). Pada validasi, NDCG@10 kuis 0,0485, placebo 0,0451, popularity 0,0461. Semua interval selisih memuat 0.

## 19 Des 2026: keputusan generator kuis

- Keputusan Faisa: generator kandidat kuis = kNN kepribadian (Euclidean ter-z-score, skor = jumlah tetangga dengan rating ≥ 4). k ∈ {10, 50, 100, 200, 500} dipilih lewat validasi pseudo-cold (20% pengguna hangat, seed 42) di dalam data latih. Placebo = permutasi vektor sifat antar 1.819 pengguna. Evaluasi pada data uji ditunda sampai hybrid dibekukan (melindungi AC11). Rincian di `docs/quiz_candidates.md`.

## 19 Des 2026: AC1

- `src/personarec/ac1.py`: ukuran genre per pengguna, OLS R² bertumpuk, uji omnibus permutasi, Spearman dengan peringkat vektor (tanpa scipy), bootstrap bermask, dan Holm.
- `scripts/run_ac1.py`: memeriksa hash, menjalankan analisis pada data latih saja, dan menulis `data/processed/results_ac1_v6.json` (agregat).
- `tests/test_ac1.py`: 6 tes. Total tes 79.
- Hasil di `docs/ac1.md`: **AC1 positif.** Kedua uji omnibus p = 0,0001 (batas resolusi; Holm 0,0002), dengan efek kecil: R² berlebih +0,018 (porsi genre) dan +0,014 (deviasi rating). 16 dari 180 sel Spearman signifikan setelah Holm, |ρ| ≤ 0,19, terutama agreeableness.

## 19 Des 2026: keputusan AC1

- Keputusan Faisa: AC1 dikerjakan sebelum generator kuis, sesuai urutan PRD. Rencana generator kuis disimpan, belum disetujui.
- Ke-13 pilihan AC1 disetujui: data latih saja; 18 genre 32M; porsi genre dan deviasi rating (≥ 5 film per sel); dua uji omnibus permutasi (rata-rata R² OLS, 10.000 permutasi, seed 42); positif jika setidaknya satu p < 0,05 setelah Holm atas dua uji; 180 Spearman deskriptif. Rincian di `docs/ac1.md`, ditulis sebelum data dibaca.

## 19 Des 2026: kandidat konten

- `src/personarec/content.py`: `ContentRecommender` (profil = rata-rata embedding N film terakhir ber-embedding, L2; skor cosine dengan einsum; seri movieId; pengisi popularity).
- `scripts/run_content.py`: pemeriksaan seri, validasi N, evaluasi sekali, dan selisih berpasangan dengan popularity dan ItemKNN k = 20 (eksploratif). Hasil di `data/processed/results_content_v6.json`.
- `tests/test_content_recommender.py`: 7 tes. Total tes 73.
- Hasil di `docs/content_candidates.md`: N = 5 terpilih (tepi bawah grid). NDCG@10 uji hangat 0,0025 dan cold start K = 5 0,0014, jauh di bawah popularity dan ItemKNN; semua interval selisih tidak memuat 0.

## 19 Des 2026: embedding D13 dibuat ulang (satu vektor per teks unik)

- Temuan: teks identik di batch GPU berbeda mendapat vektor berbeda sampai 4,5e-8 (15.753 vektor untuk 15.404 teks), sehingga seri tidak dipecah movieId.
- Keputusan Faisa (pilihan A): setiap teks unik di-embed sekali, dan vektornya dipakai untuk semua film dengan teks itu. Ditambahkan `content.embed_unique`. `scripts/make_embeddings_d13.py` sekarang berhenti kalau jumlah vektor berbeda tidak sama dengan jumlah teks unik.
- Run ulang: 15.404 vektor berbeda. AC8 54,9% (lulus, tidak berubah). Tes baru untuk teks identik. Rincian di `docs/embedding_d13.md`.
- `ContentRecommender` menghitung skor dengan einsum, bukan matmul, karena matmul BLAS memberi skor berbeda sekitar 4e-16 untuk vektor identik.

## 19 Des 2026: keputusan kandidat konten

- Keputusan Faisa: kesebelas pilihan kandidat konten disetujui apa adanya. Profil = rata-rata embedding D13 riwayat (biner, L2); N ∈ {5, 20, 50, semua} dipilih lewat validasi temporal di dalam data latih; film tanpa embedding dilewati dan bukan kandidat; numpy eksak; K = 0 tidak berlaku; pelaporan eksploratif terhadap popularity dan ItemKNN. Rincian di `docs/content_candidates.md`.

## 19 Des 2026: embedding D13

- Install disetujui: torch 2.14.1+cu132, transformers 5.23.0, dan dependensinya (54 paket), semua dipatok ke versi `~/venvs/ai` lewat `requirements/constraints-embed.txt`. Extra `embed` ditambah di `pyproject.toml`.
- `src/personarec/content.py`: teks film (genre + 20 tag teratas < T), embedding MiniLM (mean pooling, L2), dan pencarian tetangga terdekat eksak dengan numpy.
- `scripts/make_embeddings_d13.py`: tahap GPU, AC8, dan cek kewajaran. 31.713 film; AC8 54,9% dari VRAM tersedia (lulus).
- `tests/test_content.py`: 6 tes, total 65.

## 19 Des 2026: keputusan embedding D13

- Keputusan Faisa: embedding teks neural di GPU dari genre dan tag (< T, 20 tag teratas per film), model `all-MiniLM-L6-v2` dengan revisi dipatok, L2, numpy eksak tanpa FAISS (ditunda), ukur AC8. Dependensi `torch` dan `transformers` mengikuti versi di `~/venvs/ai`; install menunggu konfirmasi.
- Cek lingkungan dan lisensi dicatat di `docs/embedding_d13.md`: torch 2.14.1+cu132 jalan di RTX 5060; model apache-2.0, model dasar mit; lisensi data latih model tidak tercantum di model card.

## 19 Des 2026: k ItemKNN ditetapkan

- Keputusan Faisa: k = 20 dipakai apa adanya. k = 20 berada di batas bawah grid, dan skor validasi masih naik saat k mengecil, jadi nilai terbaik mungkin di bawah 20. Grid sengaja tidak diperluas karena angka uji sudah terlihat. Uji tidak dijalankan ulang. Dicatat di `docs/itemknn.md`.

## 19 Des 2026: ItemKNN

- `src/personarec/baselines.py`: `ItemKNN` (cosine biner per blok; tetangga disimpan sampai 200; `set_k`; pengisi popularity).
- `src/personarec/evaluation.py`: `validation_split` (validasi temporal di dalam data latih) dan `history_from`.
- `scripts/run_itemknn.py`: memilih k di validasi, fit ulang, evaluasi sekali, dan menghitung selisih berpasangan dengan popularity (eksploratif).
- `tests/test_itemknn.py`: 8 tes, total 59.
- Hasil di `docs/itemknn.md`: k = 20 terpilih (tepi bawah grid). Hangat setara dengan popularity; pada cold start K = 5, NDCG@10 lebih rendah dari popularity.

## 19 Des 2026: keputusan ItemKNN

- Keputusan Faisa: ItemKNN dibuat baru di repo ini (bukan dari skripsi), dengan sembilan pilihan di `docs/itemknn.md`: cosine biner, skor biner, k ∈ {20, 50, 100, 200} dipilih lewat validasi temporal di dalam data latih, K = 0 tidak berlaku, daftar pendek diisi popularity, numpy dan pandas saja. Hasilnya eksploratif.

## 19 Des 2026: baseline popularity

- `src/personarec/metrics.py`: NDCG@K (gain = rating), Recall@K, HR@K, MAP@10, bootstrap persentil, dan bootstrap berpasangan untuk selisih.
- `src/personarec/baselines.py`: `Popularity` (jumlah rating latih, seri dipecah movieId menaik, film yang dikeluarkan dari kandidat dibuang).
- `src/personarec/evaluation.py`: `user_test_dict` (versi item terlihat) dan `evaluate` (memeriksa bahwa rekomendasi tidak memuat film yang dikeluarkan).
- `scripts/run_popularity.py`: menjalankan baseline, memeriksa jumlah eligible terhadap PRD, dan menulis `data/processed/results_popularity_v6.json`.
- `tests/test_metrics.py`: 13 tes (rumus dihitung tangan, bootstrap, tie-break, kebocoran waktu), total 51.
- `docs/baseline_popularity.md`: tabel hasil per segmen dan versi.

## 19 Des 2026: keputusan evaluasi baseline

- Keputusan Faisa (sebelum angka metrik dihitung): skor popularity = jumlah rating latih, seri dipecah movieId menaik; NDCG dengan gain = rating, diskon log2(posisi + 1); versi item terlihat membuang film uji tak terlihat, kandidat tetap semua film; bootstrap 10.000 resample, persentil 95%, seed 42; definisi umum Recall, HR, dan MAP@10; katalog 35.196 film. D19 ditunda ke AC4, Holm ditunda sampai ada perbandingan. Rincian di `docs/baseline_popularity.md`.

## 19 Des 2026: persiapan evaluasi (baseline popularity dimulai)

- `src/personarec/evaluation.py`: set evaluasi per segmen (uji, film yang dikeluarkan dari kandidat, item terlihat, eligibility dua versi) dan pengaman data latih. Belum ada metrik.
- `tests/test_evaluation.py`: 7 tes, total 38.
- `docs/baseline_popularity.md`: status dan enam keputusan yang belum dijelaskan PRD (skor popularity, gain NDCG, versi item terlihat, bootstrap, metrik sekunder, katalog).
- Jumlah eligible pada data asli cocok dengan PRD: 869/667 (hangat), 324/274 (cold start).

## 19 Des 2026: PRD mencatat deduplikasi

- Keputusan Faisa: angka versi deduplikasi (869 / 489 / 1.944) menjadi angka resmi evaluasi dan dicatat di PRD.
- `docs/PRD.md`: catatan bertanggal di bawah baris versi; tiga angka di tabel "Hasil pembekuan split" (angka v8 disimpan di sampingnya); paragraf deduplikasi; kalimat "869 … rentang 867–891"; butir Edge cases "Rating kembar". Ambang dan keputusan lain tidak berubah.
- Kemudian disetujui dan dimasukkan ke PRD: cara pemilihan acak beserta catatan rekonstruksinya (Split, butir 1), dan format berkas split (Hash berkas input).

## 19 Des 2026: deduplikasi rating

- Keputusan Faisa: rating kembar dideduplikasi, satu baris per (userid, movieId), untuk pelatihan dan evaluasi.
- `src/personarec/data.py`: `dedup_ratings` (menolak kembaran yang tidak identik) dan `load_ratings_dedup`. `load_ratings` tetap mengembalikan data mentah.
- `src/personarec/split.py`: `build_split` dipecah menjadi `build_split` (pilih pengguna dan hitung T dari data mentah) dan `apply_split` (terapkan segmen dan T yang sudah ada). Tambahan `load_frozen_split`: baca segmen dan T dari berkas beku, cek hash, tanpa hitung ulang.
- `scripts/check_dedup_v6.py`: memastikan split v6 tidak bergeser (hash `cff0a085…`, T tetap) dan mengukur dampak deduplikasi.
- `tests/test_dedup.py`: 10 tes baru, total 31.
- `docs/split_v6.md`: keputusan, dampak, dan angka yang berubah (868→869, 488→489, 1.940→1.944). Usulan kalimat PRD diperbarui.
- `data/raw` dan `split_v6_frozen.csv` tidak berubah. (`docs/PRD.md` diubah kemudian, lihat entri di atas.)

## 19 Des 2026: pemulihan split v6

- `pyproject.toml`: paket `personarec` (src layout). Dependensi: numpy, pandas; pytest untuk tes. Tidak ada paket baru.
- `src/personarec/data.py`: pemuat `ratings.csv` dan `personality-data.csv` (spasi setelah koma, nama kolom dibersihkan; kepribadian: baris pertama per userid), hash SHA-256, hash input PRD v8.
- `src/personarec/split.py`: split v6 sesuai PRD v8. Cara pemilihan cold start yang direkonstruksi (`default_rng(42).choice` pada userid terurut) dan format berkas beku yang mereproduksi hash PRD.
- `scripts/make_split_v6.py`: membuat `data/processed/split_v6_frozen.csv` dan `split_v6_meta.json`, mencocokkan 33 angka dan hash dengan PRD v8, serta mengaudit 30 cara pemilihan dan 500 format berkas.
- `scripts/analyze_rating_duplicates.py`: analisis rating kembar (hanya baca).
- `tests/test_split.py`: 21 tes pada data sintetis.
- `docs/split_v6.md`: hasil, audit, rating kembar, usulan kalimat PRD.
- `README.md`: cara menjalankan dan sitasi wajib (Aturan data 3 dan 5).
- Tidak ada perubahan pada `docs/PRD.md` dan data mentah.
