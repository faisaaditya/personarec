# Catatan perubahan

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
