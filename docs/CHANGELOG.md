# Catatan perubahan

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
