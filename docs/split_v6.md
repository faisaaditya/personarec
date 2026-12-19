# Split v6: pemulihan dan audit (19 Des 2026)

Dokumen ini mencatat cara split v6 (dibekukan di PRD v6, dicatat di PRD v8) dibuat ulang dari data mentah. Tujuannya **memulihkan split yang sudah dibekukan**, bukan membuat split baru. Semua angka di sini agregat dan tidak memuat userid.

## Cara menjalankan

```bash
~/venvs/personarec/bin/python scripts/make_split_v6.py            # split + audit, ~40 detik
~/venvs/personarec/bin/python scripts/analyze_rating_duplicates.py # analisis rating kembar di data mentah (hanya baca)
~/venvs/personarec/bin/python scripts/check_dedup_v6.py           # split tidak bergeser + dampak deduplikasi
~/venvs/personarec/bin/python -m pytest -q                         # tes pada data sintetis
```

`make_split_v6.py` berhenti dengan kode keluar 1, tanpa menulis berkas, jika hash input, salah satu angka PRD v8, atau hash `split_v6_frozen.csv` tidak cocok.

Keluaran di `data/processed/` (diabaikan git, Aturan data 1):

- `split_v6_frozen.csv`: `userid,segment`
- `split_v6_meta.json`: T, seed, aturan, hash input dan hash split, statistik, audit cara pemilihan, audit format
- `rating_duplicates_v6.json`: hasil analisis rating kembar (data mentah)
- `dedup_impact_v6.json`: pengecekan split dan dampak deduplikasi

## Hasil

- Hash keempat input sama dengan PRD v8.
- Semua 33 angka yang dicek sama dengan PRD v8 (tabel di bawah).
- `split_v6_frozen.csv` memiliki SHA-256 `cff0a085c56e500c0d72b7b4be1734b3d45ecf3d341641caf08d7d6d567aef65`, **sama penuh dengan hash di PRD v8**. Jadi isi berkas yang dipulihkan identik byte demi byte dengan berkas v6.

| Keterangan | PRD v8 | Hasil |
| --- | --- | --- |
| Baris file kepribadian / userid unik | 1.834 / 1.820 | 1.834 / 1.820 |
| Baris berlebih (identik penuh / userid dengan baris berbeda) | 14 (13 / 1) | 14 (13 / 1) |
| Rating / film unik | 1.028.751 / 35.196 | 1.028.751 / 35.196 |
| Rentang timestamp | 1997-09-17 16:40:20 – 2019-01-25 01:31:17 | sama |
| Rating yang berbagi (pengguna, detik) dengan rating sebelumnya | 6% | 5,99% |
| Pengguna < 15 rating | 1 | 1 |
| movieId ada di 32M / tidak ada | 32.902 / 2.294 | 32.902 / 2.294 |
| Rating film tanpa pemetaan (semua / ≥ 4) | 17.604 / 7.518 | 17.604 / 7.518 |
| Pengguna eligible | 1.819 | 1.819 |
| Cold start / hangat | 364 / 1.455 | 364 / 1.455 |
| T | 2015-10-03 16:28:17 | 2015-10-03 16:28:17 |
| Hangat tanpa rating ≥ T / dengan | 401 / 1.054 | 401 / 1.054 |
| Hangat dengan riwayat latih / tanpa | 1.030 / 24 | 1.030 / 24 |
| Eligible hangat (semua item / item terlihat) | 868 / 667 | 868 / 667 |
| Eligible cold start (semua item / item terlihat) | 324 / 274 | 324 / 274 |
| Baris uji cold start (≥ T / < T) | 1.820 (1.276 / 544) | 1.820 (1.276 / 544) |
| Baris uji cold start tidak terlihat di latih | 488 | 488 |
| Baris uji hangat / tidak terlihat di latih | 4.941 / 1.940 | 4.941 / 1.940 |

## Detail yang tidak tertulis di PRD v8

### Cara pemilihan acak

PRD v8 hanya menulis "dipilih acak dengan seed 42". Cara yang dipakai:

> userid eligible diurutkan menaik (urutan string), lalu `np.random.default_rng(42).choice(1819, 364, replace=False)` memberi indeks pengguna cold start.

Cara ini **direkonstruksi dari kecocokan angka**, lalu disetujui Faisa pada 19 Des 2026. Bukti pendukungnya: hash `split_v6_frozen.csv` yang dihasilkan sama penuh dengan hash di PRD v8.

Pencarian dilakukan pada 30 kombinasi: 10 fungsi acak × 3 urutan userid. Daftar ini ditetapkan sebelum dijalankan. Untuk setiap kombinasi, split dibangun dengan kode yang sama (`build_split(..., cold_users=...)`). Hasil lengkapnya ada di `split_v6_meta.json` → `selection_method_search`.

| Urutan userid | Fungsi | T | Cocok semua angka |
| --- | --- | --- | --- |
| diurutkan menaik | `default_rng.permutation[:364]` | 2015-10-02 12:31:55 | |
| diurutkan menaik | **`default_rng.choice`** | **2015-10-03 16:28:17** | **ya** |
| diurutkan menaik | `default_rng.shuffle[:364]` | 2015-10-02 12:31:55 | |
| diurutkan menaik | `default_rng.permutation[-364:]` | 2015-10-03 17:55:37 | |
| diurutkan menaik | `RandomState.permutation[:364]` | 2015-10-02 09:54:58 | |
| diurutkan menaik | `RandomState.choice` | 2015-10-02 09:54:58 | |
| diurutkan menaik | `RandomState.shuffle[:364]` | 2015-10-02 09:54:58 | |
| diurutkan menaik | `RandomState.permutation[-364:]` | 2015-10-02 12:32:11 | |
| diurutkan menaik | `pandas.sample(n=364)` | 2015-10-02 09:54:58 | |
| diurutkan menaik | `pandas.sample(frac=0.2)` | 2015-10-02 09:54:58 | |
| kemunculan di `ratings.csv` | `default_rng.permutation[:364]` | 2015-10-02 12:32:32 | |
| kemunculan di `ratings.csv` | `default_rng.choice` | 2015-10-08 14:13:16 | |
| kemunculan di `ratings.csv` | `default_rng.shuffle[:364]` | 2015-10-02 12:32:32 | |
| kemunculan di `ratings.csv` | `default_rng.permutation[-364:]` | 2015-10-05 07:03:38 | |
| kemunculan di `ratings.csv` | `RandomState.permutation[:364]` | 2015-10-03 14:57:52 | |
| kemunculan di `ratings.csv` | `RandomState.choice` | 2015-10-03 14:57:52 | |
| kemunculan di `ratings.csv` | `RandomState.shuffle[:364]` | 2015-10-03 14:57:52 | |
| kemunculan di `ratings.csv` | `RandomState.permutation[-364:]` | 2015-10-02 23:05:57 | |
| kemunculan di `ratings.csv` | `pandas.sample(n=364)` | 2015-10-03 14:57:52 | |
| kemunculan di `ratings.csv` | `pandas.sample(frac=0.2)` | 2015-10-03 14:57:52 | |
| kemunculan di `personality-data.csv` | (10 fungsi yang sama) | sama dengan baris `ratings.csv` | |

Urutan kemunculan userid di kedua file mentah sama, jadi hasil kedua kelompok itu identik.

### Format berkas `split_v6_frozen.csv`

Untuk mencocokkan hash berawalan `cff0a085`, saya mencoba 500 format: 5 urutan baris × 5 pasangan nama kolom × 5 pasangan label segmen × dengan/tanpa index × `\n`/`\r\n`. Semuanya ditulis dengan `pandas.to_csv` dalam UTF-8 tanpa BOM. Rinciannya ada di `split_v6_meta.json` → `format_search`. Hanya satu format yang cocok, dan hash-nya sama penuh dengan PRD:

- kolom `userid,segment`
- label `cold` dan `warm`
- baris `cold` dulu, lalu `warm`, masing-masing diurutkan menurut userid menaik
- tanpa index, akhir baris `\n`, UTF-8

Format ini sekarang menjadi konstanta di `src/personarec/split.py` (`SEGMENT_COLD`, `SEGMENT_WARM`, `Split.segments()`, `frozen_csv_bytes()`).

### Detail implementasi lain

- **T:** `np.quantile` dengan interpolasi linear pada detik epoch, lalu dibulatkan ke bawah ke detik. Metode `lower`, `higher`, dan `nearest` memberi T yang sama pada data ini.
- **Urutan:** `(timestamp, movieId)` menaik dengan sort stabil (mergesort). Baris kembar identik (lihat di bawah) tetap dalam urutan file. Karena isinya identik, urutan di antara keduanya tidak mengubah hasil.
- **Latih hangat:** `t < T`. **Uji hangat:** 5 rating terakhir dengan `t ≥ T`.
- **Item terlihat:** movieId yang punya rating di latih hangat.
- **Parsing:** file Personality 2018 memakai spasi setelah koma, dan nama kolomnya `useri`, `movie_id`, `tstamp`.

## Rating kembar di data mentah (sebelum keputusan deduplikasi)

Ada 8.322 baris berlebih dengan pasangan (userid, movieId) yang sama. **Semuanya identik penuh**: rating dan timestamp sama. Tidak ada pasangan userid+movieId dengan rating berbeda (0) atau waktu berbeda (0).

| Keterangan | Nilai |
| --- | --- |
| Pasangan (userid, movieId) yang berulang | 5.221 (4.778 muncul 2×, 443 muncul 9×) |
| Pengguna yang punya rating kembar | 7 (semuanya eligible): 2 cold start, 5 hangat |
| Uji hangat: baris yang filmnya muncul ≥ 2× dalam 5 uji pengguna yang sama | 21 baris, 5 pengguna |
| Uji hangat: baris yang filmnya juga dirating di luar 5 uji | 9 baris, 5 pengguna |
| Uji hangat: baris yang filmnya juga ada di latih | 0 |
| Uji cold start: baris yang filmnya muncul ≥ 2× dalam 5 uji | 8 baris, 2 pengguna |
| Uji cold start: baris yang filmnya juga dirating di luar 5 uji | 2 baris, 2 pengguna |
| Uji cold start: baris yang filmnya juga ada di konteks K = 5 | 0 |
| Konteks K = 5: baris yang filmnya muncul ≥ 2× | 8 baris, 2 pengguna |
| Latih hangat: baris dalam grup kembar | 8.680 baris, 5 pengguna |
| Pengguna eligible hangat yang semua film relevan di ujinya juga dirating di luar uji | 1 |
| Sama, untuk cold start | 0 |

Interaksi dengan aturan PRD:

- **Aturan 6 / D18 (Kandidat evaluasi):** film yang dirating di luar 5 uji dikeluarkan dari kandidat. Untuk 11 baris uji (9 hangat, 2 cold start), film ujinya sendiri juga dirating di luar uji. Kalau aturan dibaca harfiah, film uji itu terbuang dari kandidat. Pada 1 pengguna hangat, ini berlaku untuk semua film relevannya.
- **Uji dengan film ganda:** 7 pengguna punya film yang sama lebih dari sekali dalam 5 ujinya, sehingga ujinya berisi kurang dari 5 film berbeda.
- **Konteks K = 5 dan uji cold start** tidak berbagi film. **Latih dan uji hangat** juga tidak, karena kembarannya punya detik yang sama dan selalu berada di sisi T yang sama.

## Keputusan deduplikasi (19 Des 2026)

**Keputusan Faisa:** rating kembar dideduplikasi, satu baris per pasangan (userid, movieId). Semua kembaran identik penuh, jadi baris mana pun yang dipilih hasilnya sama. Kode menyimpan baris pertama menurut urutan file, dan menolak (`ValueError`) jika suatu saat ada kembaran dengan rating atau waktu berbeda.

**Split v6 tidak berubah.** Deduplikasi tidak dipakai saat membuat split. Pelatihan dan evaluasi membaca segmen dan T dari berkas beku, lalu menerapkannya ke rating yang sudah dideduplikasi:

```python
from personarec.data import load_ratings_dedup
from personarec.split import load_frozen_split

ratings = load_ratings_dedup("data/raw/ratings.csv")
split = load_frozen_split("data/processed/split_v6_frozen.csv", "data/processed/split_v6_meta.json", ratings)
```

`load_frozen_split` mengecek hash berkas beku terhadap meta dan PRD v8, lalu memakai `T_epoch_seconds` dari meta tanpa menghitung ulang. Ini perlu, karena **T yang dihitung ulang setelah deduplikasi bergeser ke 2015-10-04 11:17:04**: baris kembar ikut terhitung dalam kuantil 80%. Pengguna cold start dan jumlah pengguna eligible tidak berubah oleh deduplikasi.

Hasil `scripts/check_dedup_v6.py`:

- Hash `split_v6_frozen.csv` masih `cff0a085…`.
- Pembangunan ulang dari rating mentah menghasilkan byte yang sama.
- T masih 2015-10-03 16:28:17, dan jalur deduplikasi memakai pengguna dan T yang sama.

### Dampak pada baris uji

Deduplikasi membuang 8.322 baris dari 7 pengguna (2 cold start, 5 hangat). Baris uji semua pengguna lain identik sebelum dan sesudah deduplikasi.

| Keterangan | Sebelum | Sesudah |
| --- | --- | --- |
| Uji hangat, 5 pengguna kembar: baris / film berbeda | 25 / 13 | 25 / 25 |
| Uji cold start, 2 pengguna kembar: baris / film berbeda | 10 / 6 | 10 / 10 |
| Baris uji dengan film ganda (hangat / cold start) | 21 / 8 | 0 / 0 |
| D18: baris uji yang filmnya juga dirating di luar 5 uji (hangat / cold start) | 9 / 2 | 0 / 0 |
| D18: pengguna eligible yang semua film relevannya terkena | 1 hangat | 0 |

Ketujuh pengguna tetap punya 5 baris uji, dan sekarang berisi 5 film berbeda, karena setiap pengguna punya cukup rating berbeda untuk mengisi jendela uji. Masalah D18 hilang sepenuhnya. Ini memang konsekuensi deduplikasi: setelah satu baris per (pengguna, film), film uji tidak mungkin dirating lagi di luar uji.

### Angka yang berbeda dari tabel PRD v8

Tiga angka di tabel "Hasil pembekuan split" berubah. Ketiganya hanya berasal dari pengguna kembar, karena jendela 5 uji mereka sekarang memuat film yang sebelumnya tergeser oleh salinan:

| Keterangan | PRD v8 (tanpa dedup) | Dengan dedup |
| --- | --- | --- |
| Pengguna hangat eligible (semua item) | 868 | **869** |
| Baris uji cold start tidak terlihat di latih | 488 (26,8%) | **489 (26,9%)** |
| Baris uji hangat tidak terlihat di latih | 1.940 (39,3%) | **1.944 (39,3%)** |

- **869:** satu pengguna hangat kembar sebelumnya punya 5 baris uji yang hanya berisi 3 film, semuanya dengan rating < 4. Setelah deduplikasi, ujinya berisi 5 film berbeda, termasuk 2 film relevan.
- Angka lain tidak berubah: 401, 1.054, 1.030, 24, 667, 324, 274, 1.820 (1.276 / 544), 4.941. Himpunan item terlihat (film di latih hangat) juga tetap sama.

Split v6 (pengguna dan T) tidak berubah. Yang berubah hanya isi jendela uji ketujuh pengguna itu.

## Usulan kalimat untuk PRD

Status 19 Des 2026: usulan deduplikasi, tiga angka baru, dan kalimat 867–891 sudah masuk `docs/PRD.md`. Usulan cara pemilihan acak dan format berkas juga sudah masuk (disetujui 19 Des 2026).

Usulan untuk bagian "Split dan titik prediksi", butir 1, setelah "dipilih acak dengan seed 42":

> Cara pemilihan: userid eligible diurutkan menaik, lalu `np.random.default_rng(42).choice(1819, 364, replace=False)` memberi indeks pengguna cold start. Cara ini tidak tertulis di v6. Cara ini direkonstruksi pada 19 Des 2026: dari 30 kombinasi generator dan urutan userid, hanya cara ini yang mereproduksi T dan semua angka di tabel pembekuan. Hash `split_v6_frozen.csv` hasil rekonstruksi sama dengan hash yang tercatat (`cff0a085…`).

Usulan untuk bagian "Hash berkas input", setelah hash `split_v6_frozen.csv`:

> Format berkas: kolom `userid,segment`, label `cold`/`warm`, baris `cold` dulu lalu `warm`, masing-masing diurutkan menurut userid, tanpa index, akhir baris `\n`, UTF-8.

Usulan untuk "Edge cases" (menggantikan usulan sebelumnya):

> **Rating kembar (diputuskan 19 Des 2026):** `ratings.csv` memuat 8.322 baris rating identik penuh (7 pengguna, 5.221 pasangan pengguna-film; tidak ada kembaran dengan rating atau waktu berbeda). Untuk pelatihan dan evaluasi, rating dideduplikasi menjadi satu baris per (userid, movieId). Split v6 (pengguna dan T) dibuat dari data mentah dan tidak berubah; T dibaca dari `split_v6_meta.json` dan tidak dihitung ulang (jika dihitung ulang setelah deduplikasi, T bergeser ke 2015-10-04 11:17:04). Setelah deduplikasi, tidak ada film ganda di jendela uji dan tidak ada film uji yang juga dirating di luar uji (D18).

Usulan untuk tabel "Hasil pembekuan split": tambahkan kolom atau catatan untuk versi dengan deduplikasi, yang dipakai untuk pelatihan dan evaluasi:

> Dengan deduplikasi (19 Des 2026): pengguna hangat eligible (semua item) 869; baris uji cold start tidak terlihat di latih 489 (26,9%); baris uji hangat tidak terlihat di latih 1.944 (39,3%). Angka lain sama.

Kalimat terakhir di bawah tabel ("Jumlah 868 … dalam rentang 867–891") juga perlu disesuaikan: 869 masih berada dalam rentang itu.
