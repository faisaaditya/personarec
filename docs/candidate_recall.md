# Recall kandidat di validasi (22 Des 2026)

Faisa memilih nomor 4: perbaiki recall kandidat dulu, baru uji ulang reranking. Langkah pertama hanya pengukuran, tanpa perubahan kode repo.

**Cara ukur:**
- Pengguna V (pseudo-cold dan hangat validasi). Data uji tidak dibaca.
- Fit generator mengikuti `plan_fits(..., "valid")`: cold fit di R, hangat fit di semua t < T_val.
- Recall = porsi film target relevan (rating ≥ 4) yang ada di daftar, dihitung mikro seperti di `docs/hybrid.md`.
- Konfigurasi generator yang sekarang: ItemKNN k = 20, konten N = 5, kuis k = 100. Hanya panjang daftar yang divariasikan.
- Skrip ada di scratchpad (`recall_valid.py`), tidak di repo.
- Cek kewajaran: gabungan K = 5 @50 = 0,287, sama dengan `docs/hybrid.md`.

| Segmen | Sumber | @20 | @50 | @100 | @200 |
| --- | --- | --- | --- | --- | --- |
| K = 0 (241 pengguna, 690 relevan) | popularity | 0,110 | 0,194 | 0,281 | 0,397 |
| | kuis | 0,123 | 0,204 | 0,290 | 0,410 |
| | **gabungan** (rata-rata ukuran) | 0,148 (27) | **0,241** (65) | 0,328 (128) | 0,455 (258) |
| K = 5 (241, 690) | popularity | 0,110 | 0,194 | 0,281 | 0,397 |
| | ItemKNN | 0,070 | 0,091 | 0,096 | 0,096 |
| | konten | 0,014 | 0,033 | 0,061 | 0,100 |
| | kuis | 0,123 | 0,204 | 0,290 | 0,410 |
| | **gabungan** | 0,180 (57) | **0,287** (131) | 0,380 (242) | 0,510 (455) |
| Hangat (115, 283) | popularity | 0,095 | 0,173 | 0,244 | 0,325 |
| | ItemKNN | 0,088 | 0,170 | 0,254 | 0,339 |
| | konten | 0,018 | 0,021 | 0,032 | 0,042 |
| | kuis | 0,110 | 0,180 | 0,244 | 0,318 |
| | **gabungan** | 0,180 (57) | **0,265** (138) | 0,360 (272) | 0,463 (537) |

Huruf tebal = konfigurasi sekarang (50 per sumber).

- Film relevan yang tidak ada di data fit: 1,3% untuk cold dan 7,4% untuk hangat. Film relevan tanpa embedding: sekitar 3%. Jadi hampir semua film relevan bisa dijangkau.

**Temuan:**
1. **Kehilangan terbesar ada di ranker, bukan di kandidat.** Pada K = 5, pool kandidat memuat 28,7% film relevan, tetapi top-20 ranker hybrid hanya 12% (validasi LLM). Angka itu hampir sama dengan popularity top-20 saja (11,0%).
2. **ItemKNN K = 5 jenuh di 9,6%.** Dengan k = 20 tetangga per film konteks, daftarnya habis sebelum 100 film.
3. **Konten lemah:** 3,3% di @50, 10% di @200.
4. **Kuis setara popularity:** 0,204 vs 0,194 di @50, dan sejalan dengan AC11.
5. Menambah panjang daftar menaikkan recall pool secara hampir linear: K = 5 dari 0,287 menjadi 0,510 di @200, dengan pool sekitar 3,5× lebih besar.

## Diagnosis ranker dan ItemKNN k (22 Des 2026; Faisa: "1 lalu 2")

Hanya data V. Data uji tidak dibaca dan kode repo tidak berubah (skrip scratchpad `ranker_diag.py`). Ranker validasi hybrid (mode kepribadian) direproduksi untuk seed 42–46. Untuk ketiga segmen, round dan NDCG@10 per seed sama persis dengan `configs/hybrid_frozen.json`.

**(1) Ranker, rata-rata 5 seed** (recall = porsi film relevan):

| Segmen | Pool | Ranker top-10 | **Ranker top-20** | Ranker top-50 | **Popularity top-20** | Film sama di top-20 ranker dan popularity | Median posisi relatif film relevan di pool |
| --- | --- | --- | --- | --- | --- | --- | --- |
| K = 0 | 0,241 | 0,079 | **0,119** | 0,203 | **0,110** | 11,8 dari 20 | 0,31 |
| K = 5 | 0,287 | 0,076 | **0,118** | 0,206 | **0,110** | 11,2 dari 20 | 0,22 |
| Hangat | 0,265 | 0,063 | **0,090** | 0,177 | **0,095** | 6,5 dari 20 | 0,24 |

- **Top-20 ranker hampir sama dengan popularity top-20** di ketiga segmen; di segmen hangat malah sedikit di bawahnya. Pada cold start, lebih dari separuh top-20 ranker sama dengan popularity.
- Film relevan yang masuk pool biasanya ditaruh ranker di sepertiga atas (median posisi relatif 0,22–0,31). Mereka masuk top-50 (sekitar 0,20), tetapi tidak naik ke top-20.
- **Ranker K = 0 nyaris tidak belajar:** early stopping di iterasi 2, 7, 42, 4, dan 3.
- **Fitur dominan** (porsi gain, rata-rata seed): fitur popularitas dan film, yaitu `film_log_count`, `film_year`, `film_mean_rating`, dan skor/peringkat popularity, ditambah peringkat kuis. Total porsi fitur sifat 14% (K = 0), 20% (K = 5), dan 18% (hangat). Karena AC11 tidak lulus, porsi ini kemungkinan besar memodelkan noise.

**(2) ItemKNN k = 20 → 100 → 200** (pool gabungan tetap 50 per sumber; sumber lain tidak berubah):

| Segmen | k | ItemKNN @50 | ItemKNN @200 | Recall pool gabungan @50 |
| --- | --- | --- | --- | --- |
| K = 5 | 20 (sekarang) | 0,091 | 0,096 | 0,287 |
| | 100 | 0,144 | 0,254 | 0,281 |
| | 200 | 0,154 | 0,328 | 0,280 |
| Hangat | 20 (sekarang) | 0,170 | 0,339 | 0,265 |
| | 100 | 0,170 | 0,343 | 0,244 |
| | 200 | 0,159 | 0,329 | 0,240 |

- Pada K = 5, k yang lebih besar menaikkan recall ItemKNN sendiri, tetapi **tidak menaikkan pool gabungan**. Film tambahannya sudah dibawa popularity dan kuis, dan sebagian film relevan dari k = 20 justru tergeser. Di hangat tidak ada perbaikan.

**Kesimpulan:** menambah atau mengganti kandidat lewat ItemKNN tidak membantu. Ranker yang ada pada dasarnya mengurutkan menurut popularitas dan atribut film. Untuk pengguna dengan 0–5 rating di data ini, sinyal di luar popularitas lemah.

## Penutupan fase (22 Des 2026; Faisa: "Pilih 1")

Fase ini ditutup tanpa kode baru. Temuan "ranker ≈ popularity" dicatat sebagai keterbatasan di README dan PRD. Opsi popularitas berbasis waktu dan daftar kandidat 100/200 per sumber tidak dikerjakan. Kalau nanti ada perbaikan yang lolos di V, perbandingannya di data uji harus didaftarkan sebagai uji baru, dengan catatan bahwa data uji sudah dipakai dua kali (uji utama dan uji tahap LLM).
