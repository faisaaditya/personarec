# EDA: statistik deskriptif data latih

Keputusan Faisa, 22 Des 2026 ("1 + 2"). Skrip: `scripts/run_eda.py` (numpy dan pandas, tanpa paket baru; sekitar 8 detik). Tabel di bawah disalin dari keluaran skrip.

**Cakupan:** hanya data latih, yaitu rating pengguna hangat dengan t < T setelah deduplikasi (`training_ratings`), dan skor kepribadian pengguna hangat. Rating pengguna cold start dan rating hangat ≥ T tidak dibaca. Keluaran hanya agregat; tidak ada userid atau baris data yang ditulis. Ukuran data mentah dan split ada di `docs/PRD.md` (Data dan sumber; Hasil pembekuan split) dan `docs/split_v6.md`; hubungan kepribadian dan genre di `docs/ac1.md`.

**Ringkasan:**
- Rating per pengguna sangat timpang: median 248, tetapi rata-rata 451,8 dan maksimum 9.284.
- Long-tail kuat: 1% film terpopuler memegang 21,6% rating latih, 10% memegang 72,6%. 28,3% film hanya punya 1 rating dan 59,3% punya ≤ 5 rating. Ini sejalan dengan temuan bahwa ranker pada dasarnya mengikuti popularitas (`docs/candidate_recall.md`).
- 36,8% rating latih jatuh di tahun 2015 (sampai T = 2015-10-03).
- Rating condong ke atas: rata-rata 3,405, modus 4.
- Skor Big Five memakai seluruh skala 1–7; openness paling tinggi (rata-rata 5,35) dan extraversion paling rendah (3,46). Korelasi antarsifat lemah (|ρ| ≤ 0,28).

## Ukuran data latih

| Keterangan | Nilai |
| --- | --- |
| Rating latih (hangat, t < T, setelah deduplikasi) | 646,552 |
| Pengguna dengan rating latih | 1,431 |
| Film dengan rating latih | 24,137 |
| Rentang waktu | 1997-09-17 sampai 2015-10-03 (T = 2015-10-03) |
| Kepadatan (rating / (pengguna × film)) | 1.8719% |

## Rating per pengguna dan per film

|  | Min | Q25 | Median | Q75 | Q90 | Maks | Rata-rata |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Rating per pengguna | 1 | 99.5 | 248 | 607 | 1118 | 9284 | 451.8 |
| Rating per film | 1 | 1 | 3 | 15 | 63 | 1172 | 26.8 |

## Long-tail popularitas film

| Kelompok film | Porsi rating latih |
| --- | --- |
| 1% film terpopuler (241 film) | 21.6% |
| 5% film terpopuler (1,207 film) | 55.4% |
| 10% film terpopuler (2,414 film) | 72.6% |
| 20% film terpopuler (4,827 film) | 86.7% |

| Film dengan | Jumlah | Porsi film |
| --- | --- | --- |
| 1 rating | 6,839 | 28.3% |
| ≤ 5 rating | 14,305 | 59.3% |
| ≥ 100 rating | 1,635 | 6.8% |

## Sebaran nilai rating

| Rating | 0.5 | 1 | 1.5 | 2 | 2.5 | 3 | 3.5 | 4 | 4.5 | 5 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Porsi | 2.0% | 2.5% | 2.3% | 6.3% | 7.8% | 18.3% | 18.9% | 24.3% | 10.2% | 7.5% |

Rata-rata 3.405, median 3.5, simpangan baku 1.006.

## Rating latih per tahun

| Tahun | Rating | Porsi |
| --- | --- | --- |
| 1997 | 379 | 0.1% |
| 1998 | 847 | 0.1% |
| 1999 | 5,141 | 0.8% |
| 2000 | 8,858 | 1.4% |
| 2001 | 10,848 | 1.7% |
| 2002 | 9,701 | 1.5% |
| 2003 | 18,697 | 2.9% |
| 2004 | 17,355 | 2.7% |
| 2005 | 23,892 | 3.7% |
| 2006 | 19,689 | 3.0% |
| 2007 | 19,512 | 3.0% |
| 2008 | 25,097 | 3.9% |
| 2009 | 30,738 | 4.8% |
| 2010 | 37,668 | 5.8% |
| 2011 | 32,410 | 5.0% |
| 2012 | 44,165 | 6.8% |
| 2013 | 41,415 | 6.4% |
| 2014 | 61,958 | 9.6% |
| 2015 | 238,182 | 36.8% |

## Genre (rating latih yang filmnya ada di MovieLens 32M)

Rating latih yang filmnya ada di `movies.csv`: 98.5%. Satu film bisa punya beberapa genre, jadi porsi dijumlah lebih dari 100%.

| Genre | Porsi rating latih |
| --- | --- |
| Drama | 45.6% |
| Comedy | 34.9% |
| Action | 29.0% |
| Thriller | 27.2% |
| Adventure | 22.1% |
| Sci-Fi | 17.1% |
| Romance | 16.9% |
| Crime | 16.4% |
| Fantasy | 11.6% |
| Mystery | 8.5% |
| Horror | 8.1% |
| Children | 8.0% |
| Animation | 7.0% |
| War | 4.9% |
| Musical | 3.5% |
| Documentary | 2.2% |
| Western | 1.8% |
| Film-Noir | 1.0% |

## Skor Big Five pengguna hangat (n = 1,455; skala 1–7)

| Sifat | Rata-rata | SB | Min | Q25 | Median | Q75 | Maks |
| --- | --- | --- | --- | --- | --- | --- | --- |
| openness | 5.35 | 1.05 | 1 | 4.5 | 5.5 | 6 | 7 |
| agreeableness | 4.21 | 1.12 | 1 | 3.5 | 4 | 5 | 7 |
| emotional_stability | 4.54 | 1.40 | 1 | 3.5 | 4.5 | 5.5 | 7 |
| conscientiousness | 4.65 | 1.33 | 1 | 3.5 | 4.5 | 5.5 | 7 |
| extraversion | 3.46 | 1.46 | 1 | 2.5 | 3.5 | 4.5 | 7 |

Korelasi Spearman antarsifat:

|  | openness | agreeableness | emotional_stability | conscientiousness | extraversion |
| --- | --- | --- | --- | --- | --- |
| openness | +1.00 | +0.05 | +0.08 | +0.01 | +0.24 |
| agreeableness | +0.05 | +1.00 | +0.18 | +0.08 | +0.08 |
| emotional_stability | +0.08 | +0.18 | +1.00 | +0.28 | +0.03 |
| conscientiousness | +0.01 | +0.08 | +0.28 | +1.00 | -0.01 |
| extraversion | +0.24 | +0.08 | +0.03 | -0.01 | +1.00 |
