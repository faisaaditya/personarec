# PersonaRec

Sistem rekomendasi film two-stage yang memakai kuis kepribadian untuk pengguna baru. Spesifikasi lengkap ada di [docs/PRD.md](docs/PRD.md).

## Persiapan

Data mentah tidak ada di repo (lihat Aturan data di PRD). Letakkan berkas berikut di `data/raw/`:
`ratings.csv` dan `personality-data.csv` (Personality 2018), serta `movies.csv` dan `tags.csv` (MovieLens 32M).

```bash
~/venvs/personarec/bin/python scripts/make_split_v6.py   # split v6 beku, lihat docs/split_v6.md
~/venvs/personarec/bin/python scripts/check_dedup_v6.py  # split tetap + dampak deduplikasi
~/venvs/personarec/bin/python scripts/run_popularity.py  # baseline popularity, lihat docs/baseline_popularity.md
~/venvs/personarec/bin/python scripts/run_itemknn.py     # ItemKNN, lihat docs/itemknn.md
~/venvs/personarec/bin/python scripts/make_embeddings_d13.py  # GPU; butuh extra 'embed', lihat docs/embedding_d13.md
~/venvs/personarec/bin/python scripts/run_content.py      # kandidat konten D13, lihat docs/content_candidates.md
~/venvs/personarec/bin/python scripts/run_ac1.py          # AC1 (data latih saja), lihat docs/ac1.md
~/venvs/personarec/bin/python scripts/run_quiz_validation.py  # generator kuis, validasi saja; lihat docs/quiz_candidates.md
~/venvs/personarec/bin/python scripts/run_hybrid_validation.py  # ranker + pembekuan (tanpa data uji); lihat docs/hybrid.md
~/venvs/personarec/bin/python scripts/run_main_test.py  # uji utama, SEKALI, hanya setelah commit; lihat docs/main_test.md
~/venvs/personarec/bin/python scripts/run_ac10.py       # AC10 pembulatan kuis, SEKALI, hanya setelah commit; lihat docs/ac10.md
~/venvs/personarec/bin/python scripts/run_ac4.py        # AC4 replikasi Lu dan Kan (GPU, ~2 jam), SEKALI, hanya setelah commit; lihat docs/ac4.md
setsid nohup ~/venvs/personarec/bin/python scripts/run_ac3.py > /tmp/ac3.log 2>&1 < /dev/null &  # AC3 (GPU), SEKALI, hanya setelah commit; lihat docs/ac3.md
~/venvs/personarec/bin/python -m pytest -q
```

Pelatihan dan evaluasi memakai `personarec.data.load_ratings_dedup` dan `personarec.split.load_frozen_split` (lihat docs/split_v6.md).

## Sitasi data

- Nguyen, T.T., Maxwell Harper, F., Terveen, L. et al. Inf Syst Front (2018) 20: 1173. https://doi.org/10.1007/s10796-017-9782-y
- F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context. ACM Transactions on Interactive Intelligent Systems (TiiS) 5, 4. https://doi.org/10.1145/2827872

Proyek ini tidak didukung secara resmi oleh University of Minnesota atau GroupLens Research Group. Data dipakai hanya untuk riset non-komersial.
