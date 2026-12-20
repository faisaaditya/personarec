# PersonaRec

A two-stage movie recommender that asks new users a ten-item personality questionnaire (TIPI) instead of ratings, built to test one question: **does personality help recommend movies to people with no rating history?**

Under a preregistered test, it did not. Personality scores were no better than the same scores shuffled across users. This repository documents how the system was built, how the evaluation was locked before the test data was opened, and what the null result looks like.

The full specification is in [docs/PRD.md](docs/PRD.md). Decision logs and per-step results are in [docs/](docs/), written in Indonesian.

## Design

- **Data:** Personality 2018 (1,819 users with Big Five scores and about 1M ratings) and MovieLens 32M movie metadata (genres, tags). Split v6 is frozen: 364 cold-start users are held out entirely; for warm users, ratings after a fixed timestamp T are test data.
- **Candidate generation:** popularity, ItemKNN (k = 20), content similarity from MiniLM embeddings of genres and tags (GPU, run once offline), and a personality kNN that recommends what users with similar Big Five scores liked.
- **Ranking:** LightGBM LambdaRank with candidate scores, film features and the five trait scores. There are separate rankers for new users with 0 ratings, new users with 5 ratings, and warm users.
- **Controls:** a placebo model with trait vectors permuted across users, and a no-personality model. Each has 5 seeds and the same pipeline otherwise.
- **Evaluation:** NDCG@10 with rating as gain. Films a user already rated are excluded from candidates. Paired bootstrap (10,000 resamples) gives 95% intervals, with Holm correction across all exploratory intervals.
- **Freezing:** all 45 models, configuration and code are hashed in `configs/hybrid_frozen.json`. Every test script refuses to run unless the hashes match, the manifest is committed and the working tree is clean. Each test ran once; nothing was retuned after results were seen.

## Results

| Question | Result |
| --- | --- |
| Does personality predict genre taste? (training data only) | Yes, weakly: permutation tests significant, about 1.4–1.8 percentage points of variance per genre |
| **Main test:** hybrid vs placebo, new users with 0 ratings, NDCG@10 (n = 324) | **Not better: −0.0010 [−0.0057, +0.0037]** |
| Hybrid vs popularity, new users with 0 ratings | +0.0070 [−0.0006, +0.0147]; not significant after Holm. Placebo and no-personality models gain the same amount |
| Hybrid vs popularity, new users with 5 ratings | +0.0092 [+0.0017, +0.0170] uncorrected; not significant after Holm (p_Holm 0.80) |
| Hybrid vs ItemKNN, warm users | Not better: −0.0019 [−0.0073, +0.0034] |
| Replication of Lu & Kan (2023), NCF with personality vs placebo | Opposite direction: −0.0013 [−0.0043, +0.0017] |
| Rounding the quiz to 3 levels per trait | Negligible loss: +0.0006 [−0.0019, +0.0031] (1.9%) |
| GPU memory (RTX 5060 8 GB, limit 80% of available) | Within limit for every GPU step (peak 54.9%) |

None of the 73 exploratory intervals is significant after Holm correction (smallest p_Holm 0.131). A SASRec comparison was run but is **not concluded**: early stopping halted 3 of its 5 seeds before they learned, so that comparison says nothing about the hybrid.

**Reading:** personality carries a small signal about genre taste in this data, but it did not translate into better top-10 lists. Where the hybrid beats popularity for new users, the shuffled-personality model gains just as much, so the gain comes from the ranking pipeline, not from personality.

**Limitations:** candidate recall on test is low (0.14–0.17 of relevant films reach the ranker), the 0-rating ranker learns little, and for cold-start test rows dated before T the training data is newer than the test data.

## Demo

A static page lets a visitor answer the TIPI, maps the answers to one of 243 profiles (3 levels × 5 traits), and shows the hybrid's precomputed top 10 next to the popularity baseline. The page carries the results above, so it does not claim that personality personalizes the lists.

The profile lists and models are derived from Personality 2018 and are **not published** without written permission from GroupLens. Until then the demo runs locally only. A recording will be added here.

```bash
~/venvs/personarec/bin/python scripts/build_demo.py      # writes data/processed/demo/ (not in git)
~/venvs/personarec/bin/python -m http.server -d data/processed/demo 8000
```

## Reproducing

Raw data is not in the repository (see the data rules in the PRD). Put these files in `data/raw/`: `ratings.csv` and `personality-data.csv` (Personality 2018), and `movies.csv` and `tags.csv` (MovieLens 32M). Use the virtual environment `~/venvs/personarec`.

```bash
~/venvs/personarec/bin/python scripts/make_split_v6.py   # frozen split v6, see docs/split_v6.md
~/venvs/personarec/bin/python scripts/check_dedup_v6.py  # split check + deduplication impact
~/venvs/personarec/bin/python scripts/run_popularity.py  # popularity baseline, docs/baseline_popularity.md
~/venvs/personarec/bin/python scripts/run_itemknn.py     # ItemKNN, docs/itemknn.md
~/venvs/personarec/bin/python scripts/make_embeddings_d13.py  # GPU; needs the 'embed' extra, docs/embedding_d13.md
~/venvs/personarec/bin/python scripts/run_content.py      # content candidates, docs/content_candidates.md
~/venvs/personarec/bin/python scripts/run_ac1.py          # AC1 (training data only), docs/ac1.md
~/venvs/personarec/bin/python scripts/run_quiz_validation.py  # quiz generator, validation only, docs/quiz_candidates.md
~/venvs/personarec/bin/python scripts/run_hybrid_validation.py  # rankers + freezing (no test data), docs/hybrid.md
~/venvs/personarec/bin/python scripts/run_main_test.py  # main test, ONCE, only after commit, docs/main_test.md
~/venvs/personarec/bin/python scripts/run_ac10.py       # AC10 quiz rounding, ONCE, only after commit, docs/ac10.md
~/venvs/personarec/bin/python scripts/run_ac4.py        # AC4 Lu & Kan replication (GPU, ~3 h), ONCE, only after commit, docs/ac4.md
setsid nohup ~/venvs/personarec/bin/python scripts/run_ac3.py > /tmp/ac3.log 2>&1 < /dev/null &  # AC3 (GPU), ONCE, only after commit, docs/ac3.md
~/venvs/personarec/bin/python scripts/build_demo.py     # static demo (no test data), only after commit, docs/demo.md
~/venvs/personarec/bin/python -m pytest -q
```

Training and evaluation use `personarec.data.load_ratings_dedup` and `personarec.split.load_frozen_split` (see docs/split_v6.md). The one-shot scripts refuse to run a second time.

## Data citations and terms

- Nguyen, T.T., Maxwell Harper, F., Terveen, L. et al. Inf Syst Front (2018) 20: 1173. https://doi.org/10.1007/s10796-017-9782-y
- F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context. ACM Transactions on Interactive Intelligent Systems (TiiS) 5, 4. https://doi.org/10.1145/2827872
- Questionnaire: Ten-Item Personality Inventory (Gosling, Rentfrow & Swann, 2003).

This project is not endorsed by the University of Minnesota or the GroupLens Research Group. The data is used for non-commercial research only, and neither the raw data nor files derived from it that contain user IDs are redistributed.
