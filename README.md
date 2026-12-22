# PersonaRec

A new user of a movie site has no ratings yet, so the site has nothing to personalize on. Can a ten-item personality questionnaire (TIPI) stand in for that missing history?

Under a preregistered test, it could not: personality scores were no better than the same scores shuffled across users. A follow-up stage asked whether a small local LLM could rerank the top 20 better than the trained ranker. It could not either.

| New users, NDCG@10, mean of 5 seeds (n = 324) | Difference [95% CI] |
| --- | --- |
| **Main test:** hybrid vs placebo (shuffled personality), 0 ratings | −0.0010 [−0.0057, +0.0037], not better |
| Hybrid vs popularity, 0 ratings | +0.0070 [−0.0006, +0.0147], not significant after Holm |
| **LLM test:** LLM rerank vs hybrid, 5 ratings | −0.0104 [−0.0178, −0.0033], significantly worse |

Each test was registered before the test data was opened and ran once, after the models, configuration and code were frozen by hash. Contents: [How it works](#how-it-works) · [Data at a glance](#data-at-a-glance) · [What I found](#what-i-found) · [Why I built this](#why-i-built-this) · [Run it](#run-it) · [Demo](#demo) · [Full results](#full-results) · [Layout](#layout) · [Limitations](#limitations-and-next-steps) · [Docs](#docs) · [Data citations](#data-citations-and-terms)

## How it works

```mermaid
flowchart LR
    Q["TIPI quiz<br/>Big Five scores"] --> C
    H["0 or 5 ratings (new users)<br/>or full history (warm users)"] --> C
    subgraph C["Candidates, 50 per source"]
        direction TB
        C1["Popularity"] ~~~ C2["ItemKNN, k = 20"] ~~~ C3["Content, MiniLM embeddings"] ~~~ C4["Personality kNN"]
    end
    C --> R["LightGBM LambdaRank<br/>one ranker per segment"]
    R --> T["Top 10"]
    R -. "follow-up stage" .-> L["Qwen3.5-2B reranks the top 20"]
    L -.-> T
```

- **Data:** Personality 2018 (1,819 users with Big Five scores and about 1M ratings) and MovieLens 32M movie metadata (genres, tags). Split v6 is frozen: 364 cold-start users are held out entirely; for warm users, ratings after a fixed timestamp T are test data.
- **Candidate generation:** popularity, ItemKNN (k = 20), content similarity from MiniLM embeddings of genres and tags (GPU, run once offline), and a personality kNN that recommends what users with similar Big Five scores liked.
- **Ranking:** LightGBM LambdaRank with candidate scores, film features and the five trait scores. There are separate rankers for new users with 0 ratings, new users with 5 ratings, and warm users.
- **LLM reranker (follow-up stage):** Qwen3.5-2B (bf16, run locally) scores each of the hybrid's top 20 films with one short prompt: the user's Big Five scores, their 5 context ratings and one film, ending in "Would this user enjoy this movie? Answer Yes or No." The score is log P(Yes) over {Yes, No}, with those two logits computed in fp32. Ties go to the hybrid's order.

Evaluation rules (full version in [docs/PRD.md](docs/PRD.md)):

- **Controls:** a placebo model with trait vectors permuted across users, and a no-personality model. Each has 5 seeds and the same pipeline otherwise. The LLM stage has its own placebo, with shuffled trait scores in the prompt.
- **Metric:** NDCG@10 with rating as gain. Films a user already rated are excluded from candidates.
- **Statistics:** paired bootstrap (10,000 resamples) gives 95% intervals, with Holm correction across all exploratory intervals.
- **Freezing:** all 45 models, configuration and code are hashed in `configs/hybrid_frozen.json`; the LLM stage has its own manifest, `configs/llm_rerank_frozen.json` (model weights hash, prompt template hash, batch size, seeds). Every test script refuses to run unless the hashes match, the manifest is committed and the working tree is clean. Each test ran once; nothing was retuned after results were seen.

## Data at a glance

| | |
| --- | --- |
| Personality 2018 | 1,819 users (≥ 15 ratings) with Big Five scores; 1,028,751 ratings of 35,196 films, 1997-09-17 to 2019-01-25 |
| Film metadata | MovieLens 32M genres and tags; 32,902 of the 35,196 films are in MovieLens 32M |
| Split v6 | 364 cold-start users held out; 1,455 warm users, trained on ratings before T = 2015-10-03 |
| Training data (warm, before T, deduplicated) | 646,552 ratings by 1,431 users of 24,137 films; density 1.87% |
| Ratings per training user | median 248, mean 451.8, max 9,284 |
| Long tail | top 1% of films hold 21.6% of training ratings, top 10% hold 72.6%; 59.3% of films have ≤ 5 ratings |
| Rating values | mean 3.405 on 0.5–5, most common 4 (24.3%); 36.8% of training ratings are from 2015 |
| Big Five (warm users, 1–7) | openness highest (mean 5.35), extraversion lowest (3.46); correlations between traits are weak (\|ρ\| ≤ 0.28) |
| Test rows not seen in training | 26.9% for cold-start users, 39.3% for warm users |
| Personality vs genre taste (training data only) | significant but weak: about 1.4–1.8 percentage points of variance per genre |

All of this uses training data or counts from the frozen split; no test ratings were read. Details: [docs/eda.md](docs/eda.md) (`scripts/run_eda.py`), [docs/PRD.md](docs/PRD.md) (data and split), [docs/split_v6.md](docs/split_v6.md), [docs/ac1.md](docs/ac1.md).

## What I found

- **Personality carries a small signal about genre taste** in this data (training data only: permutation tests significant, about 1.4–1.8 percentage points of variance per genre), but it did not translate into better top-10 lists.
- **Personality was no better than placebo.** Where the hybrid beats popularity for new users, the shuffled-personality model gains just as much, so the gain comes from the ranking pipeline, not from personality.
- **The LLM made the lists significantly worse**, lower in all 5 seeds, and personality in the prompt made no difference.
- **The ranker mostly ranks by popularity.** A post-hoc diagnosis on validation users shows its top 20 is about as good as popularity's top 20; with 0–5 ratings per user, this data gives little signal beyond popularity.

## Why I built this

My undergraduate thesis was on sequential recommendation, which only works once a user has a history. I wanted to face the opposite problem: what can a recommender do for someone with no ratings at all? Personality quizzes are often suggested as the answer, so I built PersonaRec to test that claim properly, with every test registered before I saw the numbers. I also wanted hands-on experience combining a trained ranker with an LLM, and to learn to report a negative result as carefully as a positive one.

## Run it

Raw data is not in the repository (see the data rules in the PRD). Put these files in `data/raw/`: `ratings.csv` and `personality-data.csv` (Personality 2018), and `movies.csv` and `tags.csv` (MovieLens 32M). Use the virtual environment `~/venvs/personarec`.

```bash
~/venvs/personarec/bin/python -m pytest -q
```

Main pipeline (no test data):

```bash
~/venvs/personarec/bin/python scripts/make_split_v6.py   # frozen split v6, see docs/split_v6.md
~/venvs/personarec/bin/python scripts/check_dedup_v6.py  # split check + deduplication impact
~/venvs/personarec/bin/python scripts/run_popularity.py  # popularity baseline, docs/baseline_popularity.md
~/venvs/personarec/bin/python scripts/run_itemknn.py     # ItemKNN, docs/itemknn.md
~/venvs/personarec/bin/python scripts/make_embeddings_d13.py  # GPU; needs the 'embed' extra, docs/embedding_d13.md
~/venvs/personarec/bin/python scripts/run_content.py      # content candidates, docs/content_candidates.md
~/venvs/personarec/bin/python scripts/run_ac1.py          # AC1 (training data only), docs/ac1.md
~/venvs/personarec/bin/python scripts/run_eda.py          # descriptive statistics (training data only), docs/eda.md
~/venvs/personarec/bin/python scripts/run_quiz_validation.py  # quiz generator, validation only, docs/quiz_candidates.md
~/venvs/personarec/bin/python scripts/run_hybrid_validation.py  # rankers + freezing (no test data), docs/hybrid.md
```

One-shot tests (each runs once, only after commit; the scripts refuse to run a second time):

```bash
~/venvs/personarec/bin/python scripts/run_main_test.py  # main test, docs/main_test.md
~/venvs/personarec/bin/python scripts/run_ac10.py       # AC10 quiz rounding, docs/ac10.md
~/venvs/personarec/bin/python scripts/run_ac4.py        # AC4 Lu & Kan replication (GPU, ~3 h), docs/ac4.md
setsid nohup ~/venvs/personarec/bin/python scripts/run_ac3.py > /tmp/ac3.log 2>&1 < /dev/null &  # AC3 (GPU), docs/ac3.md
```

LLM stage:

```bash
HF_HUB_OFFLINE=1 ~/venvs/personarec/bin/python scripts/run_llm_rerank_validation.py --smoke  # GPU, 30 validation users, no NDCG
HF_HUB_OFFLINE=1 ~/venvs/personarec/bin/python scripts/run_llm_rerank_validation.py  # GPU, ~45 min, writes configs/llm_rerank_frozen.json
HF_HUB_OFFLINE=1 ~/venvs/personarec/bin/python scripts/run_llm_rerank_test.py  # GPU, ~80 min, ONCE, only after commit
```

The LLM scripts expect Qwen/Qwen3.5-2B at revision `15852e8c` in the local Hugging Face cache (about 4.6 GB, checked by SHA-256) and refuse to start unless 5 GiB of GPU memory can actually be allocated. On WSL2 that allocation fails far below the free VRAM when Windows itself is short of RAM; closing Docker Desktop and other heavy Windows apps fixed it (details in docs/llm_rerank_feasibility.md).

Training and evaluation use `personarec.data.load_ratings_dedup` and `personarec.split.load_frozen_split` (see docs/split_v6.md).

## Demo

A static page lets a visitor answer the TIPI, maps the answers to one of 243 profiles (3 levels × 5 traits), and shows the hybrid's precomputed top 10 next to the popularity baseline. The page carries the results above, so it does not claim that personality personalizes the lists.

The profile lists and models are derived from Personality 2018 and are **not published** without written permission from GroupLens. Until then the demo runs locally only.

```bash
~/venvs/personarec/bin/python scripts/build_demo.py      # static demo (no test data), only after commit, docs/demo.md; writes data/processed/demo/ (not in git)
~/venvs/personarec/bin/python -m http.server -d data/processed/demo 8000
```

## Full results

### Main pipeline

| Question | Result |
| --- | --- |
| Does personality predict genre taste? (training data only) | Yes, weakly: permutation tests significant, about 1.4–1.8 percentage points of variance per genre |
| **Main test:** hybrid vs placebo, new users with 0 ratings, NDCG@10 (n = 324) | **Not better: −0.0010 [−0.0057, +0.0037]** |
| Hybrid vs popularity, new users with 0 ratings | +0.0070 [−0.0006, +0.0147]; not significant after Holm. Placebo and no-personality models gain the same amount |
| Hybrid vs popularity, new users with 5 ratings | +0.0092 [+0.0017, +0.0170] uncorrected; not significant after Holm (p_Holm 0.80) |
| Hybrid vs ItemKNN, warm users | Not better: −0.0019 [−0.0073, +0.0034] |
| Replication of Lu & Kan (2023), NCF with personality vs placebo | Opposite direction: −0.0013 [−0.0043, +0.0017] |
| Rounding the quiz to 3 levels per trait | Negligible loss: +0.0006 [−0.0019, +0.0031] (1.9%) |
| GPU memory (RTX 5060 8 GB, limit 80% of available) | Within limit for every GPU step (peak 54.9% before the LLM stage; LLM reranker 3.79 GiB, about 63% of the ~6.0 GiB that could be allocated) |

In the main test, none of the 73 exploratory intervals is significant after Holm correction (smallest p_Holm 0.131). A SASRec comparison was run but is **not concluded**: early stopping halted 3 of its 5 seeds before they learned, so that comparison says nothing about the hybrid.

### LLM reranking (follow-up stage)

Registered before validation: LLM rerank vs hybrid, new users with 5 ratings, NDCG@10, mean over 5 seeds, paired bootstrap, pass if the 95% interval is above 0. The test ran once, after validation and freezing.

| New users with 5 ratings, n = 324 | NDCG@10 [95%] |
| --- | --- |
| Hybrid (top 10 of the ranker) | 0.0346 [0.0254, 0.0445] |
| LLM rerank of the hybrid's top 20 | 0.0243 [0.0175, 0.0317] |
| LLM rerank, shuffled personality in the prompt | 0.0251 [0.0181, 0.0329] |

- **LLM − hybrid: −0.0104 [−0.0178, −0.0033].** The test fails: the LLM is significantly worse, lower in all 5 seeds.
- **LLM − placebo: −0.0008 [−0.0024, +0.0006].** Personality in the prompt has no measurable effect.
- New users with 0 ratings (exploratory, Holm over 3 intervals): LLM − hybrid −0.0113 [−0.0192, −0.0038], p_Holm 0.010.
- Two design changes were made on validation users before any NDCG was computed: a listwise prompt (pick one of A–T) was dropped because the model picked mostly by label position, and the Yes/No logits were moved to fp32 because bf16 left only about 6 distinct scores out of 20 per user.

### Post-hoc diagnosis: the ranker mostly ranks by popularity

After both tests, the frozen rankers were reproduced exactly on validation users (no test data, 5 seeds) to see where relevant films are lost. Details are in [docs/candidate_recall.md](docs/candidate_recall.md); the measurement scripts were one-off and are not in the repository.

| Validation users | Relevant films in the candidate pool | Ranker top 20 | Popularity top 20 |
| --- | --- | --- | --- |
| New, 0 ratings | 0.241 | 0.119 | 0.110 |
| New, 5 ratings | 0.287 | 0.118 | 0.110 |
| Warm | 0.265 | 0.090 | 0.095 |

- The ranker's top 20 is about as good as popularity's top 20, and for new users more than half of its 20 films are the same. Relevant films in the pool usually land in the top third of the ranker's list but not in the top 20.
- The 0-rating rankers stop after 2, 7, 42, 4 and 3 boosting rounds. Most of the gain comes from popularity and film features (number of ratings, year, mean rating, popularity score); trait features take 14–20%, which given the main test is most likely noise.
- More ItemKNN neighbours (k = 100 or 200 instead of 20) raise ItemKNN's own recall for new users with 5 ratings (0.09 to about 0.15 at 50) but not the pool's (0.287 to 0.281 and 0.280), and lower it for warm users (0.265 to about 0.24).

## Layout

```
configs/                 frozen manifests: hybrid_frozen.json, llm_rerank_frozen.json
requirements/            version constraints for the 'ranker' and 'embed' extras
scripts/                 split, one run script per experiment, one-shot test scripts, demo build
src/personarec/data.py, split.py        raw data loading, deduplication, frozen split v6
src/personarec/evaluation.py, metrics.py, final_eval.py   evaluation sets, NDCG and paired bootstrap, main test helpers
src/personarec/baselines.py, content.py, quiz.py, quiz_levels.py   popularity, content embeddings, quiz candidates, quiz rounding
src/personarec/hybrid.py                multi-source candidates and LightGBM LambdaRank
src/personarec/llm_rerank.py            Qwen3.5-2B top-20 reranker (pointwise Yes/No)
src/personarec/ac1.py, ncf.py, sasrec.py   AC1 test, Lu & Kan NCF replication, SASRec
src/personarec/demo.py                  TIPI scoring and the 243 demo profiles
tests/                   pytest
demo/index.html          static demo page (reads profiles.json built locally)
docs/                    PRD, decision logs and per-step results (Indonesian)
```

## Limitations and next steps

- **Main pipeline:** candidate recall on test is low (0.14–0.17 of relevant films reach the ranker), the 0-rating ranker learns little, and for cold-start test rows dated before T the training data is newer than the test data.
- **LLM stage:** one small model (2B) and one prompt template; only about 7–8% of relevant test films reach the top 20, which caps what any reranker can gain.
- **Ranker ≈ popularity:** with 0–5 ratings per user, this data gives little signal beyond popularity, and better candidates alone would not fix the ranking (see the diagnosis above).
- **Next steps:** this phase is closed here. Any new comparison on the test users would have to be registered as a new test, and the test data has already been used twice.

## Docs

Written in Indonesian.

- [docs/PRD.md](docs/PRD.md): problem, data rules, split, metrics, acceptance criteria, decisions
- [docs/CHANGELOG.md](docs/CHANGELOG.md): dated log of every change and decision
- [docs/split_v6.md](docs/split_v6.md): frozen split v6 and deduplication
- [docs/eda.md](docs/eda.md): descriptive statistics of the training data
- [docs/baseline_popularity.md](docs/baseline_popularity.md), [docs/itemknn.md](docs/itemknn.md): baselines
- [docs/embedding_d13.md](docs/embedding_d13.md), [docs/content_candidates.md](docs/content_candidates.md): MiniLM embeddings and content candidates
- [docs/ac1.md](docs/ac1.md): personality vs genre taste (training data only)
- [docs/quiz_candidates.md](docs/quiz_candidates.md): personality kNN candidates
- [docs/hybrid.md](docs/hybrid.md): rankers, validation and freezing
- [docs/main_test.md](docs/main_test.md): main test results
- [docs/ac3.md](docs/ac3.md), [docs/ac4.md](docs/ac4.md), [docs/ac10.md](docs/ac10.md): SASRec, Lu & Kan replication, quiz rounding
- [docs/demo.md](docs/demo.md): static demo
- [docs/llm_rerank_feasibility.md](docs/llm_rerank_feasibility.md), [docs/bench_qwen35_2b.json](docs/bench_qwen35_2b.json): LLM stage, from feasibility to test
- [docs/candidate_recall.md](docs/candidate_recall.md): candidate recall and ranker diagnosis (validation only)

## Data citations and terms

- Nguyen, T.T., Maxwell Harper, F., Terveen, L. et al. Inf Syst Front (2018) 20: 1173. https://doi.org/10.1007/s10796-017-9782-y
- F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context. ACM Transactions on Interactive Intelligent Systems (TiiS) 5, 4. https://doi.org/10.1145/2827872
- Questionnaire: Ten-Item Personality Inventory (Gosling, Rentfrow & Swann, 2003).
- LLM: Qwen3.5-2B (Qwen team, Apache-2.0), used locally; the weights are not redistributed.

This project is not endorsed by the University of Minnesota or the GroupLens Research Group. The data is used for non-commercial research only, and neither the raw data nor files derived from it that contain user IDs are redistributed.
