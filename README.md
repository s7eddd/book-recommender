# Book Recommendation Engine

![tests](https://github.com/s7eddd/book-recommender/actions/workflows/ci.yml/badge.svg)

A "you might also like" engine trained on **6 million ratings** from **53,424 readers** and **10,000 books** ([goodbooks-10k](https://github.com/zygmuntz/goodbooks-10k)). I compared four approaches, from a simple bestseller list to matrix factorisation, using offline ranking metrics, a second check on readers' real to-read shelves and a cold-start test for new users.

**Main result:** the best model (EASE) puts a book the reader actually liked in their top 10 for **94% of readers**, against 45% for a bestseller list. Its ranking quality (NDCG@10) is **4.6x higher**, and it recommends from **51% of the catalogue** instead of the same 39 bestsellers.

## Why this matters

The same approach works for products in e-commerce, offers in banking, content on streaming apps and routes or add-ons in airlines. Better top 10 lists mean more clicks and sales, and wider catalogue coverage means the long tail of products actually gets seen.

## How it was evaluated

* **Hold-out:** 20% of every reader's ratings were hidden. A recommendation counts as a hit if the reader gave that hidden book **4 or 5 stars**.
* **Tuning:** settings were chosen on a separate validation split cut from the training data, never on the test ratings.
* **Scoring:** a random sample of 10,000 readers. Books a reader already rated are never recommended.
* **Metrics:**
  * Precision@10, recall@10 (capped at 10) and NDCG@10, which rewards hits near the top
  * Hit rate@10: share of readers with at least one hit
  * Catalogue coverage
  * Median popularity rank of recommended books (higher means less obvious picks)

## Results (10,000 test readers)

| Model | Precision@10 | NDCG@10 | Hit rate@10 | Catalogue coverage | Median popularity rank |
|---|---|---|---|---|---|
| Most popular (bestseller list) | 0.079 | 0.090 | 44.5% | 0.4% | 6 |
| Item-kNN (cosine similarity) | 0.241 | 0.287 | 84.1% | 37.7% | 68 |
| ALS matrix factorisation (128 factors) | 0.255 | 0.284 | 87.8% | 29.2% | 230 |
| **EASE** (λ = 100) | **0.365** | **0.413** | **94.3%** | **51.4%** | 259 |

```mermaid
xychart-beta
    title "NDCG@10 on held-out ratings (higher is better)"
    x-axis ["Most popular", "Item-kNN", "ALS", "EASE"]
    y-axis "NDCG@10" 0 --> 0.45
    bar [0.090, 0.287, 0.284, 0.413]
```

**EASE** ([Steck, 2019](https://arxiv.org/abs/1905.03375)) is a closed-form item-to-item model. It needs one matrix inversion and no training loop: about 60 seconds on a laptop for 10,000 books. It beat matrix factorisation here, in line with the results reported in the EASE paper.

### Second check: the to-read shelf

Readers also saved books to a "to read" shelf, which the models never saw. Did the top 10 include one of those?

| Model | Hit rate@10 on to-read shelf |
|---|---|
| Most popular | 15.2% |
| Item-kNN | 25.9% |
| EASE | 28.0% |
| **ALS** | **30.3%** |

This is a different question ("what will they want to read next?") from the ratings test, and here **ALS does slightly better**. EASE is more precise on what readers already liked, while ALS generalises a bit better to future intent. A live A/B test would decide between them.

### Cold start: a brand-new reader

What if a reader has rated only a handful of books? I gave each model just 1, 3, 5 or 10 of the reader's books.

| Books rated | Most popular | Item-kNN | EASE |
|---|---|---|---|
| 1 | 44.7% | 42.0% | 42.7% |
| 3 | 44.7% | **55.1%** | 53.8% |
| 5 | 44.7% | **64.3%** | 63.0% |
| 10 | 44.7% | 72.7% | **73.2%** |

*Hit rate@10. ALS is not included because it needs a re-fit for each new user.*

**Practical rule:** show bestsellers until a reader has rated about 3 books, then switch to personalised lists.

### Example

A reader who gave 5 stars to *Life, the Universe and Everything*, *The Tipping Point*, *The Long Dark Tea-Time of the Soul* and *Me Talk Pretty One Day* gets, among others: *So Long, and Thanks for All the Fish*, *Dirk Gently's Holistic Detective Agency*, *When You Are Engulfed in Flames* (also by David Sedaris), *Coraline* and *Slaughterhouse-Five*. See `reports/example_user.json`.

## Project structure

```
src/recsys/
  data.py      load goodbooks-10k, per-user hold-out split, sparse matrices
  models.py    Popularity, Item-kNN, EASE, ALS (implicit library), top-k without seen items
  metrics.py   precision, recall, NDCG, hit rate, coverage, popularity bias
pipeline.py    tuning, test evaluation, to-read check, cold start, example
tests/         6 unit tests (GitHub Actions)
reports/       model_comparison.csv, tuning.csv, to_read_check.csv, cold_start.csv,
               example_user.json, metrics.json
```

## Run it

```bash
pip install -r requirements.txt
python pipeline.py     # about 10 minutes on a laptop CPU; data downloads automatically
pytest -q
```

## Limits and next steps

* There are no timestamps, so the hold-out is random rather than "predict the next book". With dated data I would use a time-based split.
* ALS used fixed regularisation and confidence settings, and only the number of factors was tuned. A wider search could close the gap.
* **Next steps:**
  * Add book metadata (authors, tags) for a hybrid model that helps brand new books
  * Re-rank the list for diversity
  * Serve EASE behind a small API, since scoring is a single matrix product
