# Can the next liked movie make the top ten?

[Native runner](../../benchmarks/src/real/movielens/ranking.rs) ·
[Split hashes, intervals and timings](movie-ranking-4413fc16-pairs.json) ·
[Offline comparison](#check-the-pairs-offline) ·
[Independent check](../../benchmarks/check_movie_ranking.py) ·
[Original rating-error experiment](../../BENCHMARKS.md#movielens-25m-how-well-can-simple-user-and-movie-biases-predict-later-ratings)

Popularity had the best point estimates on this split. Item neighbors
reached 7,944 movies instead of 304, but did not improve recall. The
paired 95% interval for recall minus popularity was **−0.00543 to
+0.00155** for neighbors and **−0.00553 to −0.00058** for factorization.

| Full catalogue | Precision@10 | Recall@10 [95%] | NDCG@10 | Coverage | Hits |
|---|---:|---:|---:|---:|---:|
| Popularity | .03154 | .31540 [.30628, .32354] | .21808 | .58% | 3,253 |
| Item cosine | .03135 | .31346 [.30454, .32160] | .21608 | 15.26% | 3,233 |
| Pairwise factors | .03124 | .31239 [.30357, .32015] | .21550 | 1.23% | 3,222 |

**Check the denominator.** Of 10,601 users active after the cutoff, 287
had no eligible target. Among the 10,314 scored users, 5,697 had no prior
ratings and another five had no prior likes. All methods use popularity
for those 5,702 users. That one rule accounts for **3,069 hits** for
each method. For the 4,612 with prior likes, recalls were just **.03990,
.03556, .03317** (184, 164 and 153 hits). Item cosine gained 147 hits
and lost 167 relative to popularity; factors gained 69 and lost 100.
A recorded rating time need not be the time of watching.

## Exact question

* Use the existing `ratings.csv` reader. Train before 2019-01-01 00:00 UTC
  (23,799,461 rows). No updates on the 1,200,634 later ratings.
* A like is at least four stars. Rank **all 52,057 movies** seen by anyone
  in training, removing every movie the user previously rated, even dislikes.
  The sole target is the first future like in those candidates, ties by
  lowest movie ID. 11,832 future likes were outside this universe. Omit
  users without an eligible like from all three methods.
* Popularity counts distinct past fans. Cosine compares each movie's binary
  fan vector with the last previously liked movie's vector (latest time,
  largest ID on a tie). Pairwise logistic factorization uses 16 dimensions,
  seed 42, three shuffled-user passes, a uniform unseen training negative
  per positive, step .05 and L2 .002. No negatives are sampled at evaluation.
  The locked `rand` 0.9 `StdRng` initializes items in ID order, then users
  with both a like and an unseen candidate in ID order. Draw components
  uniformly in `[-.05, .05)`. Shuffle the current user order each pass;
  visit likes by ascending movie ID and reject all previously rated negatives.
  Future-only users consume no training draws.
* Sort scores descending, ties by smaller movie ID. Precision divides a hit
  by `min(10, candidates)`. Recall is a hit indicator. NDCG for a hit at
  one-based rank `r` is `1/log2(1+r)`; misses are zero. Average by **user**.
  Global binary Precision@K instead forms one list across all rows; it is
  not the average measured here. Coverage is distinct recommended movies
  divided by training catalogue size.
* Resample 10,314 whole users with replacement 1,000 times (`StdRng`,
  seed 43), including fallback rows. Use the same draws to compare each
  method against popularity. Report the 25th and 975th **ordered means**,
  one-based, for each metric and each within-user difference. Intervals
  condition on one fit, population and cutoff. These are recorded likes,
  not a randomized test of recommendation effects.

## How expensive is a personalized query?

More than half the queries use the fallback. Its low cost conceals the
cost of actually using the learned model. Here are the median p50 / p95
times in **milliseconds** across the four `4413fc16` processes.

| Method | All users | Prior likes | No prior likes |
|---|---:|---:|---:|
| Popularity | .00031 / .00208 | .00119 / .00271 | .00025 / .00035 |
| Item cosine | .00267 / 5.769 | .770 / 8.862 | .00033 / .00302 |
| Pairwise factors | .00083 / .204 | .198 / .218 | .00029 / .00158 |

Times cover scoring, exclusion and ordering, before metrics or hashing.
Within each cohort they use sorted indices `n/2` and `95*n/100`, rounded
down, zero-based. Sub-microsecond observations are close to timer overhead.
Training the factors took a median 6.18 s. Building the shared popularity
order from the fan lists took 0.64 ms. The sampled peak **for the whole
experiment** was 334.05 MiB, baseline 7.12 MiB, growth 326.92 MiB
(medians taken separately). The monitor requests an RSS reading every
0.5 ms and can miss short peaks. The experiment includes loading,
training, retrieval and bootstrap work, after verification of the ZIP.

### What changed with the implementation?

The [first study](movie-ranking-499e4fe.json) predates the ordered
fingerprints. The [instrumented baseline](movie-ranking-4527321.json)
took 38.07 s. Compact histories [reduced peak memory](movie-ranking-9bdd643.json)
from 604.88 to 331.67 MiB, but that single later run took **70.44 s**.
The paired trials below use separate frozen release workers, the same
verified ZIP, one scoring thread, and four fresh process pairs per comparison.
The shared M5 Pro had varying load. Keep the two batches separate.

1. [45273211 → f3888929](movie-ranking-f3888929-pairs.json): using 32-bit
   IDs and filtering one popularity order reduced median sampled peak from
   605.12 to 334.05 MiB and elapsed time from 33.69 to 29.05 s.
   But the all-user factor p95 rose from **.425 to .909 ms**.
2. [f3888929 → 4413fc16](movie-ranking-4413fc16-pairs.json): scan candidates
   by ascending ID and keep only ten sorted scores. A later equal score
   cannot displace the tenth. Median warm factor p95 fell from
   **1.381 to .218 ms**, improving in all four pairs. Warm cosine p95
   fell from 10.311 to 8.862 ms in the medians, improving in three pairs.
   The all-user cosine p50 rose from .00190 to .00267 ms. Median elapsed
   time fell from 37.03 to 29.44 s, but one pair went from 32.88 to 47.02 s.

Each `rounds` array gives the launch order, time, load, revision, worker
digest, host and unabridged reports. The first comparison ran AB BA BA AB;
the second BA AB AB BA (A is the earlier build). All three ordered top-ten
digests matched the [full stable sort](movie-ranking-f3888929-oracle.json).
This one-host comparison does not establish portable speed ratios.

## Check the pairs offline

```sh
cargo xtask movie-ranking --check docs/research/movie-ranking-*-pairs.json
```

The [Rust checker](../../benchmarks/src/real/movielens/ranking/check.rs)
needs neither the dataset nor a Python environment. It checks the input,
split, scores, rank counts, ordered lists and interval endpoints against
the saved full sort. It also checks launch order, host, worker digests,
timings and the arithmetic of the memory samples. Two revision labels on
the same executable would measure repeatability. The checker requires
distinct executable hashes for a speed comparison.

Read across a row: in the second study median elapsed time went from
37.03 to 29.44 seconds. That ratio of medians is **1.258**. Divide the
two times **within each pair** first and the median ratio is **1.3003**,
with three wins and one loss. The all-user cosine median latency got
worse in all four pairs (ratio **0.7230**). These ratios compare four
process pairs. The 95% intervals above describe resampled **users**.

The table shows only measurements present on both sides. The first
baseline did not record separate timings for users with prior likes.
Starting RSS, peak RSS and growth are separate medians; growth is
computed from each process's own start.

## Reproduce

GroupLens MovieLens 25M, [research terms](https://files.grouplens.org/datasets/movielens/ml-25m-README.html),
[Harper & Konstan (2015)](https://doi.org/10.1145/2827872). No raw ratings,
recommendations or user identifiers are redistributed. Hashes use little-
endian u32: training `(user, movie, half-stars, time)` in file order;
catalogue movie IDs ascending; queries `(user, movie, time)` by user ID.
The ordered-list hash covers each list length followed by all its movie
IDs in rank order, in the same user order. `rank_counts[0]` counts misses.
Use a clean checkout. The optional `--replay` command uses `uv` to prepare
the [pinned reference environment](../../benchmarks/requirements.txt) and
an embedded Python interpreter for the independent calculation.

```sh
cargo xtask dataset fetch movielens
cargo test --locked -p sklearn-bench --bin sklearn-bench -- real::movielens
RAYON_NUM_THREADS=1 cargo xtask movie-ranking --output target/ranks.json
RAYON_NUM_THREADS=1 cargo xtask movie-ranking --full-sort --output target/ranks-full.json
cargo xtask movie-ranking --replay target/ranks.json target/ranks-full.json docs/research/movie-ranking-*.json
```

Choose new output paths. For historical runs, build `sklearn-bench`
in a separate target directory at each named revision, then invoke its
`movie-ranking` command from that checkout using the same verified cache.
For `499e4fe` use standard output. The latest checker reads all six
archives (20 reports) in one pass.

The checker reads the CSV independently, multiplies SciPy binary matrices
to count common fans, and sends only compact training rows to a separate
[factor replay](../../benchmarks/examples/movie_replay.rs). It shares the
locked RNG and update specification, uses a per-user marker array to
reject seen negatives, then returns factors and user draw positions over
a local pipe. NumPy accumulates scores in `float32` dimension order and
sorts **every** candidate stably. It recomputes intervals from bootstrap
multiplicity matrices; the benchmark averages explicit sampled rows.

All 20 reports matched the three split digests, metrics, coverage and
36 interval endpoints within `1e-13` absolute tolerance for floating results.
All 19 reports with ordered digests also matched every list fingerprint,
rank histogram and changed-hit count. The check deliberately fails on
different rankings, including on a host whose floating-point training
produces a different order.
