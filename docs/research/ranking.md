# Can the next liked movie make the top ten?

[Native runner](../../benchmarks/src/real/movielens/ranking.rs) ·
[Split hashes, intervals and timings](movie-ranking-499e4fe.json) ·
[Original rating-error experiment](../../BENCHMARKS.md#movielens-25m-how-well-can-simple-user-and-movie-biases-predict-later-ratings)

Popularity had the best point estimates on this split. Item neighbors
reached 7,944 movies instead of 304, but did not improve recall. The
paired 95% interval for recall minus popularity was **−0.00543 to
+0.00155** for neighbors and **−0.00553 to −0.00058** for factorization.

| Full catalogue | Precision@10 | Recall@10 | NDCG@10 | Coverage | Query p50 / p95 ms |
|---|---:|---:|---:|---:|---:|
| Popularity | .03154 | .31540 | .21808 | .58% | .224 / .304 |
| Item cosine | .03135 | .31346 | .21608 | 15.26% | .301 / 5.832 |
| Pairwise factors | .03124 | .31239 | .21550 | 1.23% | .310 / .458 |

**Check the denominator.** Of 10,601 users active after the cutoff, 287
had no eligible target. Among the 10,314 scored users, 5,697 had no prior
ratings and another five had no prior likes. All methods use popularity
for those 5,702 users. For just the 4,612 with prior likes the corresponding
recalls were **.03990, .03556, .03317**. Many new users rate popular movies
early. A recorded rating time need not be the time of watching.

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
* Sort scores descending, ties by smaller movie ID. Precision divides a hit
  by `min(10, candidates)`. Recall is a hit indicator. NDCG for a hit at
  one-based rank `r` is `1/log2(1+r)`; misses are zero. Average by **user**.
  Global binary Precision@K instead forms one list across all rows; it is
  not the average measured here. Coverage is distinct recommended movies
  divided by training catalogue size.
* Resample whole users 1,000 times with replacement (seed 43), keeping
  paired differences. Intervals condition on one fit, population and cutoff.
  End-to-end sampled RSS was 603.8 MiB peak from 6.8 MiB baseline.
  Factor training took 2.54 s. Query times include scoring and top-k, on
  one Apple M5 Pro CPU thread; they exclude metrics and input loading.

## Reproduce at `499e4fe`

GroupLens MovieLens 25M, [research terms](https://files.grouplens.org/datasets/movielens/ml-25m-README.html),
[Harper & Konstan (2015)](https://doi.org/10.1145/2827872). No raw ratings,
recommendations or user identifiers are redistributed. Hashes use little-
endian u32: training `(user, movie, half-stars, time)` in file order;
catalogue movie IDs ascending; queries `(user, movie, time)` by user ID.

```sh
cargo xtask dataset fetch movielens
cargo test --locked -p sklearn-bench --bin sklearn-bench -- real::movielens
cargo build --locked --release -p sklearn-bench --bin sklearn-bench
RAYON_NUM_THREADS=1 target/release/sklearn-bench movie-ranking
```
