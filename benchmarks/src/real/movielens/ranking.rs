//! One target per user, scored against every movie known before the cutoff.
//! Keep IDs and recommendations local; only split hashes and aggregates leave.
use super::{CUTOFF, scan};
use crate::cache::MOVIELENS;
use anyhow::{Result, ensure};
use clap::Parser;
use rand::{Rng, SeedableRng, rngs::StdRng, seq::SliceRandom};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use sklearn_bench::{
    builds::{hex, system},
    profile,
};
use std::{
    collections::BTreeMap,
    env, fs,
    io::{Read, Write},
    path::PathBuf,
    process::Command,
    time::Instant,
};

mod check;

const K: usize = 10;
const RANK: usize = 16;
const BOOTSTRAPS: usize = 1000;
const TRAIN_SEED: u64 = 42;
const SAMPLE_SEED: u64 = 43;
type Factors = [f32; RANK];

#[derive(Parser)]
#[command(
    name = "cargo xtask movie-ranking",
    about = "Rank future likes with the MovieLens 25M cache, or check paired reports offline."
)]
struct Options {
    /// Check selection against a fresh stable sort of every candidate per user.
    #[arg(long)]
    full_sort: bool,
    /// Write aggregate results to a new JSON file instead of standard output.
    #[arg(long)]
    output: Option<PathBuf>,
    /// Check paired archives against the published full sort. No dataset needed.
    #[arg(long, num_args = 1.., value_name = "PAIRS", conflicts_with_all = ["full_sort", "output", "replay"])]
    check: Vec<PathBuf>,
    /// Independently rebuild rankings and intervals with the cached ZIP and pinned reference packages.
    #[arg(long, num_args = 1.., value_name = "REPORT", conflicts_with_all = ["full_sort", "output"])]
    replay: Vec<PathBuf>,
}

#[derive(Default)]
struct User {
    // Both raw IDs and compact indices fit u32. Keep the large lists
    // narrow, widening only when indexing a slice.
    seen: Vec<u32>,
    liked: Vec<u32>,
    last: Option<(u32, u32)>,
    future: Vec<(u32, u32)>,
    active: bool,
}

struct Data {
    users: Vec<User>,
    // Indices below are compact; `movies` translates to sorted original IDs.
    movies: Vec<u32>,
    fans: Vec<Vec<u32>>,
    queries: Vec<(usize, usize)>,
    summary: Value,
}

fn load(input: impl Read, count: usize) -> Result<Data> {
    ensure!(
        u32::try_from(count).is_ok(),
        "too many rows for compact IDs"
    );
    let mut by_user = BTreeMap::<u32, User>::new();
    let mut catalog = BTreeMap::new();
    let mut train_hash = Sha256::new();
    let mut training = 0;
    scan(input, count, |[user, movie], stars, time| {
        let u = by_user.entry(user).or_default();
        if time >= CUTOFF {
            u.active = true;
            if stars >= 8 {
                u.future.push((time, movie));
            }
            return;
        }
        training += 1;
        for n in [user, movie, stars.into(), time] {
            train_hash.update(n.to_le_bytes());
        }
        catalog.insert(movie, 0);
        u.seen.push(movie);
        if stars >= 8 {
            u.liked.push(movie);
            u.last = u.last.max(Some((time, movie)));
        }
    })?;
    let mut catalog_hash = Sha256::new();
    let movies: Vec<_> = catalog
        .iter_mut()
        .enumerate()
        .map(|(i, (&id, index))| {
            catalog_hash.update(id.to_le_bytes());
            *index = i as u32;
            id
        })
        .collect();
    let mut fans = vec![Vec::new(); movies.len()];
    let mut queries = Vec::new();
    let mut users = Vec::new();
    let mut query_hash = Sha256::new();
    let (mut active, mut cold, mut no_likes, mut cold_items) = (0, 0, 0, 0);
    for (user, mut u) in by_user {
        let index = users.len();
        active += usize::from(u.active);
        for list in [&mut u.seen, &mut u.liked] {
            for movie in list.iter_mut() {
                *movie = catalog[movie];
            }
            list.sort_unstable();
            list.dedup();
        }
        for &i in &u.liked {
            fans[i as usize].push(index as u32);
        }
        u.last = u.last.map(|(t, m)| (t, catalog[&m]));
        let target = std::mem::take(&mut u.future)
            .into_iter()
            .filter_map(|(t, id)| {
                if let Some(&m) = catalog.get(&id) {
                    u.seen.binary_search(&m).is_err().then_some((t, m as usize))
                } else {
                    cold_items += 1;
                    None
                }
            })
            .min();
        if let Some((time, m)) = target {
            for n in [user, movies[m], time] {
                query_hash.update(n.to_le_bytes());
            }
            queries.push((index, m));
            cold += usize::from(u.seen.is_empty());
            no_likes += usize::from(u.liked.is_empty());
        }
        users.push(u);
    }
    ensure!(
        !queries.is_empty() && !movies.is_empty(),
        "no eligible queries"
    );
    let summary = json!({
        "cutoff":CUTOFF, "train_rows":training, "future_rows":count-training,
        "catalog_size":movies.len(), "active_users":active, "eligible":queries.len(),
        "no_target":active-queries.len(), "cold_users":cold, "no_past_likes":no_likes,
        "future_likes_outside_catalog":cold_items, "train_sha256":hex(train_hash),
        "catalog_sha256":hex(catalog_hash), "queries_sha256":hex(query_hash),
    });
    Ok(Data {
        users,
        movies,
        fans,
        queries,
        summary,
    })
}

fn dot(a: &Factors, b: &Factors) -> f32 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

// Pairwise logistic matrix factorization. Sampling is a training operation
// only. Every unobserved movie competes at retrieval, including long-tail IDs.
fn factorize(data: &Data) -> (Vec<Factors>, Vec<Factors>) {
    let mut random = StdRng::seed_from_u64(TRAIN_SEED);
    let mut init = || std::array::from_fn(|_| random.random_range(-0.05..0.05));
    let mut items: Vec<Factors> = data.movies.iter().map(|_| init()).collect();
    let mut people = vec![[0.; RANK]; data.users.len()];
    // Cold users draw nothing: changing future users cannot perturb training.
    let mut order: Vec<_> = data
        .users
        .iter()
        .enumerate()
        .filter_map(|(i, u)| (!u.liked.is_empty() && u.seen.len() < items.len()).then_some(i))
        .collect();
    for &i in &order {
        people[i] = init();
    }
    for _ in 0..3 {
        order.shuffle(&mut random);
        for &i in &order {
            let user = &data.users[i];
            let a = &mut people[i];
            for &positive in &user.liked {
                let positive = positive as usize;
                let negative = loop {
                    let j = random.random_range(0..items.len());
                    if user.seen.binary_search(&(j as u32)).is_err() {
                        break j;
                    }
                };
                let b = items[positive];
                let c = items[negative];
                let grad = 1. / (1. + (dot(a, &b) - dot(a, &c)).exp());
                for k in 0..RANK {
                    items[positive][k] += 0.05 * (grad * a[k] - 0.002 * b[k]);
                    items[negative][k] -= 0.05 * (grad * a[k] + 0.002 * c[k]);
                    a[k] += 0.05 * (grad * (b[k] - c[k]) - 0.002 * a[k]);
                }
            }
        }
    }
    (people, items)
}

fn top(scores: &mut [f32], seen: &[u32], full_sort: bool) -> Result<Vec<usize>> {
    for &i in seen {
        scores[i as usize] = f32::NEG_INFINITY;
    }
    // Both signed zeros are ties. Compact IDs follow ascending movie ID.
    let candidates = scores.len() - seen.len();
    if full_sort {
        let mut ids: Vec<_> = (0..scores.len())
            .filter(|&i| scores[i].is_finite())
            .collect();
        ensure!(ids.len() == candidates, "non-finite candidate score");
        ids.sort_by(|&a, &b| scores[b].partial_cmp(&scores[a]).unwrap());
        ids.truncate(K);
        return Ok(ids);
    }
    // IDs arrive in tie-break order. A later equal score cannot displace
    // the current tenth ID. Keep only the short sorted prefix in memory.
    let mut ids = Vec::with_capacity(K);
    let mut cutoff = f32::NEG_INFINITY;
    let mut finite = 0;
    for (i, &score) in scores.iter().enumerate() {
        finite += usize::from(score.is_finite());
        if score > cutoff {
            let pos = ids.partition_point(|&j| scores[j] >= score);
            if ids.len() == K {
                ids.pop();
            }
            ids.insert(pos, i);
            if ids.len() == K {
                cutoff = scores[ids[K - 1]];
            }
        }
    }
    ensure!(finite == candidates, "non-finite candidate score");
    Ok(ids)
}

fn popular_unseen(order: &[usize], seen: &[u32]) -> Vec<usize> {
    order
        .iter()
        .copied()
        .filter(|&id| seen.binary_search(&(id as u32)).is_err())
        .take(K)
        .collect()
}

fn metrics(ids: &[usize], target: usize) -> (usize, [f64; 3]) {
    match ids.iter().position(|&movie| movie == target) {
        Some(i) => (
            i + 1,
            [1. / ids.len() as f64, 1., 1. / ((i + 2) as f64).log2()],
        ),
        None => (0, [0.; 3]),
    }
}

fn average(rows: &[[f64; 3]]) -> [f64; 3] {
    std::array::from_fn(|j| rows.iter().map(|x| x[j]).sum::<f64>() / rows.len() as f64)
}

fn intervals(rows: &[[f64; 3]]) -> Vec<[f64; 2]> {
    let mut rng = StdRng::seed_from_u64(SAMPLE_SEED);
    let mut samples = Vec::new();
    for _ in 0..BOOTSTRAPS {
        let draw: Vec<_> = (0..rows.len())
            .map(|_| rows[rng.random_range(0..rows.len())])
            .collect();
        samples.push(average(&draw));
    }
    (0..3)
        .map(|j| {
            samples.sort_unstable_by(|a, b| a[j].total_cmp(&b[j]));
            [
                samples[BOOTSTRAPS / 40 - 1][j],
                samples[BOOTSTRAPS * 39 / 40 - 1][j],
            ]
        })
        .collect()
}

fn latency(times: &mut [f64]) -> Option<[f64; 2]> {
    times.sort_unstable_by(f64::total_cmp);
    (!times.is_empty()).then(|| [times[times.len() / 2], times[times.len() * 95 / 100]])
}

fn evaluate(data: &Data, full_sort: bool) -> Result<Value> {
    let start = Instant::now();
    let (people, items) = factorize(data);
    let mut result = json!({"split":data.summary, "factor_fit_s":start.elapsed().as_secs_f64(),
        "metrics":["precision@10","recall@10","ndcg@10"],"seed":TRAIN_SEED,"rank":RANK,"epochs":3,
        "bootstrap":{"unit":"user","resamples":BOOTSTRAPS,"seed":SAMPLE_SEED},
        "full_sort":full_sort, "k":K, "relevance_stars":4, "candidates":"all unseen training movies"});
    let start = Instant::now();
    let popularity: Vec<_> = data.fans.iter().map(|fans| fans.len() as f32).collect();
    // A single training-only order suffices for the baseline and for
    // users without a prior like. Filtering never changes relative order.
    let mut order = Vec::new();
    if !full_sort {
        order.extend(0..items.len());
        order.sort_by_key(|&id| std::cmp::Reverse(data.fans[id].len()));
    }
    result["popularity_fit_s"] = json!(start.elapsed().as_secs_f64());
    let mut baseline = Vec::new();
    for method in ["popularity", "item_cosine", "pairwise"] {
        let mut scores = vec![0.; items.len()];
        let mut covered = vec![false; items.len()];
        let mut times = Vec::new();
        let mut warm_times = Vec::new();
        let mut fallback_times = Vec::new();
        let mut rows = Vec::new();
        let mut warm = Vec::new();
        let mut fallback = Vec::new();
        let mut ordered = Sha256::new();
        let mut rank_counts = [0_usize; K + 1];
        for &(i, target) in &data.queries {
            let user = &data.users[i];
            let clock = Instant::now();
            let ids = match (method, user.last) {
                ("item_cosine", Some((_, anchor))) => {
                    let anchor = anchor as usize;
                    scores.fill(0.);
                    for &fan in &data.fans[anchor] {
                        for &j in &data.users[fan as usize].liked {
                            scores[j as usize] += 1.;
                        }
                    }
                    for (j, s) in scores.iter_mut().enumerate() {
                        *s /= (popularity[anchor] * popularity[j].max(1.)).sqrt();
                    }
                    top(&mut scores, &user.seen, full_sort)?
                }
                ("pairwise", Some(_)) => {
                    for (score, movie) in scores.iter_mut().zip(&items) {
                        *score = dot(&people[i], movie);
                    }
                    top(&mut scores, &user.seen, full_sort)?
                }
                _ if full_sort => {
                    scores.copy_from_slice(&popularity);
                    top(&mut scores, &user.seen, true)?
                }
                _ => popular_unseen(&order, &user.seen),
            };
            let elapsed = clock.elapsed().as_secs_f64() * 1000.;
            times.push(elapsed);
            ensure!(
                ids.len() == K.min(items.len() - user.seen.len()),
                "invalid candidate count"
            );
            let (rank, score) = metrics(&ids, target);
            // Compare complete ordered lists without publishing user histories.
            ordered.update((ids.len() as u32).to_le_bytes());
            for &id in &ids {
                ordered.update(data.movies[id].to_le_bytes());
            }
            rank_counts[rank] += 1;
            rows.push(score);
            if user.last.is_some() {
                warm.push(score);
                warm_times.push(elapsed);
            } else {
                fallback.push(score);
                fallback_times.push(elapsed);
            }
            for j in ids {
                covered[j] = true;
            }
        }
        if method == "popularity" {
            baseline = rows.clone();
        }
        let delta: Vec<_> = rows
            .iter()
            .zip(&baseline)
            .map(|(a, b)| std::array::from_fn(|j| a[j] - b[j]))
            .collect();
        let count = covered.iter().filter(|&&v| v).count();
        let gained = delta.iter().filter(|d| d[1] > 0.).count();
        let lost = delta.iter().filter(|d| d[1] < 0.).count();
        result[method] = json!({
            "macro":average(&rows), "user_ci95":intervals(&rows),
            "paired_minus_popularity_ci95":intervals(&delta),
            "gained_hits":gained, "lost_hits":lost, "rank_counts":rank_counts,
            "ordered_sha256":hex(ordered),
            "warm":(!warm.is_empty()).then(|| average(&warm)), "warm_users":warm.len(),
            "no_past_likes":(!fallback.is_empty()).then(|| average(&fallback)),
            "coverage":count as f64/items.len() as f64,"recommended_items": count,
            "query_total_s":times.iter().sum::<f64>()/1000.,
            "query_ms_p50_p95":latency(&mut times),
            "warm_query_ms_p50_p95":latency(&mut warm_times),
            "no_past_likes_query_ms_p50_p95":latency(&mut fallback_times),
        });
    }
    Ok(result)
}

pub fn run() -> Result<()> {
    let args = Options::parse_from(env::args().skip(1));
    if !args.check.is_empty() {
        return check::archives(&args.check, false);
    }
    if !args.replay.is_empty() {
        check::archives(&args.replay, true)?;
        MOVIELENS.verify()?;
        let mut cmd = Command::new(env::var_os("CARGO").unwrap_or_else(|| "cargo".into()));
        cmd.env("PYO3_PYTHON", crate::environment(false)?).args([
            "run",
            "--locked",
            "--release",
            "--quiet",
            "-p",
            "sklearn-bench",
            "--features",
            "reference",
            "--example",
            "movie_replay",
            "--",
            "--check",
        ]);
        crate::reference_env(&mut cmd)?;
        crate::limit_threads(&mut cmd, 1);
        return crate::run(cmd.args(args.replay));
    }
    if let Some(path) = &args.output {
        ensure!(
            !path.try_exists()?,
            "choose a new report file: {}",
            path.display()
        );
    }
    MOVIELENS.verify()?;
    let revision = Command::new("git").args(["rev-parse", "HEAD"]).output()?;
    ensure!(revision.status.success(), "revision unavailable");
    let start = Instant::now();
    let (mut result, baseline, peak) = profile(|| {
        let mut archive = zip::ZipArchive::new(MOVIELENS.open(0)?)?;
        let data = load(archive.by_name("ml-25m/ratings.csv")?, 25_000_095)?;
        evaluate(&data, args.full_sort)
    })?;
    result["elapsed_s"] = json!(start.elapsed().as_secs_f64());
    result["dataset"] = json!(MOVIELENS);
    result["system"] = json!(system()?);
    result["worker_sha256"] = json!(hex(
        Sha256::new().chain_update(fs::read(env::current_exe()?)?)
    ));
    result["revision"] = json!(std::str::from_utf8(&revision.stdout)?.trim());
    result["rss_mib"] = json!({"baseline":baseline as f64/1048576., "peak":peak as f64/1048576.,
                               "growth":(peak-baseline) as f64/1048576.});
    let report = serde_json::to_string_pretty(&result)?;
    if let Some(path) = args.output {
        writeln!(fs::File::create_new(path)?, "{report}")?;
    } else {
        println!("{report}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_history_and_future_ids_do_not_leak_into_candidates() -> Result<()> {
        let input = b"userId,movieId,rating,timestamp\n\
            1,40,5,1546300800\n1,20,5,1546300801\n1,10,5,1546300801\n\
            1,10,2,10\n2,30,4,20\n2,20,4,19\n3,30,3.5,1546300802\n4,30,5,1546300803\n";
        let data = load(input.as_slice(), 8)?;
        assert_eq!(data.movies, [10, 20, 30]);
        assert_eq!(data.queries, [(0, 1), (3, 2)]);
        assert_eq!(data.summary["cold_users"], 1);
        assert_eq!(data.summary["no_target"], 1);
        assert_eq!(data.summary["future_likes_outside_catalog"], 1);
        let ids = top(&mut [100., 1., 2.], &data.users[0].seen, false)?;
        assert_eq!(ids, [2, 1]);
        assert_eq!(metrics(&ids, 1), (2, [0.5, 1., 1. / 3f64.log2()]));
        assert_eq!(
            top(&mut [0.; 12], &[0], false)?,
            (1..=10).collect::<Vec<_>>()
        );
        assert_eq!(metrics(&ids, 0), (0, [0.; 3]));
        Ok(())
    }

    #[test]
    fn hand_ranked_users_keep_short_lists_and_both_kinds_of_fallback() -> Result<()> {
        let input = b"userId,movieId,rating,timestamp\n\
            1,10,5,1\n1,40,1,2\n1,30,4,1546300800\n1,20,4,1546300800\n\
            2,10,4,1\n2,20,5,2\n2,40,5,3\n3,30,4,1\n4,30,5,2\n5,30,4,1\n\
            6,10,5,1546300800\n7,30,2,2\n7,20,5,1546300800\n8,30,3,1546300802\n";
        let data = load(input.as_slice(), 14)?;
        assert_eq!(data.queries, [(0, 1), (5, 0), (6, 1)]);
        assert_eq!(data.summary["no_target"], 1);
        let result = evaluate(&data, false)?;
        let oracle = evaluate(&data, true)?;
        // Popularity order is 30,10,20,40. After prior ratings are removed
        // the three lists have lengths 2,4,3. All three hits are second.
        let discount = 1. / 3f64.log2();
        assert_eq!(result["popularity"]["rank_counts"][2], 3);
        let precision = (0.5 + 0.25 + 1. / 3.) / 3.;
        for method in ["popularity", "item_cosine", "pairwise"] {
            assert_eq!(
                result[method]["ordered_sha256"],
                oracle[method]["ordered_sha256"]
            );
            assert_eq!(result[method]["macro"][0], precision);
            assert_eq!(result[method]["macro"][1], 1.);
            assert_eq!(result[method]["warm_users"], 1);
            assert_eq!(
                result[method]["no_past_likes"],
                json!([(0.25 + 1. / 3.) / 2., 1., discount])
            );
            assert_eq!(result[method]["recommended_items"], 4);
            assert_eq!(
                result[method]["paired_minus_popularity_ci95"][1],
                json!([0., 0.])
            );
        }
        // Only user 1 has an anchor, and only movie 20 shares a fan with
        // that anchor among the candidates. Its rank improves from 2 to 1.
        assert_eq!(result["popularity"]["warm"][2], discount);
        assert_eq!(result["item_cosine"]["warm"][2], 1.);
        assert_eq!(result["item_cosine"]["rank_counts"][1], 1);
        assert_eq!(result["item_cosine"]["rank_counts"][2], 2);
        Ok(())
    }

    #[test]
    fn full_sort_and_selection_resolve_boundary_ties_and_reject_missing_scores() -> Result<()> {
        for full_sort in [true, false] {
            let mut scores = [
                -0.,
                4.,
                0.,
                3.,
                2.,
                2.,
                -0.,
                0.,
                -0.,
                0.,
                0.,
                0.,
                0.,
                f32::NAN,
            ];
            assert!(top(&mut scores, &[1], full_sort).is_err());
            let ids = top(&mut scores, &[1, 13], full_sort)?;
            assert_eq!(ids, [3, 4, 5, 0, 2, 6, 7, 8, 9, 10]);
            assert_eq!(metrics(&ids, 10), (10, [0.1, 1., 1. / 11f64.log2()]));
            assert_eq!(metrics(&ids, 11), (0, [0.; 3]));
        }
        Ok(())
    }

    #[test]
    fn streaming_cutoff_matches_every_prefix_of_a_tied_catalogue() -> Result<()> {
        let scores: Vec<_> = (0..128).map(|i| ((i * 73) % 23) as f32 - 13.).collect();
        for n in 1..=scores.len() {
            let seen: Vec<_> = (0..n as u32).step_by(7).collect();
            let fast = top(&mut scores[..n].to_vec(), &seen, false)?;
            let expected = top(&mut scores[..n].to_vec(), &seen, true)?;
            assert_eq!(fast, expected);
        }
        Ok(())
    }

    #[test]
    fn future_only_users_and_changed_targets_cannot_perturb_training_draws() -> Result<()> {
        let train = "userId,movieId,rating,timestamp\n\
            2,6,5,1\n2,7,4,1\n4,8,4,2\n4,9,4,3\n6,9,5,2\n";
        let a = load(format!("{train}2,8,5,{CUTOFF}\n").as_bytes(), 6)?;
        let b = load(
            format!("{train}1,9,4,{CUTOFF}\n2,9,5,{CUTOFF}\n3,99,5,{CUTOFF}\n").as_bytes(),
            8,
        )?;
        assert_eq!(a.summary["train_sha256"], b.summary["train_sha256"]);
        assert_eq!(a.summary["catalog_sha256"], b.summary["catalog_sha256"]);
        assert_ne!(a.summary["queries_sha256"], b.summary["queries_sha256"]);
        assert_eq!(a.users[0].last, Some((1, 1)));
        let (people, items) = factorize(&a);
        let (other, changed) = factorize(&b);
        assert_eq!(items, changed);
        assert_eq!(people, [other[1], other[3], other[4]]);
        Ok(())
    }
}
