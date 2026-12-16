//! One target per user, scored against every movie known before the cutoff.
//! Keep IDs and recommendations local; only split hashes and aggregates leave.
use super::{CUTOFF, scan};
use crate::cache::MOVIELENS;
use anyhow::{Result, ensure};
use rand::{Rng, SeedableRng, rngs::StdRng, seq::SliceRandom};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use sklearn_bench::{builds::hex, profile};
use std::{collections::BTreeMap, io::Read, process::Command, time::Instant};

const K: usize = 10;
const RANK: usize = 16;
type Factors = [f32; RANK];

#[derive(Default)]
struct User {
    seen: Vec<usize>,
    liked: Vec<usize>,
    last: Option<(u32, usize)>,
    future: Vec<(u32, usize)>,
    active: bool,
}

struct Data {
    users: Vec<User>,
    // Indices below are compact; `movies` translates to sorted original IDs.
    movies: Vec<u32>,
    fans: Vec<Vec<usize>>,
    queries: Vec<(usize, usize)>,
    summary: Value,
}

fn load(input: impl Read, count: usize) -> Result<Data> {
    let mut by_user = BTreeMap::<u32, User>::new();
    let mut catalog = BTreeMap::new();
    let mut train_hash = Sha256::new();
    let mut training = 0;
    scan(input, count, |[user, movie], stars, time| {
        let u = by_user.entry(user).or_default();
        if time >= CUTOFF {
            u.active = true;
            if stars >= 8 {
                u.future.push((time, movie as usize));
            }
            return;
        }
        training += 1;
        for n in [user, movie, stars.into(), time] {
            train_hash.update(n.to_le_bytes());
        }
        catalog.insert(movie, 0);
        u.seen.push(movie as usize);
        if stars >= 8 {
            u.liked.push(movie as usize);
            u.last = u.last.max(Some((time, movie as usize)));
        }
    })?;
    let mut catalog_hash = Sha256::new();
    let movies: Vec<_> = catalog
        .iter_mut()
        .enumerate()
        .map(|(i, (&id, index))| {
            catalog_hash.update(id.to_le_bytes());
            *index = i;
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
                *movie = catalog[&(*movie as u32)];
            }
            list.sort_unstable();
            list.dedup();
        }
        for &i in &u.liked {
            fans[i].push(index);
        }
        u.last = u.last.map(|(t, m)| (t, catalog[&(m as u32)]));
        let target = u
            .future
            .drain(..)
            .filter_map(|(t, id)| {
                if let Some(&m) = catalog.get(&(id as u32)) {
                    u.seen.binary_search(&m).is_err().then_some((t, m))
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
    let mut random = StdRng::seed_from_u64(42);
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
                let negative = loop {
                    let j = random.random_range(0..items.len());
                    if user.seen.binary_search(&j).is_err() {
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

fn top(scores: &mut [f32], seen: &[usize]) -> Vec<usize> {
    for &i in seen {
        scores[i] = f32::NEG_INFINITY;
    }
    let mut ids: Vec<_> = (0..scores.len())
        .filter(|&i| scores[i].is_finite())
        .collect();
    let compare = |&a: &usize, &b: &usize| scores[b].total_cmp(&scores[a]).then(a.cmp(&b));
    if ids.len() > K {
        ids.select_nth_unstable_by(K, compare);
        ids.truncate(K);
    }
    ids.sort_unstable_by(compare);
    ids
}

fn metrics(ids: &[usize], target: usize) -> [f64; 3] {
    match ids.iter().position(|&movie| movie == target) {
        Some(i) => [1. / ids.len() as f64, 1., 1. / ((i + 2) as f64).log2()],
        None => [0.; 3],
    }
}

fn average(rows: &[[f64; 3]]) -> [f64; 3] {
    std::array::from_fn(|j| rows.iter().map(|x| x[j]).sum::<f64>() / rows.len() as f64)
}

fn intervals(rows: &[[f64; 3]]) -> Vec<[f64; 2]> {
    let mut rng = StdRng::seed_from_u64(43);
    let mut samples = Vec::new();
    for _ in 0..1000 {
        let draw: Vec<_> = (0..rows.len())
            .map(|_| rows[rng.random_range(0..rows.len())])
            .collect();
        samples.push(average(&draw));
    }
    (0..3)
        .map(|j| {
            samples.sort_unstable_by(|a, b| a[j].total_cmp(&b[j]));
            [samples[24][j], samples[974][j]]
        })
        .collect()
}

fn evaluate(data: &Data) -> Result<Value> {
    let start = Instant::now();
    let (people, items) = factorize(data);
    let mut result = json!({"split":data.summary, "factor_fit_s":start.elapsed().as_secs_f64(),
        "metrics":["precision@10","recall@10","ndcg@10"],"seed":42,"rank":RANK,"epochs":3});
    let popularity: Vec<_> = data.fans.iter().map(|fans| fans.len() as f32).collect();
    let mut baseline = Vec::new();
    for method in ["popularity", "item_cosine", "pairwise"] {
        let mut scores = vec![0.; items.len()];
        let mut covered = vec![false; items.len()];
        let mut times = Vec::new();
        let mut rows = Vec::new();
        let mut warm = Vec::new();
        for &(i, target) in &data.queries {
            let user = &data.users[i];
            let clock = Instant::now();
            match (method, user.last) {
                ("item_cosine", Some((_, anchor))) => {
                    scores.fill(0.);
                    for &fan in &data.fans[anchor] {
                        for &j in &data.users[fan].liked {
                            scores[j] += 1.;
                        }
                    }
                    for (j, s) in scores.iter_mut().enumerate() {
                        *s /= (popularity[anchor] * popularity[j].max(1.)).sqrt();
                    }
                }
                ("pairwise", Some(_)) => {
                    for (score, movie) in scores.iter_mut().zip(&items) {
                        *score = dot(&people[i], movie);
                    }
                }
                _ => scores.copy_from_slice(&popularity),
            }
            let ids = top(&mut scores, &user.seen);
            times.push(clock.elapsed().as_secs_f64() * 1000.);
            ensure!(
                ids.len() == K.min(items.len() - user.seen.len()),
                "invalid candidate count"
            );
            let score = metrics(&ids, target);
            rows.push(score);
            if user.last.is_some() {
                warm.push(score);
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
        times.sort_unstable_by(f64::total_cmp);
        let count = covered.iter().filter(|&&v| v).count();
        result[method] = json!({
            "macro":average(&rows), "user_ci95":intervals(&rows),
            "paired_minus_popularity_ci95":intervals(&delta),
            "warm":(!warm.is_empty()).then(|| average(&warm)), "warm_users":warm.len(),
            "coverage":count as f64/items.len() as f64,"recommended_items": count,
            "query_ms_p50_p95":[times[times.len()/2],times[times.len()*95/100]],
        });
    }
    Ok(result)
}

pub fn run() -> Result<()> {
    MOVIELENS.verify()?;
    let (mut result, baseline, peak) = profile(|| {
        let mut archive = zip::ZipArchive::new(MOVIELENS.open(0)?)?;
        let data = load(archive.by_name("ml-25m/ratings.csv")?, 25_000_095)?;
        evaluate(&data)
    })?;
    let revision = Command::new("git").args(["rev-parse", "HEAD"]).output()?;
    ensure!(revision.status.success(), "revision unavailable");
    result["revision"] = json!(std::str::from_utf8(&revision.stdout)?.trim());
    result["rss_mib"] = json!({"baseline":baseline as f64/1048576., "peak":peak as f64/1048576.});
    println!("{}", serde_json::to_string_pretty(&result)?);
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
        let ids = top(&mut [100., 1., 2.], &data.users[0].seen);
        assert_eq!(ids, [2, 1]);
        assert_eq!(metrics(&ids, 1), [0.5, 1., 1. / 3f64.log2()]);
        assert_eq!(top(&mut [0.; 12], &[0]), (1..=10).collect::<Vec<_>>());
        assert_eq!(metrics(&ids, 0), [0.; 3]);
        Ok(())
    }
}
