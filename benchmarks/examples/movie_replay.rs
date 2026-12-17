//! Local arithmetic helper for check_movie_ranking.py, not a benchmark.
//! Receive only the Python reader's training rows, without original IDs.
//! Share rand's pinned stream, but no loader, model, scorer or bootstrap code.
use anyhow::{Result, ensure};
use rand::{Rng, SeedableRng, rngs::StdRng, seq::SliceRandom};
use std::io::{self, Read, Write};

const WIDTH: usize = 16;
type Vector = [f32; WIDTH];

fn update(user: &mut Vector, items: &mut [Vector], pos: usize, neg: usize) {
    // The two dot products are accumulated separately, in dimension order.
    let mut yes = 0.;
    let mut no = 0.;
    for (j, &u) in user.iter().enumerate() {
        yes += items[pos][j] * u;
        no += items[neg][j] * u;
    }
    let p = (1. + (yes - no).exp()).recip();
    for (j, u) in user.iter_mut().enumerate() {
        let (a, b) = (items[pos][j], items[neg][j]);
        let step = p * *u;
        *u += (p * (a - b) - 0.002 * *u) * 0.05;
        items[pos][j] = a + (step - 0.002 * a) * 0.05;
        items[neg][j] = b - (step + 0.002 * b) * 0.05;
    }
}

// The Rust launcher supplies the reference environment. The embedded
// reader sends its training rows to a second invocation with no arguments.
#[cfg(feature = "reference")]
fn check() -> Result<()> {
    use pyo3::prelude::*;
    use std::{env, ffi::CString, fs};

    let source = CString::new(include_str!("../check_movie_ranking.py"))?;
    Python::initialize();
    Python::attach(|py| -> Result<()> {
        let module = PyModule::from_code(py, &source, c"check_movie_ranking.py", c"movie_check")?;
        let expected = module.call_method1("reconstruct", (env::current_exe()?,))?;
        let loads = py.import("json")?.getattr("loads")?;
        for path in env::args().skip(2) {
            let report = loads.call1((fs::read_to_string(&path)?,))?;
            module.call_method1("check_archive", (report, &expected))?;
            println!(
                "{path}: matched split, scores, coverage and 36 interval endpoints per report"
            );
        }
        py.import("sys")?.getattr("stdout")?.call_method0("flush")?;
        Ok(())
    })
}

fn main() -> Result<()> {
    #[cfg(feature = "reference")]
    if std::env::args().nth(1).as_deref() == Some("--check") {
        return check();
    }
    // Native-endian u32s over a local pipe. Low bit = liked, upper bits
    // = position in the ascending training catalogue. No test targets.
    let mut input = io::stdin().lock();
    let mut header = [0_u32; 4];
    input.read_exact(bytemuck::cast_slice_mut(&mut header))?;
    let [users, movies, entries, queries] = header.map(|n| n as usize);
    ensure!((1..=162_541).contains(&users) && movies == 52_057);
    ensure!(entries <= 23_799_461 && queries == 10_314);
    let mut offsets = vec![0_u32; users + 1];
    let mut history = vec![0_u32; entries];
    input.read_exact(bytemuck::cast_slice_mut(&mut offsets))?;
    input.read_exact(bytemuck::cast_slice_mut(&mut history))?;
    ensure!(offsets[0] == 0 && offsets[users] as usize == entries);
    ensure!(offsets.is_sorted() && history.iter().all(|&e| (e >> 1) < movies as u32));

    let mut rng = StdRng::seed_from_u64(42);
    let mut vectors = |n| {
        (0..n)
            .map(|_| std::array::from_fn(|_| rng.random_range(-0.05..0.05)))
            .collect::<Vec<Vector>>()
    };
    let mut items = vectors(movies);
    let mut people = vectors(users);
    let mut order: Vec<_> = (0..users).collect();
    let mut last_seen = vec![usize::MAX; movies];
    for epoch in 0..3 {
        order.shuffle(&mut rng);
        for &i in &order {
            let row = &history[offsets[i] as usize..offsets[i + 1] as usize];
            ensure!(!row.is_empty() && row.len() < movies);
            let stamp = users * epoch + i;
            for &e in row {
                last_seen[(e >> 1) as usize] = stamp;
            }
            for &e in row.iter().filter(|&&e| e & 1 == 1) {
                let neg = std::iter::repeat_with(|| rng.random_range(0..movies))
                    .find(|&j| last_seen[j] != stamp)
                    .unwrap();
                update(&mut people[i], &mut items, (e >> 1) as usize, neg);
            }
        }
    }

    // Python does the retrieval and interval arithmetic. Keep the factors
    // in the pipe; the only files published are aggregate reports.
    let mut out = io::stdout().lock();
    out.write_all(bytemuck::cast_slice(&items))?;
    out.write_all(bytemuck::cast_slice(&people))?;
    let mut draws = StdRng::seed_from_u64(43);
    for _ in 0..1000 {
        let indices: Vec<u32> = (0..queries)
            .map(|_| draws.random_range(0..queries) as u32)
            .collect();
        out.write_all(bytemuck::cast_slice(&indices))?;
    }
    Ok(())
}
