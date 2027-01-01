//! Build with `cargo build --release --example assignment_profile`.
//! Run one shape per process, e.g. `assignment_profile 4 10000`.
//! The first line is the median time per solve in ns, followed by pairs.
use sklearn_rust::{
    Matrix, Result,
    metrics::pairwise::{AssignmentGoal, linear_sum_assignment},
};
use std::{hint::black_box, time::Instant};

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let (n, m, repeats) = match args
        .iter()
        .map(String::as_str)
        .collect::<Vec<_>>()
        .as_slice()
    {
        ["8", "12"] => (8, 12, 1000),
        ["32", "32"] => (32, 32, 100),
        ["4", "10000"] => (4, 10000, 10),
        _ => return Err("expected 8 12, 32 32 or 4 10000"),
    };
    let mut seed = 1085_u32;
    let scores = Matrix::from_shape_fn((n, m), |_| {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        f64::from(seed) / 2147483648. - 1.
    });
    let solve = || linear_sum_assignment(black_box(&scores), AssignmentGoal::Maximize);
    let pairs = solve()?;
    let mut times = [0; 9];
    for time in &mut times {
        let start = Instant::now();
        for _ in 0..repeats {
            black_box(solve()?);
        }
        *time = start.elapsed().as_nanos() / repeats;
    }
    times.sort_unstable();
    println!("{}", times[4]);
    for (i, j) in pairs {
        println!("{i} {j}");
    }
    Ok(())
}
