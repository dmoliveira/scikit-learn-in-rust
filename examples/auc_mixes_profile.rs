//! Build with `cargo build --release --example auc_mixes_profile`. Run the
//! executable separately with `prepare`, `table` and `direct` under a
//! process memory profiler (e.g. `/usr/bin/time -l` on macOS). The last
//! two modes print all results after timing so each mix can be compared.
use sklearn_rust::{
    Labels, Result, Vector,
    metrics::{PairedAucBootstrap, roc_auc_score_with_sample_weight},
};
use std::time::Instant;

fn main() -> Result<()> {
    const ROWS: usize = 10_000;
    const GROUPS: usize = 16;
    let mode = std::env::args()
        .nth(1)
        .ok_or("expected prepare, table or direct")?;
    let ids: Vec<_> = (0..ROWS).map(|i| i % GROUPS).collect();
    let y = Labels::from_shape_fn(ROWS, |i| (i / GROUPS + i) % 2);
    let a = Vector::from_shape_fn(ROWS, |i| ((i * 13 + y[i] * 29) % 1901) as f64);
    let b = Vector::from_shape_fn(ROWS, |i| ((i * 43 + y[i] * 71) % 2029) as f64);
    let mixes: Vec<[f64; GROUPS]> = (0..1000)
        .map(|i| std::array::from_fn(|j| ((i + 1) * (j + 17) % 1009) as f64 / 1009.))
        .collect();
    let mut output = Vec::with_capacity(mixes.len());
    match mode.as_str() {
        "prepare" | "table" => {
            let start = Instant::now();
            let table = PairedAucBootstrap::new(&y, &a, &b, &ids)?.prepare_mixes()?;
            eprintln!("prepare_us {}", start.elapsed().as_micros());
            if mode == "prepare" {
                std::hint::black_box(table);
                return Ok(());
            }
            let start = Instant::now();
            for mix in &mixes {
                let r = table.compare(mix)?.ok_or("missing class")?;
                output.push((r.first, r.second, r.difference));
            }
            eprintln!("table_us {}", start.elapsed().as_micros());
        }
        "direct" => {
            let mut rows = Vector::zeros(ROWS);
            let start = Instant::now();
            for mix in &mixes {
                for (weight, &id) in rows.iter_mut().zip(&ids) {
                    *weight = mix[id];
                }
                let first = roc_auc_score_with_sample_weight(&y, &a, &rows)?;
                let second = roc_auc_score_with_sample_weight(&y, &b, &rows)?;
                output.push((first, second, first - second));
            }
            eprintln!("direct_us {}", start.elapsed().as_micros());
        }
        _ => return Err("expected prepare, table or direct"),
    }
    for (first, second, gap) in output {
        println!("{first} {second} {gap}");
    }
    Ok(())
}
