//! Synthetic fixed-split buffer timings. See docs/model_selection.md.
use sklearn_rust::{
    Matrix, Result,
    model_selection::{SpatialBuffer, Split},
};
use std::time::Instant;

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let clustered = match args.next().as_deref() {
        Some("uniform") => false,
        Some("clustered") => true,
        _ => return Err("choose uniform or clustered"),
    };
    let mut state = 1061_u64;
    let xy = Matrix::from_shape_fn((140_000, 2), |(i, j)| {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        let u = (state >> 11) as f64 / (1_u64 << 53) as f64;
        if clustered {
            // Sixteen equal squares on a four-by-four grid.
            let cell = if j == 0 { i % 4 } else { (i / 4) % 4 };
            cell as f64 * 0.25 + u * 0.1
        } else {
            u
        }
    });
    let fold = Split {
        train: (0..100_000).collect(),
        test: (100_000..140_000).collect(),
    };
    let mut removed = None;
    for trial in 0..8 {
        let start = Instant::now();
        let index = SpatialBuffer::new(&xy, &fold)?;
        let built = start.elapsed();
        let start = Instant::now();
        let result = index.filter(0.001)?;
        let filtered = start.elapsed();
        assert_eq!(result.split.test, fold.test);
        assert_eq!(
            result.split.train.len() + result.excluded.len(),
            fold.train.len()
        );
        if let Some(expected) = &removed {
            assert_eq!(&result.excluded, expected);
        } else {
            removed = Some(result.excluded);
        }
        if trial > 0 {
            println!(
                "{} {} {}",
                built.as_nanos(),
                filtered.as_nanos(),
                result.split.train.len()
            );
        }
    }
    let removed = removed.unwrap();
    println!("removed {}", removed.len());
    if args.next().as_deref() == Some("--indices") {
        println!("{removed:?}");
    }
    Ok(())
}
