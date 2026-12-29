//! Line-oriented probe for the independent weighted target-encoding check.
use sklearn_rust::{
    Array2, Labels, Vector,
    preprocessing::{TargetEncoder, TargetType},
};
use std::io::{self, BufRead};

fn main() {
    for line in io::stdin().lock().lines() {
        let line = line.unwrap();
        if line.is_empty() {
            continue;
        }
        let mut words = line.split_whitespace();
        let n: usize = words.next().unwrap().parse().unwrap();
        let p: usize = words.next().unwrap().parse().unwrap();
        let alpha: f64 = words.next().unwrap().parse().unwrap();
        let values: Vec<f64> = (0..n * p)
            .map(|_| words.next().unwrap().parse().unwrap())
            .collect();
        let y = Vector::from_iter((0..n).map(|_| words.next().unwrap().parse::<f64>().unwrap()));
        let w = Vector::from_iter((0..n).map(|_| words.next().unwrap().parse::<f64>().unwrap()));
        let folds =
            Labels::from_iter((0..n).map(|_| words.next().unwrap().parse::<usize>().unwrap()));
        assert!(words.next().is_none());
        let x = Array2::from_shape_vec((n, p), values).unwrap();
        let query = Array2::from_shape_vec((2, 2), vec![99., f64::NAN, f64::NAN, -99.]).unwrap();
        let cfg = TargetEncoder {
            target_type: TargetType::Continuous,
            smooth: Some(alpha),
            ..Default::default()
        };
        let (map, z) = cfg
            .fit_transform_with_folds_weighted(&x, &y, &folds, &w)
            .unwrap();
        let full = map.transform(&x).unwrap();
        let extra = map.transform(&query).unwrap();
        let values = z
            .iter()
            .chain(full.iter())
            .chain(extra.iter())
            .chain(map.target_mean().iter());
        println!(
            "{}",
            values
                .map(|v| format!("{v:.17e}"))
                .collect::<Vec<_>>()
                .join(" ")
        );
    }
}
