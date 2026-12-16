//! Offline sizing experiment for the ordinary CLI checkpoint budget.
use super::{report, run};
use sha2::{Digest, Sha256};
use std::fs;
use tempfile::tempdir;

#[test]
#[ignore = "opt-in release measurement of serialized model sizes"]
fn checkpoint_sizes() {
    for width in [32, 512, 1024] {
        let tmp = tempdir().unwrap();
        let dir = tmp.path();
        let mut labeled = csv::Writer::from_path(dir.join("xy.csv")).unwrap();
        let mut features = csv::Writer::from_path(dir.join("x.csv")).unwrap();
        let mut row: Vec<_> = (0..width).map(|i| format!("x{i}")).collect();
        features.write_record(&row).unwrap();
        row.push("y".into());
        labeled.write_record(&row).unwrap();
        let mut seed = 17_u32;
        for i in 0..128 {
            for value in &mut row[..width] {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                *value = (f64::from(seed) / 4_294_967_296.).to_string();
            }
            row[width] = (i % 8).to_string();
            features.write_record(&row[..width]).unwrap();
            labeled.write_record(&row).unwrap();
        }
        features.flush().unwrap();
        labeled.flush().unwrap();

        for (algorithm, data, option, value) in [
            ("ridge", "xy.csv", "--target", "y"),
            ("gaussian-nb", "xy.csv", "--target", "y"),
            ("mini-batch-kmeans", "x.csv", "--clusters", "8"),
        ] {
            run(
                dir,
                &["fit", algorithm, data, algorithm, option, value],
                true,
            );
            let summary = report(dir, &["inspect", algorithm]);
            assert_eq!(summary["rows"], 128);
            assert_eq!(summary["features"].as_array().unwrap().len(), width);
            let bytes = fs::read(dir.join(algorithm)).unwrap();
            let hash: String = Sha256::digest(&bytes)
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect();
            println!("{width} {algorithm} {} bytes {hash}", bytes.len());
        }
    }
}
