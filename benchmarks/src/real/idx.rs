//! Stage the same checked IDX prefixes as the native neighbor comparison.
use super::Split;
use crate::cache::Dataset;
use anyhow::Result;
use sklearn_bench::{Job, idx};

pub(super) fn load(job: &Job, source: &Dataset) -> Result<Split> {
    let (x, y) = idx::load(source, true, job.train)?;
    let (test, truth) = idx::load(source, false, job.test)?;
    Ok(Split { x, y, test, truth })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::real::{Prepared, Targets, write_train};
    use flate2::{Compression, read::MultiGzDecoder, write::GzEncoder};
    use sklearn_bench::{
        Case, Request,
        idx::{PIXELS, decode},
    };
    use sklearn_rust::{Matrix, Vector};
    use std::io::Write;

    #[test]
    fn compressed_idx_rejects_every_truncation_and_corrupt_trailers() -> Result<()> {
        fn gzip(bytes: &[u8]) -> Result<Vec<u8>> {
            let mut encoder = GzEncoder::new(Vec::new(), Compression::default());
            encoder.write_all(bytes)?;
            Ok(encoder.finish()?)
        }
        let mut images = vec![0, 0, 8, 3, 0, 0, 0, 1, 0, 0, 0, 28, 0, 0, 0, 28];
        images.resize(16 + PIXELS, 42);
        let labels = [0, 0, 8, 1, 0, 0, 0, 1, 7];
        for end in 0..images.len() {
            assert!(decode(&images[..end], &labels[..], 1, 1).is_err());
        }
        for end in 0..labels.len() {
            assert!(decode(&images[..], &labels[..end], 1, 1).is_err());
        }
        let x = gzip(&images)?;
        let y = gzip(&labels)?;
        let parse =
            |x: &[u8], y: &[u8]| decode(MultiGzDecoder::new(x), MultiGzDecoder::new(y), 1, 1);
        assert!(parse(&x, &y).is_ok());
        for end in 0..x.len() {
            assert!(parse(&x[..end], &y).is_err(), "image cut at {end}");
        }
        for end in 0..y.len() {
            assert!(parse(&x, &y[..end]).is_err(), "label cut at {end}");
        }
        for i in x.len() - 8..x.len() {
            let mut bad = x.clone();
            bad[i] ^= 1;
            assert!(parse(&bad, &y).is_err(), "image trailer byte {i}");
        }
        for i in y.len() - 8..y.len() {
            let mut bad = y.clone();
            bad[i] ^= 1;
            assert!(parse(&x, &bad).is_err(), "label trailer byte {i}");
        }
        let mut extra_member = x.clone();
        extra_member.extend(gzip(&[0])?);
        assert!(parse(&extra_member, &y).is_err());
        Ok(())
    }

    #[test]
    fn knn_keeps_the_last_query_and_counts_mistakes_by_true_class() -> Result<()> {
        let job = Job {
            case: Case::MnistKnn,
            train: 10,
            test: 257,
            features: 2,
            seed: 42,
            threads: 1,
            repeats: 1,
            batch_rows: None,
            average: None,
        };
        let dir = tempfile::tempdir()?;
        let x = Matrix::from_shape_fn((10, 2), |(i, _)| f64::from(i >= 5));
        let y = Vector::from_shape_fn(10, |i| if i >= 5 { 9. } else { 0. });
        write_train(&dir, &x, &y)?;
        let mut test = Matrix::zeros((job.test, 2));
        test.row_mut(256).fill(1.);
        std::fs::write(
            dir.path().join("test"),
            bytemuck::cast_slice::<_, u8>(test.as_slice().unwrap()),
        )?;
        let data = Prepared {
            dir,
            targets: Targets::Dense {
                truth: Vector::zeros(job.test),
                dummy: vec![0.; job.test],
            },
        };
        let req = Request {
            job,
            prepared: Some(data.dir.path().into()),
        };
        let output = crate::native::run(&req)?;
        let (scores, comparison) = crate::quality::compare(
            &req.job,
            Some(&data),
            &output.predictions,
            &vec![0.; req.job.test],
        )?;
        assert_eq!(comparison.value, 256. / 257.);
        let errors = |name| scores.iter().find(|s| s.name == name).unwrap().rust;
        assert_eq!(errors("Class 0 errors"), 1.);
        assert_eq!(errors("Class 9 errors"), 0.);
        Ok(())
    }

    #[test]
    fn idx_checks_both_files_even_beyond_the_selected_prefix() -> Result<()> {
        let mut images = vec![0, 0, 8, 3, 0, 0, 0, 2, 0, 0, 0, 28, 0, 0, 0, 28];
        images.resize(16 + 2 * PIXELS, 0);
        images[16] = 255;
        images[15 + PIXELS] = 127;
        let mut labels = vec![0, 0, 8, 1, 0, 0, 0, 2, 7, 9];
        let parse = |x: &[u8], y: &[u8]| decode(x, y, 2, 1);
        let (x, y) = parse(&images, &labels)?;
        assert_eq!(x.dim(), (1, PIXELS));
        assert_eq!((x[[0, 0]], x[[0, 1]], x[[0, 783]]), (1., 0., 127. / 255.));
        assert_eq!(y.to_vec(), [7.]);
        for index in [2, 3, 4, 11, 15] {
            let mut bad = images.clone();
            bad[index] ^= 1;
            assert!(parse(&bad, &labels).is_err());
        }
        for index in [3, 7, 9] {
            let mut bad = labels.clone();
            bad[index] = 255;
            assert!(parse(&images, &bad).is_err());
        }
        assert!(parse(&images[..images.len() - 1], &labels).is_err());
        assert!(parse(&images, &labels[..9]).is_err());
        images.push(0);
        assert!(parse(&images, &labels).is_err());
        images.pop();
        labels.push(0);
        assert!(parse(&images, &labels).is_err());
        Ok(())
    }
}
