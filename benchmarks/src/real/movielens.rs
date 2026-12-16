//! GroupLens orders rows by user and movie, not by time. Split on the
//! timestamp before learning either ID dictionary or any rating statistics.
use super::{Prepared, Targets};
use anyhow::{Error, Result, ensure};
use rand::{SeedableRng, rngs::StdRng, seq::SliceRandom};
use serde::Serialize;
use sklearn_bench::Job;
use sklearn_rust::{Vector, metrics::native as metrics};
use std::{
    collections::HashMap,
    fs::File,
    io::{BufWriter, Read, Write},
};
use tempfile::TempDir;

const CUTOFF: u32 = 1_546_300_800; // 2019-01-01 00:00 UTC
pub mod ranking;

#[derive(Clone, Copy, Serialize)]
pub struct EntityScore {
    pub entity: &'static str,
    pub known: usize,
    pub cold_rows: usize,
    pub rmse: f64,
    pub mae: f64,
}

struct Rating {
    ids: [u32; 2],
    half_stars: u8,
}

struct History {
    index: u32,
    sum: f64,
    count: u32,
}

fn scan(input: impl Read, expected: usize, mut visit: impl FnMut([u32; 2], u8, u32)) -> Result<()> {
    let mut reader = csv::Reader::from_reader(input);
    ensure!(
        reader
            .headers()?
            .iter()
            .eq(["userId", "movieId", "rating", "timestamp"]),
        "unexpected MovieLens schema"
    );
    let mut row = csv::StringRecord::new();
    let mut count = 0;
    while reader.read_record(&mut row)? {
        ensure!(count < expected, "extra ratings");
        let ids = [row[0].parse::<u32>()?, row[1].parse()?];
        let rating = row[2].parse::<f64>()?;
        let time = row[3].parse::<u32>()?;
        ensure!(
            ids[0] > 0 && ids[1] > 0 && time > 0,
            "invalid rating IDs or timestamp"
        );
        ensure!(
            (0.5..=5.).contains(&rating) && (rating * 2.).fract() == 0.,
            "invalid rating"
        );
        visit(ids, (rating * 2.) as u8, time);
        count += 1;
    }
    ensure!(count == expected, "missing ratings");
    Ok(())
}

pub(super) fn prepare(job: &mut Job, input: impl Read, dir: TempDir) -> Result<Prepared> {
    let mut train = Vec::with_capacity(job.train);
    let mut test = Vec::new();
    let mut histories: [HashMap<u32, History>; 2] = Default::default();
    let mut sum = 0.;
    let expected = job.train + job.test;
    scan(input, expected, |mut ids, half_stars, time| {
        if time >= CUTOFF {
            // Retain original IDs: a matching earlier rating may appear later in the file.
            test.push(Rating { ids, half_stars });
            return;
        }
        let rating = f64::from(half_stars) / 2.;
        sum += rating;
        for (id, map) in ids.iter_mut().zip(&mut histories) {
            let index = map.len() as u32;
            let entity = map.entry(*id).or_insert(History {
                index,
                sum: 0.,
                count: 0,
            });
            entity.sum += rating;
            entity.count += 1;
            *id = entity.index;
        }
        train.push(Rating { ids, half_stars });
    })?;
    ensure!(
        train.len() + test.len() == expected && !train.is_empty() && !test.is_empty(),
        "incorrect MovieLens split"
    );
    job.train = train.len();
    job.test = test.len();
    job.features = histories[0].len() + histories[1].len();
    let movie_offset = histories[0].len() as u32;
    let mean = sum / job.train as f64;
    train.shuffle(&mut StdRng::seed_from_u64(job.seed.into()));
    let open = |file| File::create(dir.path().join(file)).map(BufWriter::new);
    let mut labels = open("train.labels")?;
    let mut ids = open("train.ids")?;
    for r in train {
        ids.write_all(bytemuck::cast_slice(&[r.ids[0], r.ids[1] + movie_offset]))?;
        labels.write_all(&(f64::from(r.half_stars) / 2. - mean).to_ne_bytes())?;
    }
    labels.flush()?;
    ids.flush()?;

    let mut ids = open("test.ids")?;
    let mut truth = Vector::zeros(job.test);
    let mut predictions = [Vector::zeros(job.test), Vector::zeros(job.test)];
    let mut cold = [0; 2];
    for (i, r) in test.into_iter().enumerate() {
        // All metrics compare residual ratings. Subtracting the same training
        // mean from predictions and truth preserves RMSE, MAE and R².
        truth[i] = f64::from(r.half_stars) / 2. - mean;
        let mut pair = [u32::MAX; 2];
        for j in 0..2 {
            if let Some(h) = histories[j].get(&r.ids[j]) {
                pair[j] = h.index + [0, movie_offset][j];
                predictions[j][i] = h.sum / f64::from(h.count) - mean;
            } else {
                cold[j] += 1;
            }
        }
        ids.write_all(bytemuck::cast_slice(&pair))?;
    }
    ids.flush()?;
    let baseline = |j: usize, entity| -> Result<EntityScore> {
        Ok(EntityScore {
            entity,
            known: histories[j].len(),
            cold_rows: cold[j],
            rmse: metrics::root_mean_squared_error(&truth, &predictions[j]).map_err(Error::msg)?,
            mae: metrics::mean_absolute_error(&truth, &predictions[j]).map_err(Error::msg)?,
        })
    };
    let entities = [baseline(0, "User")?, baseline(1, "Movie")?];
    Ok(Prepared {
        dir,
        targets: Targets::Ratings { truth, entities },
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use sklearn_bench::{Case, Request};
    use sklearn_rust::array;

    fn stage(text: &str) -> Result<(Prepared, Request)> {
        let mut job = Job {
            case: Case::Movielens,
            train: 6,
            test: 0,
            features: 0,
            seed: 42,
            repeats: 1,
            threads: 1,
            batch_rows: None,
            average: None,
        };
        let csv = format!("userId,movieId,rating,timestamp\n{text}");
        let p = prepare(&mut job, csv.as_bytes(), tempfile::tempdir()?)?;
        let req = Request {
            job,
            prepared: Some(p.dir.path().to_owned()),
        };
        Ok((p, req))
    }

    #[test]
    fn interleaved_times_and_cold_ids_do_not_change_training() -> Result<()> {
        let data = "7,8,5,1546300800\n7,9,4,1546300799\n1,8,2,23\n2,9,3,1546300801\n7,10,3,1546300802\n2,10,3,1546300803\n";
        let (p, req) = stage(data)?;
        let (_p2, other) = stage(&data.replace("7,8,5,", "19,25,1,"))?;
        assert_eq!(req.job.features, 4);
        assert_eq!(
            req.sparse(true)?.into_parts(),
            other.sparse(true)?.into_parts()
        );
        assert_eq!(req.rating_targets()?, other.rating_targets()?);
        let Targets::Ratings { truth, entities } = p.targets else {
            unreachable!()
        };
        assert_eq!(truth, array![2., 0., 0., 0.]);
        assert_eq!(
            req.sparse(false)?.to_dense(),
            array![
                [1., 0., 0., 1.],
                [0., 0., 1., 0.],
                [1., 0., 0., 0.],
                [0., 0., 0., 0.]
            ]
        );
        assert_eq!(entities.map(|e| e.cold_rows), [2, 2]);
        assert_eq!(entities.map(|e| e.mae), [0.5, 1.]);
        for bad in ["0", "4.1", "NaN", "5.5"] {
            assert!(stage(&data.replace("7,8,5,", &format!("7,8,{bad},"))).is_err());
        }
        Ok(())
    }
}
