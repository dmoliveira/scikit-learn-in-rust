//! The two ends of an answered question must be in the same source run.
//! A new run forgets the recent levels, but keeps both regressions.
use super::{DAY, Feed, Observation, Result, WARMUP};
use num_bigint::BigInt;
use num_rational::BigRational;
use serde::{Deserialize, Deserializer};
use sklearn_bench::online::Learner;

#[derive(Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub(super) struct Answer {
    feed: Feed,
    horizon: usize,
    pub issued_ms: i64,
    measured_ms: i64,
    pub target_ms: i64,
    pub available_ms: i64,
    value: f64,
    features: [f64; 2],
    pub ready: bool,
    pub transition: bool,
    #[serde(deserialize_with = "object")]
    prediction: Prediction,
    #[serde(deserialize_with = "object")]
    pub absolute_error: Errors,
}

#[derive(Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct Prediction {
    last: f64,
    ewma: f64,
    level: f64,
    residual: f64,
    // A missing seasonal forecast is explicitly null in the prediction.
    #[serde(deserialize_with = "Option::deserialize")]
    seasonal: Option<f64>,
}

#[derive(Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub(super) struct Errors {
    pub last: f64,
    ewma: f64,
    level: f64,
    pub residual: f64,
    // In the loss table the same key is absent, not null.
    #[serde(default, deserialize_with = "present")]
    pub seasonal: Option<f64>,
}

fn present<'de, D: Deserializer<'de>>(d: D) -> Result<Option<f64>, D::Error> {
    f64::deserialize(d).map(Some)
}

// Serde also accepts a positional array as a struct. An answer log must
// identify each model by name, even when two predictions happen to agree.
pub(super) fn object<'de, D: Deserializer<'de>, T: Deserialize<'de>>(d: D) -> Result<T, D::Error> {
    use serde::de::{MapAccess, Visitor, value::MapAccessDeserializer};
    struct Named<T>(std::marker::PhantomData<T>);
    impl<'de, T: Deserialize<'de>> Visitor<'de> for Named<T> {
        type Value = T;
        fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
            f.write_str("an object with named fields")
        }
        fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<T, A::Error> {
            T::deserialize(MapAccessDeserializer::new(map))
        }
    }
    d.deserialize_map(Named(std::marker::PhantomData))
}

impl Errors {
    pub fn common(&self) -> [f64; 4] {
        [self.last, self.ewma, self.level, self.residual]
    }
}

// Only the subgroup flag uses decimal levels. For example, 15.6 - 15.3
// in binary64 is less than 0.3, whereas 15.6 and 15.3 are three tenths apart.
fn decimal(value: f64) -> BigRational {
    let text = value.to_string();
    let places = text.split_once('.').map_or(0, |(_, tail)| tail.len());
    let units = text.replace('.', "").parse::<BigInt>().unwrap();
    BigRational::new(units, BigInt::from(10).pow(places as u32))
}

fn transition(feed: Feed, a: f64, b: f64, legacy: bool) -> bool {
    let limit = match feed {
        Feed::Weather => 0.3,
        Feed::Traffic => 60.,
        Feed::Bikes => 1.,
    };
    let delta = (a - b).abs();
    // All levels are finite and bounded by 100,000. Away from the cutoff,
    // rounding both levels and the subtraction cannot change this comparison.
    if legacy || (delta - limit).abs() > 4. * f64::EPSILON * (a.abs() + b.abs() + limit) {
        return delta >= limit;
    }
    decimal(a.max(b)) - decimal(a.min(b)) >= decimal(limit)
}

pub(super) fn replay(
    feed: Feed,
    h: usize,
    rows: &[Observation],
    legacy: bool,
    mut answer: impl FnMut(Answer) -> Result<()>,
) -> Result<usize> {
    let mut level = Learner::default();
    let mut residual = Learner::default();
    let tick = if feed == Feed::Weather { 360 } else { 60 };
    let mut season = 0;
    for run in rows.chunk_by(|a, b| feed.contiguous(b.reading.event_s - a.reading.event_s)) {
        let value = |i: usize| run[i].reading.value;
        let previous = |i: usize| value(i.saturating_sub(1));
        let features = |i| feed.features(value(i), value(i) - previous(i));
        let mut mean = value(0);
        for (i, row) in run.iter().enumerate() {
            // Receipt trains on the older features *before* the next issue.
            if let Some(j) = i.checked_sub(h)
                && run[j].issued_ms < row.reading.event_s * 1000
            {
                let x = features(j);
                level.learn(&x, value(i), WARMUP)?;
                residual.learn(&x, value(i) - value(j), WARMUP)?;
            }
            if i != 0 {
                mean = 0.75 * mean + 0.25 * value(i);
            }
            let Some(target) = run.get(i + h) else {
                continue;
            };
            if target.reading.event_s * 1000 <= row.issued_ms {
                continue;
            }
            // Look up yesterday's nominal target, not yesterday's issue or
            // the actual future source time. The cutoff increases monotonically.
            let wanted = row.reading.event_s - DAY / 1000 + h as i64 * tick;
            while season < rows.len() && rows[season].reading.event_s <= wanted {
                season += 1;
            }
            let seasonal = season.checked_sub(1).and_then(|j| {
                let lag = rows[j].reading;
                (wanted - lag.event_s <= if feed == Feed::Weather { 360 } else { 180 })
                    .then_some(lag.value)
            });
            let x = features(i);
            let prediction = Prediction {
                last: value(i),
                ewma: mean,
                level: level.predict(&x)?,
                residual: value(i) + residual.predict(&x)?,
                seasonal,
            };
            let error = |p: f64| (p - target.reading.value).abs();
            answer(Answer {
                feed,
                horizon: h,
                issued_ms: row.issued_ms,
                measured_ms: row.reading.event_s * 1000,
                target_ms: target.reading.event_s * 1000,
                available_ms: target.received_ms,
                value: target.reading.value,
                features: x,
                ready: level.updates() >= WARMUP,
                transition: transition(feed, value(i), previous(i), legacy),
                absolute_error: Errors {
                    last: error(prediction.last),
                    ewma: error(mean),
                    level: error(prediction.level),
                    residual: error(prediction.residual),
                    seasonal: seasonal.map(error),
                },
                prediction,
            })?;
        }
    }
    Ok(level.updates())
}
