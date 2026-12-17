use super::Series;
use crate::metrics::{BinaryCalibration, DiscreteBinaryRanking, RollingErrorRank};
use serde::{
    Deserializer,
    de::{DeserializeOwned, DeserializeSeed, Error, SeqAccess, Visitor, value},
};
use serde_json::{Value, from_str, from_value, json};
use std::process::Command;

fn cases<T: DeserializeOwned>(kind: &str, mut check: impl FnMut(T)) {
    let output = Command::new("lake")
        .args(["env", "lean", "--run"])
        .args(["benchmarks/check_metric_restore.lean", kind])
        .arg(usize::BITS.to_string())
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    for line in std::str::from_utf8(&output.stdout).unwrap().lines() {
        check(from_str(line).unwrap());
    }
}

// Count requests for another element separately from actual typed reads.
// The rejecting seed receives a deserializer but must never call into it.
struct Source<'a> {
    tokens: &'a [Option<u64>],
    hint: Option<usize>,
    requests: usize,
    decodes: usize,
}

impl<'de> SeqAccess<'de> for Source<'_> {
    type Error = value::Error;

    fn size_hint(&self) -> Option<usize> {
        self.hint
    }

    fn next_element_seed<S: DeserializeSeed<'de>>(
        &mut self,
        seed: S,
    ) -> Result<Option<S::Value>, Self::Error> {
        self.requests += 1;
        if self.requests > self.tokens.len() {
            return Ok(None);
        }
        seed.deserialize(self).map(Some)
    }
}

impl<'de> Deserializer<'de> for &mut Source<'_> {
    type Error = value::Error;

    fn deserialize_any<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        self.decodes += 1;
        match self.tokens[self.requests - 1] {
            Some(word) => visitor.visit_f64(f64::from_bits(word)),
            None => Err(Error::custom("malformed")),
        }
    }

    serde::forward_to_deserialize_any! {
        bool i8 i16 i32 i64 u8 u16 u32 u64 f32 f64 char str string bytes byte_buf
        option unit unit_struct newtype_struct seq tuple tuple_struct map struct
        enum identifier ignored_any
    }
}

#[test]
#[ignore = "requires cargo xtask proofs and the pinned Lake toolchain"]
fn lean_metric_probes_count_every_request_and_typed_read() {
    type Frame = (usize, usize, Option<usize>, usize, usize, usize, Vec<u64>);
    type Case = (Vec<Option<u64>>, Vec<Frame>);
    let mut outcomes = [0; 5];
    let mut stopped = 0;
    cases("probes", |(tokens, frames): Case| {
        for (low, cap, hint, stop, requests, decodes, kept) in frames {
            let mut seq = Source {
                tokens: &tokens,
                hint,
                requests: 0,
                decodes: 0,
            };
            let result = Series {
                lengths: low..=cap,
                name: "entries",
                check: |&x: &f64| {
                    if x.is_finite() && x >= 0. {
                        Ok(())
                    } else {
                        Err("rejected")
                    }
                },
            }
            .visit_seq(&mut seq);
            assert_eq!((seq.requests, seq.decodes), (requests, decodes));
            assert!(decodes <= cap && requests <= cap + 1);
            outcomes[stop] += 1;
            match stop {
                0 => assert!(result.unwrap().into_iter().map(f64::to_bits).eq(kept)),
                1 => {
                    let kind = if tokens[decodes - 1].is_some() {
                        "rejected"
                    } else {
                        "malformed"
                    };
                    assert_eq!(result.unwrap_err().to_string(), kind);
                }
                _ => {
                    let length = match stop {
                        2 => {
                            stopped += usize::from(tokens[cap].is_none());
                            cap + 1
                        }
                        3 => hint.unwrap(),
                        4 => 0,
                        _ => unreachable!(),
                    };
                    let err = result.unwrap_err().to_string();
                    let expected = format!("invalid length {length},");
                    assert!(err.starts_with(&expected), "{err}");
                }
            }
        }
    });
    assert!(outcomes.iter().all(|&n| n > 0) && stopped > 0);
    println!("done / entry / excess / hint / short {outcomes:?}; {stopped} malformed extras");
}

// Exercise both a streaming JSON array and an already materialized one.
fn reload<T: DeserializeOwned>(saved: Value) -> [Option<T>; 2] {
    [from_str(&saved.to_string()).ok(), from_value(saved).ok()]
}

#[test]
#[ignore = "requires cargo xtask proofs and the pinned Lake toolchain"]
fn lean_metric_windows_match_bits_and_counts() {
    type Frame = (usize, usize, usize, bool, Option<u64>);
    let mut outcomes = [0; 2];
    cases("windows", |(raw, frames): (Vec<u64>, Vec<Frame>)| {
        let errors: Vec<_> = raw.iter().copied().map(f64::from_bits).collect();
        for (window, rank, count, accept, value) in frames {
            let saved = json!({"errors":errors,"count":count,"rank":rank,"window":window});
            for state in reload::<RollingErrorRank>(saved) {
                assert_eq!(state.is_some(), accept);
                outcomes[usize::from(accept)] += 1;
                if let Some(state) = state {
                    assert_eq!(state.count(), count);
                    assert_eq!(state.value().map(f64::to_bits), value);
                    assert!(state.errors().map(f64::to_bits).eq(raw.iter().copied()));
                }
            }
        }
    });
    assert!(outcomes.iter().all(|&n| n > 0));
    println!("windows rejected / accepted {outcomes:?}");
}

// Use exact dyadic forecasts in the interior of each bin. Start with a
// real checkpoint, then replace the discrete fields with the candidate.
fn bins(pairs: &[[usize; 2]]) -> Option<Value> {
    if pairs.iter().flatten().any(|&n| n > 2) {
        return None;
    }
    let mut model = BinaryCalibration::new(pairs.len().max(1)).unwrap();
    for (i, &[count, positives]) in pairs.iter().enumerate() {
        let p = match pairs.len() {
            1 => 0.5,
            2 => [0.25, 0.75][i],
            3 => [0.125, 0.5, 0.875][i],
            _ => unreachable!(),
        };
        for j in 0..count {
            model
                .partial_fit_one(usize::from(j < positives), p)
                .unwrap();
        }
    }
    let mut saved = serde_json::to_value(model).unwrap();
    saved["bins"].as_array_mut().unwrap().truncate(pairs.len());
    for (i, &[_, positives]) in pairs.iter().enumerate() {
        saved["bins"][i]["positives"] = json!(positives);
    }
    Some(saved)
}

#[test]
#[ignore = "requires cargo xtask proofs and the pinned Lake toolchain"]
fn lean_metric_tables_match_checked_addition_and_subtraction() {
    type Frame = (usize, bool, bool);
    type Case = (Vec<[usize; 2]>, Vec<Frame>);
    let mut levels = [0; 2];
    let mut forecasts = [0; 2];
    cases("tables", |(pairs, frames): Case| {
        let mut calibration = bins(&pairs);
        for (rows, rank_ok, bins_ok) in frames {
            let saved = json!({"levels":pairs,"rows":rows});
            for state in reload::<DiscreteBinaryRanking>(saved) {
                assert_eq!(state.is_some(), rank_ok, "{pairs:?} rows={rows}");
                levels[usize::from(rank_ok)] += 1;
                if let Some(state) = state {
                    assert_eq!(serde_json::to_value(state).unwrap()["levels"], json!(pairs));
                }
            }
            if let Some(saved) = &mut calibration {
                saved["rows"] = json!(rows);
                for state in reload::<BinaryCalibration>(saved.clone()) {
                    assert_eq!(state.is_some(), bins_ok, "{pairs:?} rows={rows}");
                    forecasts[usize::from(bins_ok)] += 1;
                    if let Some(state) = state {
                        assert_eq!(serde_json::to_value(state).unwrap(), *saved);
                    }
                }
            }
        }
    });
    assert!(levels.iter().chain(&forecasts).all(|&n| n > 0));
    println!("rejected / accepted levels {levels:?} bins {forecasts:?}");
}
