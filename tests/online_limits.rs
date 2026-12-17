#![cfg(feature = "serde")]

use serde::de::DeserializeOwned;
use serde_json::from_reader;
use sklearn_rust::metrics::native::{BinaryCalibration, DiscreteBinaryRanking, RollingErrorRank};
use std::io::Cursor;

// An unhinted array needs one more look ahead at the limit to distinguish
// its closing bracket from another entry. The entry itself is off limits.
fn check<T: DeserializeOwned>(field: &str, item: &str, limit: usize, rest: &str) {
    let prefix = format!("{item},").repeat(limit - 1);
    let full = format!(r#""{field}":[{prefix}{item}"#);
    for first in [true, false] {
        let object = |end: &str| {
            if first {
                format!("{{{full}{end}],{rest}}}")
            } else {
                format!("{{{rest},{full}{end}]}}")
            }
        };
        serde_json::from_str::<T>(&object("")).unwrap();
        let input = object(&format!(",\"{}\"", "x".repeat(4096)));
        let start = input.find("\"xxx").unwrap();
        let mut reader = Cursor::new(input.as_bytes());
        let error = from_reader::<_, T>(&mut reader).err().unwrap().to_string();
        let consumed = reader.position() as usize - start;
        assert_eq!(consumed, 1, "{field} first={first}: {error}");
        assert!(error.contains("invalid length 65537"), "{error}");
    }
}

#[test]
fn errors_before_or_after_parameters() {
    check::<RollingErrorRank>(
        "errors",
        "-0.0",
        RollingErrorRank::MAX_WINDOW,
        r#""count":65536,"window":65536,"rank":1"#,
    );
}

#[test]
fn levels_before_or_after_count() {
    check::<DiscreteBinaryRanking>(
        "levels",
        "[0,0]",
        DiscreteBinaryRanking::MAX_LEVELS,
        r#""rows":0"#,
    );
}

#[test]
fn bins_before_or_after_statistics() {
    let state = serde_json::to_value(BinaryCalibration::new(1).unwrap()).unwrap();
    check::<BinaryCalibration>(
        "bins",
        &state["bins"][0].to_string(),
        BinaryCalibration::MAX_BINS,
        &format!(r#""rows":0,"loss":{}"#, state["loss"]),
    );
}
