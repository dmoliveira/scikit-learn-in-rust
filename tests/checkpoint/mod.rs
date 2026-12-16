//! Shared helpers for editing one field of a saved estimator at a time.
use serde::de::DeserializeOwned;
use serde_json::{Value, from_value};

pub type Test = Result<(), Box<dyn std::error::Error>>;

pub fn reject<T: DeserializeOwned>(saved: &Value, edits: &[(&str, Value)]) {
    for (path, bad) in edits {
        let mut edited = saved.clone();
        *edited.pointer_mut(path).unwrap() = bad.clone();
        assert!(from_value::<T>(edited).is_err(), "{path}: {bad}");
    }
}
