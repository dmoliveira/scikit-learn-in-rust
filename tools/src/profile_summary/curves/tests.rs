use super::*;
use serde_json::json;

fn phase(ms: f64) -> Value {
    json!({"trials_ms":[ms], "median_ms":ms, "baseline_mib":2., "peak_mib":3., "extra_mib":1.})
}

fn fixture() -> (Value, Value) {
    let header =
        json!({"cpu":"test", "revision":"abc", "seed":42, "threads":1, "rounds":3, "repeats":1});
    // Native has the lower median fit time (4 vs 5), yet costs one more
    // millisecond to fit in two out of three matched rounds.
    let trials: Vec<_> = [(4., 3.), (1., 10.), (6., 5.)].into_iter().map(|(n, o)| {
        let other = json!({"fit":phase(o), "predict":phase(1.5)});
        json!({"native":{"fit":phase(n), "predict":phase(1.)}, "binding":other, "sklearn":other})
    }).collect();
    let q = json!({"gradient_inf":0., "max_prediction_error":0.,"max_reconstruction_error":0.});
    let s = json!({"ratio":1.5, "predict_ms":1.5, "native_extra_fit_ms":1., "saved_per_batch_ms":0.5, "recover_batches":2});
    (
        header,
        json!({
            "name":"regular","model":"ridge","shape":[11,2,5],"sha256":"a".repeat(64),
            "quality":{"native":q,"binding":q,"sklearn":q},"trials":trials,
            "summary":{"native_ms":1.,"binding":s,"sklearn":s}
        }),
    )
}

#[test]
fn paired_costs_and_the_end_of_a_fit_advantage() -> Result<()> {
    let (header, case) = fixture();
    let output = report(&format!("{header}\n{case}"), &mut Default::default(), true)?;
    assert!(output.contains("| +1.000000 | +0.500000 | ≥ 2 | 3 / 3 | — | — |"));
    assert!(output.contains("No block interval") && output.contains("Worker RSS"));
    Ok(())
}

#[test]
fn rejects_mismatched_files_and_inconsistent_worker_fields() -> Result<()> {
    let (h, c) = fixture();
    let mut inputs = evidence::Inputs::default();
    let mut check = |case: &Value| report(&format!("{h}\n{case}"), &mut inputs, false);
    check(&c)?;
    for (path, replacement) in [
        ("/sha256", json!("b".repeat(64))),
        ("/trials/1/native/fit/extra_mib", json!(3)),
        ("/trials/0/sklearn/predict/trials_ms", json!([2.])),
        ("/quality/native/gradient_inf", json!(0.5)),
        ("/summary/binding/ratio", json!(3)),
        ("/summary/sklearn/recover_batches", json!(0)),
    ] {
        let mut bad = c.clone();
        *bad.pointer_mut(path).unwrap() = replacement;
        assert!(check(&bad).is_err(), "{path}");
    }
    let duplicate = r#"{"native":{},"native":{},"sklearn":{},"binding":{}}"#;
    assert!(serde_json::from_str::<Round>(duplicate).is_err());
    Ok(())
}

#[test]
fn digits_subset_checks_the_graph_even_when_all_labels_match() -> Result<()> {
    let (mut h, mut c) = fixture();
    h["suite"] = json!("digits");
    c["model"] = json!("knn");
    c["name"] = json!("digits");
    c["orders"] = json!([["native", "brute", "default"]].repeat(3));
    let s = &c["summary"];
    c["summary"] =
        json!({"native_ms":s["native_ms"], "default":s["sklearn"], "brute":s["binding"]});
    for trial in c["trials"].as_array_mut().unwrap() {
        let values = trial.as_object_mut().unwrap();
        for (old, new) in [("binding", "brute"), ("sklearn", "default")] {
            let worker = values.remove(old).unwrap();
            values.insert(new.to_owned(), worker);
        }
    }
    let q = json!({"accuracy":0.8, "max_distance_error":0., "different_sets":0, "reordered_rows":0,
                  "label_disagreements":0, "graph_sha256":"a".repeat(64), "labels_sha256":"b".repeat(64)});
    c["quality"] = json!({"native":q,"default":q,"brute":q});
    let mut inputs = evidence::Inputs::default();
    let mut run = |h: &Value, c: &Value| report(&format!("{h}\n{c}"), &mut inputs, false);
    run(&h, &c)?;
    h["suite"] = json!("images");
    c["sha256"] = json!("d".repeat(64));
    assert!(run(&h, &c).is_err());
    c["sha256"] = json!("a".repeat(64));
    c["quality"]["brute"]["reordered_rows"] = json!(2);
    assert!(run(&h, &c).is_err());
    c["quality"]["brute"]["graph_sha256"] = json!("c".repeat(64));
    assert!(run(&h, &c)?.contains("order 2, sets 0, labels 0"));
    Ok(())
}

#[test]
fn only_verified_reversed_triplets_get_block_intervals() -> Result<()> {
    let (mut h, mut c) = fixture();
    h["rounds"] = json!(10);
    h["balanced"] = json!(true);
    c["balanced"] = json!(true);
    c["trials"] = json!(vec![c["trials"][0].clone(); 10]);
    let order = ["native", "sklearn", "binding"];
    let reversed = ["binding", "sklearn", "native"];
    c["orders"] = json!([order, reversed].repeat(5));
    for name in ["binding", "sklearn"] {
        c["summary"][name]["interval"] = json!([1.5, 1.5]);
    }
    let run = |c: &Value| report(&format!("{h}\n{c}"), &mut Default::default(), false);
    assert!(run(&c)?.contains("1.5000 [1.5000, 1.5000]"));
    // One reversed block loses money on every batch. It must be drawn
    // at least three times out of five for the median saving to flip.
    // 10 × 4² + 5 × 4 + 1 = 181 draws have no recovery.
    for i in [0, 1] {
        c["trials"][i]["binding"]["predict"] = phase(0.5);
    }
    c["summary"]["binding"]["interval"][0] = json!(0.5);
    assert!(run(&c)?.contains("≥ 2 | 8 / 10 | [2, never] | 181 / 3125"));
    c["orders"][9] = json!(order);
    assert!(run(&c).is_err());
    c["orders"][9] = json!(reversed);
    c["summary"]["binding"]["interval"][1] = json!(2.);
    assert!(run(&c).is_err());
    Ok(())
}
