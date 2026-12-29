#![cfg(feature = "serde")]

use serde_json::{from_value, json, to_value};
use sklearn_rust::{
    array,
    feature_selection::{VarianceMask, VarianceThreshold},
    impute::{
        ChainedImputation, Imputation, ImputationOrder, IterativeImputer, KNNImputer,
        MissingIndicator, NeighborImputation, SimpleImputer, Strategy,
    },
    preprocessing::{
        MaxAbsScaler, MinMaxScaler, PowerMap, PowerTransformer, QuantileMap, QuantileTransformer,
        RobustScaler,
    },
};

const NA: f64 = f64::NAN;
type Result = std::result::Result<(), Box<dyn std::error::Error>>;

#[test]
fn quantile_columns_keep_ties_and_completely_missing_features() -> Result {
    let x = array![[1., NA, 3.], [2., NA, 6.], [2., NA, 12.], [5., NA, 24.]];
    for k in [1, 3, 7, 10] {
        let fit = QuantileTransformer::new(k).fit(&x)?;
        let resumed: QuantileMap = from_value(to_value(&fit)?)?;
        assert_eq!(resumed.references(), fit.references());
        let query = array![[2., 0., 7.], [10., 1., -3.]];
        let scores = resumed.transform(&query)?;
        let expected = fit.transform(&query)?;
        for j in [0, 2] {
            assert_eq!(scores.column(j), expected.column(j));
        }
        assert!(scores.column(1).iter().all(|v| v.is_nan()));
        assert!(resumed.inverse_transform(&scores)?[[0, 1]].is_nan());
    }
    let state = to_value(QuantileTransformer::new(3).fit(&x)?)?;
    for (path, value) in [
        ("/columns/data/1", json!(10.)),
        ("/columns/data/2", json!(null)),
        ("/columns/data/4", json!(0.)),
        ("/columns/dim/0", json!(2)),
    ] {
        let mut bad = state.clone();
        *bad.pointer_mut(path).unwrap() = value;
        assert!(from_value::<QuantileMap>(bad).is_err(), "{path}");
    }
    let mut bad = state;
    bad["columns"] = to_value(sklearn_rust::Matrix::zeros((2, 0)))?;
    assert!(from_value::<QuantileMap>(bad).is_err());
    Ok(())
}

#[test]
fn power_reload_checks_the_entire_standardization_before_applying_it() -> Result {
    let x = array![[1., -2.], [3., -4.], [7., -9.], [12., -10.]];
    let query = array![[-1., 3.], [1., -2.]];
    let fit = PowerTransformer::default().fit(&x)?;
    let state = to_value(&fit)?;
    let resumed: PowerMap = from_value(state.clone())?;
    let z = resumed.transform(&query)?;
    assert_eq!(z, fit.transform(&query)?);
    assert_eq!(resumed.inverse_transform(&z)?, fit.inverse_transform(&z)?);
    for key in ["shifts", "means", "scales"] {
        let mut bad = state.clone();
        bad["scaling"]["Standardized"][key] = to_value(array![1.])?;
        assert!(from_value::<PowerMap>(bad).is_err(), "{key}");
    }
    let mut bad = state.clone();
    bad["scaling"]["Standardized"]["scales"]["data"][1] = json!(0.);
    assert!(from_value::<PowerMap>(bad).is_err());
    let mut bad = state;
    bad["scaling"]["Raw"] = json!(null);
    assert!(from_value::<PowerMap>(bad).is_err());
    Ok(())
}

#[test]
fn a_unit_divisor_is_not_the_observed_maximum() -> Result {
    let first = array![[0., 0.], [0., 1.]];
    let next = array![[0.5, 0.5]];
    let probe = array![[0.25, 0.25]];
    let mut range: MinMaxScaler = from_value(to_value(MinMaxScaler::fit(&first)?)?)?;
    let mut abs: MaxAbsScaler = from_value(to_value(MaxAbsScaler::fit(&first)?)?)?;
    assert_eq!(range.transform(&probe)?, probe);
    assert_eq!(abs.transform(&probe)?, probe);
    range.partial_fit(&next)?;
    abs.partial_fit(&next)?;
    assert_eq!(range.transform(&probe)?, array![[0.5, 0.25]]);
    assert_eq!(abs.transform(&probe)?, array![[0.5, 0.25]]);
    Ok(())
}

#[test]
fn changing_the_output_units_reuses_the_original_extrema() -> Result {
    let x = array![[10., 4.], [14., 4.]];
    let legacy = to_value(MinMaxScaler::fit(&x)?)?;
    assert!(legacy.get("feature_range").is_none());
    let mut model: MinMaxScaler = from_value(legacy)?;
    assert_eq!(model.feature_range(), (0., 1.));
    model.partial_fit_with_range(&array![[12., 5.]], (-2., 6.))?;
    let mut saved = to_value(model)?;
    let mut restored: MinMaxScaler = from_value(saved.clone())?;
    assert_eq!(restored.feature_range(), (-2., 6.));
    assert_eq!(restored.transform(&x)?, array![[-2., -2.], [6., -2.]]);
    restored.partial_fit(&array![[18., 8.]])?;
    assert_eq!(restored.transform(&array![[14., 5.]])?, array![[2., 0.]]);
    saved["feature_range"] = json!([6., -2.]);
    assert!(from_value::<MinMaxScaler>(saved).is_err());
    Ok(())
}

#[test]
fn reject_contradictory_extrema_and_divisors() -> Result {
    let x = array![[0., 2.], [1., 2.]];
    let state = to_value(MinMaxScaler::fit(&x)?)?;
    let mut wrong = state.clone();
    wrong["max"] = to_value(array![1.])?;
    assert!(from_value::<MinMaxScaler>(wrong).is_err());
    let mut wrong = state.clone();
    wrong["min"]["data"][0] = json!(2.);
    assert!(from_value::<MinMaxScaler>(wrong).is_err());
    let mut wrong = state;
    wrong["min"]["data"][0] = json!(-f64::MAX);
    wrong["max"]["data"][0] = json!(f64::MAX);
    assert!(from_value::<MinMaxScaler>(wrong).is_err());
    let mut wrong = to_value(MaxAbsScaler::fit(&x)?)?;
    wrong["max_abs"]["data"][1] = json!(-1.);
    assert!(from_value::<MaxAbsScaler>(wrong).is_err());
    let mut wrong = to_value(RobustScaler::fit(&x)?)?;
    wrong["scale"]["data"][1] = json!(0.);
    assert!(from_value::<RobustScaler>(wrong).is_err());
    Ok(())
}

#[test]
fn undefined_scaler_statistics_round_trip_only_as_consistent_pairs() -> Result {
    let x = array![[NA, -3.], [NA, 1.]];
    let next = array![[4., -5.]];
    let mut state = to_value(MinMaxScaler::fit(&x)?)?;
    assert_eq!(state["min"]["data"], json!([null, -3.]));
    let mut range: MinMaxScaler = from_value(state.clone())?;
    range.partial_fit(&next)?;
    assert!(range.scale()[0].is_nan());
    assert_eq!(range.scale()[1], 1. / 6.);
    state["min"]["data"][0] = json!(0.);
    assert!(from_value::<MinMaxScaler>(state).is_err());

    let mut abs: MaxAbsScaler = from_value(to_value(MaxAbsScaler::fit(&x)?)?)?;
    abs.partial_fit(&next)?;
    assert!(abs.scale()[0].is_nan());
    assert_eq!(abs.scale()[1], 5.);
    let mut state = to_value(RobustScaler::fit(&x)?)?;
    let robust: RobustScaler = from_value(state.clone())?;
    assert!(robust.transform(&next)?[[0, 0]].is_nan());
    assert_eq!(robust.center()[1], -1.);
    state["scale"]["data"][0] = json!(1.);
    assert!(from_value::<RobustScaler>(state).is_err());
    Ok(())
}

#[test]
fn a_dropped_column_differs_from_a_zero_fill() -> Result {
    let x = array![[NA, 0., 2.], [NA, 0., 6.]];
    let q = array![[7., NA, NA]];
    for keep in [false, true] {
        let cfg = SimpleImputer {
            strategy: Strategy::Median,
            keep_empty_features: keep,
        };
        let model: Imputation = from_value(to_value(cfg.fit(&x)?)?)?;
        let expected = if keep {
            array![[7., 0., 4.]]
        } else {
            array![[0., 4.]]
        };
        assert_eq!(model.transform(&q)?, expected);
    }
    let mut state = to_value(VarianceThreshold(0.).fit(&x)?)?;
    let mask: VarianceMask = from_value(state.clone())?;
    assert!(mask.variances()[0].is_nan());
    assert_eq!(mask.indices(), &[2]);
    state["threshold"] = json!(4.);
    assert!(from_value::<VarianceMask>(state.clone()).is_err());
    state["threshold"] = json!(0.);
    state["variances"][0] = json!(-1.);
    assert!(from_value::<VarianceMask>(state).is_err());
    let mut flags = to_value(MissingIndicator::fit(&x)?)?;
    for invalid in [json!([3]), json!([0, 0]), json!([2, 0])] {
        flags["columns"] = invalid;
        assert!(from_value::<MissingIndicator>(flags.clone()).is_err());
    }
    Ok(())
}

#[test]
fn standalone_marker_survives_reload_and_old_indicators_still_flag_nan() -> Result {
    let legacy = json!({"width": 2, "columns": [1], "error_on_new": true});
    let old: MissingIndicator = from_value(legacy.clone())?;
    assert!(old.missing_value().is_nan());
    assert_eq!(old.transform(&array![[0., NA]])?, array![[1.]]);
    assert_eq!(to_value(&old)?, legacy);
    let x = array![[1., -0.3], [2., 0.]];
    let model = MissingIndicator::fit_with_marker(&x, -0.3, false, true)?;
    let restored: MissingIndicator = from_value(to_value(model)?)?;
    assert_eq!(restored.missing_value(), -0.3);
    assert_eq!(restored.transform(&x)?, array![[1.], [0.]]);
    Ok(())
}

#[test]
fn simple_fit_and_optional_flags_must_agree_on_the_missing_marker() -> Result {
    let rule = SimpleImputer::new(Strategy::Median);
    let x = array![[1., -99.], [3., 4.]];
    for flags in [false, true] {
        let fit = rule.fit_with_marker(&x, -99., flags)?;
        let state = to_value(&fit)?;
        let restored: Imputation = from_value(state.clone())?;
        assert_eq!(restored.missing_value(), -99.);
        assert_eq!(restored.transform(&x)?, fit.transform(&x)?);
        assert!(restored.transform(&array![[NA, 1.]]).is_err());
        if flags {
            for key in ["marker", "indicator"] {
                let mut invalid = state.clone();
                if key == "marker" {
                    invalid.as_object_mut().unwrap().remove(key);
                } else {
                    invalid[key]["marker"] = json!(-10.);
                }
                assert!(from_value::<Imputation>(invalid).is_err());
            }
        }
    }
    Ok(())
}

#[test]
fn simple_indicators_survive_reload_in_the_original_feature_space() -> Result {
    let x = array![[1., NA, 4.], [3., NA, NA]];
    let q = array![[NA, 8., NA]];
    let cfg = SimpleImputer::new(Strategy::Mean);
    let legacy = json!({"statistics": [2., null, 4.]});
    assert_eq!(to_value(cfg.fit(&x)?)?, legacy);
    assert_eq!(
        from_value::<Imputation>(legacy)?.transform(&q)?,
        array![[2., 4.]]
    );
    let state = to_value(cfg.fit_with_options(&x, true)?)?;
    let restored: Imputation = from_value(state.clone())?;
    assert_eq!(restored.indicator_features(), [1, 2]);
    assert_eq!(restored.transform(&q)?, array![[2., 4., 0., 1.]]);
    for (key, value) in [
        ("width", json!(4)),
        ("columns", json!([2])),
        ("error_on_new", json!(true)),
        ("marker", json!(-9.)),
    ] {
        let mut invalid = state.clone();
        invalid["indicator"][key] = value;
        assert!(from_value::<Imputation>(invalid).is_err(), "{key}");
    }
    Ok(())
}

#[test]
fn dense_imputers_restore_finite_markers_even_without_flags() -> Result {
    let x = array![[1., -9.], [2., 3.], [3., 7.]];
    let q = array![[3., -9.], [-9., -9.]];
    for add_indicator in [false, true] {
        let donors = KNNImputer {
            add_indicator,
            ..KNNImputer::new(1)
        }
        .fit_with_marker(&x, -9.)?;
        let mut state = to_value(&donors)?;
        assert_eq!(state["marker"], json!(-9.));
        let loaded: NeighborImputation = from_value(state.clone())?;
        assert_eq!(loaded.missing_value(), -9.);
        assert_eq!(loaded.transform(&q)?, donors.transform(&q)?);
        state["train"][1] = json!(null);
        assert!(from_value::<NeighborImputation>(state).is_err());

        let chain = IterativeImputer {
            add_indicator,
            max_iter: 2,
            ..Default::default()
        }
        .fit_with_marker(&x, -9.)?;
        let mut state = to_value(&chain)?;
        let loaded: ChainedImputation = from_value(state.clone())?;
        assert_eq!(loaded.missing_value(), -9.);
        assert_eq!(loaded.transform(&q)?, chain.transform(&q)?);
        if add_indicator {
            state["indicators"]["marker"] = json!(0.);
            assert!(from_value::<ChainedImputation>(state).is_err());
        }
    }
    Ok(())
}

#[test]
fn reload_donors_in_logical_order_with_ties_and_no_overlap() -> Result {
    // Fortran layout: a raw memory dump would interleave the donors' features.
    let x = array![[0., 2., 9.], [1., 5., 12.], [NA, NA, NA]].reversed_axes();
    let mut state = to_value(KNNImputer::new(1).fit_owned(x)?)?;
    assert!(state.get("marker").is_none());
    let model: NeighborImputation = from_value(state.clone())?;
    assert!(model.missing_value().is_nan());
    let held = array![[1., NA, 7.], [NA, NA, NA]];
    let z = model.transform(&held)?;
    assert_eq!(z.row(0), array![1., 1.]);
    assert!((z[[1, 1]] - 6.).abs() < 1e-14);
    state["config"]["n_neighbors"] = json!(0);
    assert!(from_value::<NeighborImputation>(state.clone()).is_err());
    state["config"]["n_neighbors"] = json!(1);
    state["shape"] = json!([4, 3]);
    assert!(from_value::<NeighborImputation>(state).is_err());
    Ok(())
}

#[test]
fn a_retained_empty_feature_keeps_its_initial_fill_on_reload() -> Result {
    let x = array![[1., NA, 5.], [2., NA, 5.], [3., NA, 7.], [4., NA, NA]];
    let q = array![[1., NA, NA], [2., 12., 5.]];
    for strategy in [
        Strategy::MostFrequent,
        Strategy::Constant(0.),
        Strategy::Constant(1.5),
    ] {
        let cfg = IterativeImputer {
            initial_strategy: strategy,
            keep_empty_features: true,
            add_indicator: true,
            max_iter: 2,
            ..Default::default()
        };
        let model = cfg.fit(&x)?;
        let mut saved = to_value(&model)?;
        let restored: ChainedImputation = from_value(saved.clone())?;
        let predicted = restored.transform(&q)?;
        assert_eq!(predicted, model.transform(&q)?);
        assert_eq!(predicted[[1, 1]], 12.);
        if let Strategy::Constant(1.5) = strategy {
            assert_eq!(predicted[[0, 1]], 1.5);
            assert_eq!(saved["empty_fill"], json!(1.5));
            let mut old = saved.clone();
            old.as_object_mut().unwrap().remove("empty_fill");
            assert!(from_value::<ChainedImputation>(old).is_err());
            let mut bad = saved.clone();
            bad["initial"]["statistics"][0] = json!(4.);
            assert!(from_value::<ChainedImputation>(bad).is_err());
        } else {
            assert_eq!(predicted[[0, 1]], 0.);
            assert!(saved.get("empty_fill").is_none());
        }
        saved["empty_fill"] = json!(-8.);
        assert!(from_value::<ChainedImputation>(saved).is_err());
    }
    Ok(())
}

#[test]
fn check_every_step_on_the_retained_axis() -> Result {
    let x = array![
        [0., NA, 1., 2.],
        [1., NA, 4., NA],
        [3., NA, NA, 5.],
        [2., NA, 2., 3.]
    ];
    let fit = IterativeImputer {
        max_iter: 2,
        tol: 0.,
        order: ImputationOrder::LeftToRight,
        add_indicator: true,
        ..Default::default()
    }
    .fit(&x)?;
    let state = to_value(&fit)?;
    let resumed: ChainedImputation = from_value(state.clone())?;
    assert!(state["initial"].get("marker").is_none());
    assert!(resumed.missing_value().is_nan());
    assert_eq!(resumed.retained_features(), &[0, 2, 3]);
    assert_eq!(resumed.transform(&x)?, fit.transform(&x)?);
    for (path, value) in [
        ("/empty", json!([false])),
        ("/indicators/width", json!(3)),
        ("/indicators/columns", json!([2, 3])),
        ("/n_iter", json!(4)),
        ("/sequence/0/feature", json!(3)),
        ("/sequence/4/feature", json!(0)),
        ("/sequence/0/predictors", json!([1, 1])),
        ("/sequence/0/predictors", json!([0, 2])),
        ("/sequence/0/predictors", json!([1, 3])),
        ("/sequence/0/model/coef", to_value(array![1.])?),
        ("/sequence", json!([])),
    ] {
        let mut invalid = state.clone();
        *invalid.pointer_mut(path).unwrap() = value;
        assert!(from_value::<ChainedImputation>(invalid).is_err(), "{path}");
    }
    let mut invalid = state.clone();
    invalid["initial"]["indicator"] = state["indicators"].clone();
    assert!(from_value::<ChainedImputation>(invalid).is_err());
    let mut invalid = state.clone();
    invalid["indicators"]["marker"] = json!(-9.);
    assert!(from_value::<ChainedImputation>(invalid).is_err());
    let mut invalid = state.clone();
    invalid["initial"]["marker"] = json!(-9.);
    assert!(from_value::<ChainedImputation>(invalid).is_err());
    let mut invalid = state.clone();
    invalid.as_object_mut().unwrap().remove("max_value");
    assert!(from_value::<ChainedImputation>(invalid).is_err());
    let mut invalid = state;
    invalid["min_value"] = json!(2.);
    invalid["max_value"] = json!(1.);
    assert!(from_value::<ChainedImputation>(invalid).is_err());
    Ok(())
}

#[test]
fn no_steps_can_mean_zero_rounds_or_no_missing_targets() -> Result {
    for x in [array![[1., 2.]], array![[NA, NA]], array![[3., NA]]] {
        let model = IterativeImputer {
            add_indicator: true,
            skip_complete: true,
            ..Default::default()
        }
        .fit(&x)?;
        let restored: ChainedImputation = from_value(to_value(&model)?)?;
        assert!(restored.sequence().is_empty());
        assert_eq!(restored.n_iter, model.n_iter);
        assert_eq!(restored.transform(&x)?, model.transform(&x)?);
    }
    Ok(())
}
