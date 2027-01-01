use sklearn_rust::{
    Result,
    model_selection::{
        Direction, ScoredCandidate, SelectionBlock, SelectionMode, SelectionReport, group_k_fold,
        selection_optimism,
    },
};

fn score(id: usize, score: f64) -> ScoredCandidate {
    ScoredCandidate {
        id,
        score,
        control: false,
    }
}

fn control(id: usize, value: f64) -> ScoredCandidate {
    ScoredCandidate {
        control: true,
        ..score(id, value)
    }
}

fn compare(
    dev: &[ScoredCandidate],
    hold: &[ScoredCandidate],
    direction: Direction,
    mode: SelectionMode,
) -> Result<SelectionReport> {
    selection_optimism(
        SelectionBlock {
            scores: dev,
            groups: &[1, 1, 2],
        },
        SelectionBlock {
            scores: hold,
            groups: &[3, 4],
        },
        0,
        direction,
        mode,
    )
}

#[test]
fn confirmation_cannot_change_the_development_choice() -> Result<()> {
    let dev = [score(0, 5.), score(9, 3.), score(1, 4.), control(2, 2.)];
    let mut hold = [score(1, 1.), score(9, 7.), score(0, 6.)];
    let mode = SelectionMode::Production;
    let report = compare(&dev, &hold, Direction::Minimize, mode)?;
    assert_eq!(
        report,
        SelectionReport {
            selected_id: 9,
            development_gain: 2.,
            confirmation_gain: -1.,
            selection_gap: 3.,
            best_control_gain: Some(3.),
            control_beat_selected: true,
        }
    );
    let negate = |s: ScoredCandidate| ScoredCandidate {
        score: -s.score,
        ..s
    };
    assert_eq!(
        compare(
            &dev.map(negate),
            &hold.map(negate),
            Direction::Maximize,
            mode
        )?,
        report
    );
    hold[0].score = -1000.;
    hold[1].score = 500.;
    let changed = compare(&dev, &hold, Direction::Minimize, mode)?;
    assert_eq!(changed.selected_id, 9);
    assert_eq!(changed.confirmation_gain, -494.);
    let tied = [dev[0], dev[1], score(1, 3.), control(2, 3.)];
    let first = compare(&tied, &hold, Direction::Minimize, mode)?;
    assert_eq!(first.selected_id, 9);
    assert!(!first.control_beat_selected);
    Ok(())
}

#[test]
fn simulation_requires_explicit_opt_in() -> Result<()> {
    let dev = [score(0, 0.25), control(2, 0.2), control(1, 0.2)];
    let hold = [dev[0], control(2, 0.3)];
    assert!(compare(&dev, &hold, Direction::Minimize, SelectionMode::Production).is_err());
    let report = compare(
        &dev,
        &hold,
        Direction::Minimize,
        SelectionMode::ControlsOnly,
    )?;
    assert_eq!(report.selected_id, 2);
    assert!(report.development_gain > 0. && report.confirmation_gain < 0.);
    Ok(())
}

#[test]
fn rejects_ambiguous_scores_and_missing_ids() {
    let pair = [score(0, 1.), score(1, 2.)];
    let run = |a: &[ScoredCandidate], b: &[ScoredCandidate]| {
        compare(a, b, Direction::Maximize, SelectionMode::Production)
    };
    for invalid in [
        vec![pair[1]],
        vec![pair[0]],
        vec![pair[0], pair[1], pair[1]],
        vec![pair[0], control(1, 2.)],
        vec![pair[0], score(1, f64::NAN)],
        vec![score(0, f64::INFINITY), pair[1]],
        vec![score(0, -f64::MAX), score(1, f64::MAX)],
    ] {
        assert!(run(&invalid, &pair).is_err());
        assert!(run(&pair, &invalid).is_err());
    }
}

#[test]
fn repeated_subjects_stay_together() -> Result<()> {
    let ids = [1, 3, 2, 3, 1, 8, 8];
    let scores = &[score(0, 1.), score(1, 2.)];
    for split in group_k_fold(&ids, 3, 42)? {
        let groups = |rows: &[usize]| rows.iter().map(|&i| ids[i]).collect::<Vec<_>>();
        let train = groups(&split.train);
        let mut test = groups(&split.test);
        let run = |groups: &[usize]| {
            selection_optimism(
                SelectionBlock {
                    scores,
                    groups: &train,
                },
                SelectionBlock { scores, groups },
                0,
                Direction::Maximize,
                SelectionMode::Production,
            )
        };
        assert_eq!(run(&test)?.best_control_gain, None);
        test.push(train[0]);
        assert!(run(&test).is_err());
        assert!(run(&[]).is_err());
    }
    Ok(())
}
