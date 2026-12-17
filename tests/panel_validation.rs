use sklearn_rust::{
    Result,
    model_selection::{panel::*, time_series_split, walk_forward},
};

#[test]
fn pending_labels_and_simultaneous_queries_never_reach_training() -> Result<()> {
    let mut rows: Vec<_> = (0..12)
        .map(|i| PanelRow {
            id: 101 + 7 * i,
            group: i % 2,
            time: (i / 2) as i64,
            label_time: Some((i / 2) as i64 + 1),
        })
        .collect();
    rows[0].label_time = None;
    rows.swap(2, 8);
    let windows = [
        Window {
            start: 3,
            end: 5,
            groups: &[0],
        },
        Window {
            start: 4,
            end: 6,
            groups: &[0],
        },
    ];
    let returning = panel_folds(&rows, &windows, History::Returning)?;
    assert_eq!(returning[0].split.train, [1, 3, 8]);
    assert_eq!(returning[0].split.test, [2, 6]);
    assert!(
        returning[0]
            .excluded
            .contains(&(rows[4].id, Exclusion::UnresolvedAtCutoff))
    );
    let forecasts = out_of_fold(&rows, &windows, History::Unseen, |split| {
        assert!(split.train.iter().all(|&i| rows[i].group == 1));
        for &i in &split.train {
            for &j in &split.test {
                assert!(rows[i].label_time.unwrap() < rows[j].time);
            }
        }
        Ok(vec![split.train.len(); split.test.len()])
    })?;
    let repeated: Vec<_> = forecasts
        .iter()
        .filter(|p| p.row_id == rows[2].id)
        .map(|p| (p.fold, p.cutoff, p.prediction_time, p.value))
        .collect();
    assert_eq!(repeated, [(0, 3, 4, 2), (1, 4, 4, 3)]);
    assert!(out_of_fold::<usize>(&rows, &windows, History::Returning, |_| Ok(vec![])).is_err());
    rows[0].id = rows[1].id;
    assert!(panel_folds(&rows, &windows, History::Returning).is_err());
    Ok(())
}

#[test]
fn a_predeclared_cohort_includes_groups_silent_in_the_test_interval() -> Result<()> {
    let rows = [
        (2, i64::MIN, Some(i64::MIN)),
        (7, -3, None),
        (9, -2, Some(-1)),
        (2, -1, Some(0)),
        (7, 0, None),
        (2, 0, Some(0)),
        (9, 1, None),
    ];
    let mut rows: Vec<_> = rows
        .into_iter()
        .enumerate()
        .map(|(i, (group, time, label_time))| PanelRow {
            id: usize::MAX - i,
            group,
            time,
            label_time,
        })
        .collect();
    let window = Window {
        start: 0,
        end: 1,
        groups: &[7, 9],
    };
    let fold = &panel_folds(&rows, &[window], History::Unseen)?[0];
    assert_eq!(fold.split.train, [0]);
    assert_eq!(fold.split.test, [4]); // an unanswered query is still a prediction
    assert_eq!(
        fold.excluded,
        [
            (rows[1].id, Exclusion::ReservedGroup),
            (rows[2].id, Exclusion::ReservedGroup),
            (rows[3].id, Exclusion::UnresolvedAtCutoff),
            (rows[5].id, Exclusion::OutsideTestCohort),
            (rows[6].id, Exclusion::AfterWindow),
        ]
    );
    let empty = Window {
        groups: &[9],
        ..window
    };
    let mut fits = 0;
    let result = out_of_fold(&rows, &[window, empty], History::Returning, |split| {
        fits += 1;
        Ok(split.test.clone())
    });
    assert!(result.is_err());
    assert_eq!(fits, 0);
    rows[5].label_time = Some(-1);
    assert!(panel_folds(&rows, &[window], History::Returning).is_err());
    Ok(())
}

#[test]
fn concentrated_rare_class_cannot_be_split_in_half() -> Result<()> {
    let groups = [9, 9, 2, 2, 7, 7];
    let report = group_balance(&groups, &[0, 0, 0, 0, 99, 99], 2, 42)?;
    assert_eq!(report.infeasible, [99]);
    assert_eq!(report.counts[&0], [2, 4]);
    assert!(matches!(report.counts[&99], [0, 2] | [2, 2]));
    let possible = group_balance(&[9, 9, 7, 7], &[0, 1, 0, 1], 2, 42)?;
    assert!(possible.infeasible.is_empty());
    assert_eq!(possible.split.test.len(), 2);
    assert_eq!(possible.split.test[1], possible.split.test[0] + 1);
    Ok(())
}

#[test]
fn the_best_joint_assignment_can_miss_an_individually_feasible_class() -> Result<()> {
    // Every class appears twice, in two different groups. Splitting each
    // class in half would require coloring a triangle with two colors.
    let groups = [10, 10, 20, 20, 30, 30];
    let labels = [2, 3, 2, 7, 3, 7];
    for seed in 0..8 {
        let report = group_balance(&groups, &labels, 2, seed)?;
        assert_eq!(report.infeasible.len(), 1);
        assert_eq!(report.split.test.len(), 2);
        for i in report.split.train {
            assert!(report.split.test.iter().all(|&j| groups[i] != groups[j]));
        }
    }
    Ok(())
}

#[test]
fn whole_group_counts_reach_the_exhaustive_minimum_on_uneven_groups() -> Result<()> {
    let groups = [6, 3, 4, 6, 3, 0, 2, 2, 1, 1, 6, 5, 3, 0, 5, 2, 5];
    let y = [9, 8, 7, 9, 7, 8, 9, 9, 7, 9, 8, 7, 9, 8, 8, 8, 9];
    for parts in 2..=5 {
        // Enumerate on original group IDs; count directly from the rows.
        let best = (1..127)
            .map(|mask| {
                [7, 8, 9]
                    .into_iter()
                    .map(|label| {
                        let total = y.iter().filter(|&&a| a == label).count();
                        let test = (0..y.len())
                            .filter(|&i| y[i] == label && mask & (1 << groups[i]) != 0)
                            .count();
                        (test * parts).abs_diff(total)
                    })
                    .sum::<usize>()
            })
            .min()
            .unwrap();
        for seed in [0, 87, u32::MAX] {
            let report = group_balance(&groups, &y, parts, seed)?;
            let mut error = 0;
            for (&label, &[test, total]) in &report.counts {
                assert_eq!(
                    test,
                    report.split.test.iter().filter(|&&i| y[i] == label).count()
                );
                error += (test * parts).abs_diff(total);
            }
            assert_eq!(error, best);
        }
    }
    let many: Vec<_> = (0..17).collect();
    assert!(group_balance(&many, &many, 2, 0).is_err());
    Ok(())
}

#[test]
fn early_short_folds_are_not_complete_fixed_windows() -> Result<()> {
    assert!(time_series_split(&[0., 1., 1., 2.], 2, 0).is_err());
    let times: Vec<_> = (0..12).map(f64::from).collect();
    let windows: Vec<_> = walk_forward(&times, 5, 1, 2, 2)?
        .map(|w| (w.train, w.test))
        .collect();
    // TimeSeriesSplit(max_train_size=5, gap=1, test_size=2, n_splits=4)
    // additionally emits (0..3, 4..6), which lacks the requested five rows.
    assert_eq!(windows, [(0..5, 6..8), (2..7, 8..10), (4..9, 10..12)]);
    Ok(())
}
