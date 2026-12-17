//! One-neighbor prediction before and after a reversal in the relationship.
use sklearn_rust::{
    Axis, Labels, Matrix, Result,
    metrics::accuracy_score,
    model_selection::{Split, panel::*, stratified_k_fold},
    neighbors::KNeighborsClassifier,
};

fn main() -> Result<()> {
    let rows: Vec<_> = (0..72)
        .map(|i| {
            let time = (i / 6) as i64;
            PanelRow {
                id: 100 + i,
                group: i % 6,
                time,
                label_time: Some(time + 1),
            }
        })
        .collect();
    let x = Matrix::from_shape_fn((rows.len(), 2), |(i, j)| {
        if j == 0 {
            100. * rows[i].group as f64
        } else {
            rows[i].time as f64
        }
    });
    let y = Labels::from_iter(rows.iter().map(|row| {
        if row.group == 5 {
            2
        } else {
            (row.group % 2) ^ usize::from(row.time >= 6)
        }
    }));
    let predict = |split: &Split| -> Result<_> {
        let model = KNeighborsClassifier::new().with_n_neighbors(1).fit(
            &x.select(Axis(0), &split.train),
            &y.select(Axis(0), &split.train),
        )?;
        let queries = x.select(Axis(0), &split.test);
        // The neighbor index is relative to this fit's training matrix.
        let sources: Vec<_> = model
            .kneighbors(&queries)?
            .iter()
            .map(|neighbors| split.train[neighbors[0].0])
            .collect();
        let guesses = model.predict(&queries)?;
        assert_eq!(guesses, y.select(Axis(0), &sources));
        Ok((guesses, sources))
    };
    let mut random = Labels::zeros(rows.len());
    let mut source = vec![0; rows.len()];
    for split in stratified_k_fold(&y, 3, 42)? {
        let (guesses, sources) = predict(&split)?;
        for (j, &i) in split.test.iter().enumerate() {
            random[i] = guesses[j];
            source[i] = sources[j];
        }
    }
    // Compare on precisely the same future rows, including the rare class.
    let windows = [Window {
        start: 6,
        end: 12,
        groups: &[0, 1, 2, 5],
    }];
    let returning = &panel_folds(&rows, &windows, History::Returning)?[0];
    let unseen = &panel_folds(&rows, &windows, History::Unseen)?[0];
    let test = &returning.split.test;
    assert_eq!(*test, unseen.split.test);
    let actual = y.select(Axis(0), test);
    let late = |i: usize, cutoff| rows[source[i]].label_time.is_none_or(|t| t >= cutoff);
    println!(
        "Random accuracy={:.3}; neighbor labels unavailable at fit cutoff={}, at query time={}",
        accuracy_score(&actual, &random.select(Axis(0), test))?,
        test.iter().filter(|&&i| late(i, returning.cutoff)).count(),
        test.iter().filter(|&&i| late(i, rows[i].time)).count()
    );
    for (mode, fold) in [(History::Returning, returning), (History::Unseen, unseen)] {
        let (guessed, sources) = predict(&fold.split)?;
        assert!(sources.iter().all(|&i| {
            rows[i].label_time.is_some_and(|t| t < fold.cutoff)
                && (mode == History::Returning || !windows[0].groups.contains(&rows[i].group))
        }));
        println!(
            "{mode:?} train={} test={} excluded={} accuracy={:.3}",
            fold.split.train.len(),
            test.len(),
            fold.excluded.len(),
            accuracy_score(&actual, &guessed)?
        );
    }
    let development = &returning.split.train;
    let dev_groups: Vec<_> = development.iter().map(|&i| rows[i].group).collect();
    let dev_labels: Vec<_> = development.iter().map(|&i| y[i]).collect();
    let balance = group_balance(&dev_groups, &dev_labels, 2, 42)?;
    println!(
        "Development test/total: {:?}; cannot exactly halve: {:?}",
        balance.counts, balance.infeasible
    );
    Ok(())
}
