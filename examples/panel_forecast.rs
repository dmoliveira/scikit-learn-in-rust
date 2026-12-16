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
    let predict = |split: &Split| {
        KNeighborsClassifier::new()
            .with_n_neighbors(1)
            .fit(
                &x.select(Axis(0), &split.train),
                &y.select(Axis(0), &split.train),
            )?
            .predict(&x.select(Axis(0), &split.test))
    };
    let mut random = Labels::zeros(rows.len());
    for split in stratified_k_fold(&y, 3, 42)? {
        for (&i, p) in split.test.iter().zip(predict(&split)?) {
            random[i] = p;
        }
    }
    // Compare on precisely the same future rows, including the rare class.
    let windows = [Window {
        start: 6,
        end: 12,
        groups: &[0, 1, 2, 5],
    }];
    for mode in [History::Returning, History::Unseen] {
        let fold = &panel_folds(&rows, &windows, mode)?[0];
        let test = &fold.split.test;
        let actual = y.select(Axis(0), test);
        let guessed = predict(&fold.split)?;
        let random_accuracy = accuracy_score(&actual, &random.select(Axis(0), test))?;
        println!(
            "{mode:?} train={} test={} excluded={} accuracy={:.3}; random={random_accuracy:.3}",
            fold.split.train.len(),
            test.len(),
            fold.excluded.len(),
            accuracy_score(&actual, &guessed)?
        );
    }
    let dev_groups: Vec<_> = rows[..30].iter().map(|r| r.group).collect();
    let balance = group_balance(&dev_groups, &y.as_slice().unwrap()[..30], 2, 42)?;
    println!(
        "Development test/total: {:?}; cannot exactly halve: {:?}",
        balance.counts, balance.infeasible
    );
    Ok(())
}
