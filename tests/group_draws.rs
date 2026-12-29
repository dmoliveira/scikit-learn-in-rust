use sklearn_rust::{
    Result, array,
    metrics::{PairedAucBootstrap, PairedAveragePrecisionBootstrap, group_bootstrap_draws},
};

#[test]
fn replay_joint_rankings_including_undefined_attempts() -> Result<()> {
    let groups = [8, 8, 3, 9, 3, 8];
    let y = array![0, 1, 0, 1, 0, 1];
    let a = array![1., 1., 1., 4., 2., 0.];
    let b = array![1., 4., 4., 0., 0., 4.];
    let auc = PairedAucBootstrap::new(&y, &a, &b, &groups)?;
    let ap = PairedAveragePrecisionBootstrap::new(&y, &a, &b, &groups)?;
    let reverse_auc = PairedAucBootstrap::new(&y, &b, &a, &groups)?;
    let reverse_ap = PairedAveragePrecisionBootstrap::new(&y, &b, &a, &groups)?;
    assert_eq!(auc.groups(), ap.groups());
    assert_eq!(auc.groups(), [3, 8, 9]);

    let draws = || group_bootstrap_draws(auc.groups(), 50, 42, |c| c.to_vec());
    let counts: Vec<_> = draws()?.collect();
    assert!(draws()?.eq(counts.iter().cloned()));
    // RandomState(42).randint(3, size=(50, 3)), then bincount each row.
    assert_eq!(
        &counts[..6],
        &[
            [1, 0, 2],
            [2, 0, 1],
            [0, 1, 2],
            [0, 0, 3],
            [1, 1, 1],
            [1, 2, 0]
        ]
    );
    let r = auc.sample(50, 42)?;
    let s = ap.sample(50, 42)?;
    assert_eq!(auc.resample(&counts)?, r);
    assert_eq!(ap.resample(&counts)?, s);
    assert_eq!((r.wins, r.valid, s.wins, s.valid), (21, 46, 25, 48));
    let (mut both, mut no_auc, mut no_ap) = (0, vec![], vec![]);
    let joint = group_bootstrap_draws(auc.groups(), 50, 42, |c| {
        let u = auc.difference(c)?;
        let v = ap.difference(c)?;
        assert_eq!(reverse_auc.difference(c)?, u.map(|d| -d));
        assert_eq!(reverse_ap.difference(c)?, v.map(|d| -d));
        Ok::<_, sklearn_rust::Error>((u, v))
    })?;
    assert_eq!(joint.len(), 50);
    for (i, result) in joint.enumerate() {
        let (u, v) = result?;
        if u.is_none() {
            no_auc.push(i);
        }
        if v.is_none() {
            no_ap.push(i);
        }
        if let (Some(first), Some(second)) = (u, v) {
            both += usize::from(first > 0. && second > 0.);
        }
    }
    assert_eq!(no_auc, [3, 8, 9, 30]);
    assert_eq!(no_ap, [8, 30]);
    assert_eq!(both, 16);
    Ok(())
}

#[test]
fn validate_sorted_keys_and_visit_only_the_requested_prefix() -> Result<()> {
    for (keys, attempts) in [(&[][..], 1), (&[8, 3], 1), (&[3, 3], 2), (&[9], 0)] {
        assert!(group_bootstrap_draws(keys, attempts, 0, |_| panic!()).is_err());
    }
    let mut visited = 0;
    let draws = group_bootstrap_draws(&[usize::MAX], 1_000_000, u32::MAX, |counts| {
        visited += 1;
        assert_eq!(counts, [1]);
        visited
    })?;
    assert_eq!(draws.take(3).collect::<Vec<_>>(), [1, 2, 3]);
    assert_eq!(visited, 3);
    Ok(())
}
