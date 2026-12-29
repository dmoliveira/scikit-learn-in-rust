use sklearn_rust::model_selection::{
    Split, group_k_fold,
    support::{SupportPlan, SupportPool, paired_sites},
};
use std::collections::BTreeSet;

#[test]
fn twelve_matched_episodes() {
    let sites: Vec<_> = (0..24).map(|i| i / 8).collect();
    let items: Vec<_> = (0..24)
        .map(|i| 6 * sites[i] + [0, 0, 1, 2, 3, 3, 4, 5][i % 8])
        .collect();
    let labels: Vec<_> = (0..24).map(|i| i % 8 / 4).collect();
    let mut seen = BTreeSet::new();
    for (index, fold) in group_k_fold(&sites, 3, 71).unwrap().iter().enumerate() {
        let site = sites[fold.test[0]];
        let pool = [6 * site + 1, 6 * site + 4];
        let plan = SupportPlan::new(
            index,
            fold,
            &sites,
            &items,
            &labels,
            SupportPool::Items(&pool),
        )
        .unwrap();
        assert_eq!(plan.site(), site);
        assert!(seen.insert(site));
        for mask in [&[][..], &[0], &[1], &[0, 1]] {
            let episode = plan.mask(mask).unwrap();
            assert_eq!(episode.train.rows.len(), 16);
            assert_eq!(
                episode.query.rows.iter().map(|i| i % 8).collect::<Vec<_>>(),
                [0, 1, 3, 4, 5, 7]
            );
            for class in 0..2 {
                let c = episode.query.counts[&class];
                assert_eq!((c.rows, c.items), (3, 2));
                assert_eq!(
                    episode.support.counts[&class].rows,
                    usize::from(mask.contains(&class))
                );
            }
            let mut all = Vec::new();
            let mut assigned = BTreeSet::new();
            for set in [
                episode.train,
                episode.query,
                &episode.support,
                &episode.withheld,
            ] {
                assert!(set.rows.is_sorted());
                all.extend_from_slice(&set.rows);
                for item in set.rows.iter().map(|&i| items[i]).collect::<BTreeSet<_>>() {
                    assert!(assigned.insert(item));
                }
            }
            all.sort_unstable();
            assert!(all.into_iter().eq(0..24));
        }
    }
    assert_eq!(seen.len(), 3);
}

#[test]
fn stable_keys_and_split_errors() {
    let sites = [0, 0, 1, 1, 1, 1];
    let items = [0, 1, 2, 3, 4, 5];
    let labels = [0, 1, 1, 1, 0, 0];
    let fold = Split {
        train: vec![0, 1],
        test: vec![2, 3, 4, 5],
    };
    let pool = SupportPool::PerClass { items: 1, seed: 17 };
    let sample = |order: [usize; 6]| {
        let ids = order.map(|i| items[i]);
        let y = order.map(|i| labels[i]);
        let plan = SupportPlan::new(5, &fold, &sites, &ids, &y, pool).unwrap();
        assert_eq!(plan.mask(&[8]).unwrap_err().class, Some(8));
        assert_eq!(plan.mask(&[0, 0]).unwrap_err().class, Some(0));
        plan.mask(&[0, 1])
            .unwrap()
            .support
            .rows
            .iter()
            .map(|&i| ids[i])
            .collect::<BTreeSet<_>>()
    };
    assert_eq!(sample(items), sample([1, 0, 5, 4, 3, 2]));
    assert_eq!(sample(items), sample(items));
    let bad = SupportPlan::new(
        5,
        &fold,
        &sites,
        &items,
        &labels,
        SupportPool::PerClass { items: 3, seed: 17 },
    )
    .unwrap_err();
    assert_eq!((bad.split, bad.class), (5, Some(0)));
    for ids in [&[2, 3, 4, 5][..], &[4, 4], &[0]] {
        assert!(
            SupportPlan::new(5, &fold, &sites, &items, &labels, SupportPool::Items(ids)).is_err()
        );
    }
    for ids in [&items[..5], &[0, 1, 0, 3, 4, 5], &[0, 1, 2, 3, 3, 5]] {
        assert!(SupportPlan::new(5, &fold, &sites, ids, &labels, pool).is_err());
    }
    let none =
        SupportPlan::new(5, &fold, &sites, &items, &labels, SupportPool::Items(&[])).unwrap();
    assert_eq!(none.mask(&[]).unwrap().query.rows.len(), 4);
    let missing = [0, 1, 1, 1, 1, 1];
    let err = SupportPlan::new(5, &fold, &sites, &items, &missing, pool).unwrap_err();
    assert_eq!((err.split, err.class), (5, Some(0)));
    let zero = SupportPlan::new(
        5,
        &fold,
        &sites,
        &items,
        &missing,
        SupportPool::PerClass { items: 0, seed: 17 },
    )
    .unwrap();
    assert_eq!(zero.mask(&[0, 1]).unwrap().query.counts[&0].items, 0);
    let bad = Split {
        train: vec![0, 1],
        test: vec![1, 2, 3, 4],
    };
    assert!(SupportPlan::new(5, &bad, &sites, &items, &labels, pool).is_err());
}

#[test]
fn seeded_budgets_count_items_and_keep_all_their_readings_together() {
    let sites = [0, 0, 1, 1, 1, 1, 1, 1, 1, 1];
    let ids = [30, 31, 80, 81, 90, 91, 80, 81, 90, 91];
    let y = [5, 8, 5, 5, 8, 8, 5, 5, 8, 8];
    let outer = Split {
        train: vec![1, 0],
        test: (2..10).rev().collect(),
    };
    for seed in 0..16 {
        let plan = SupportPlan::new(
            7,
            &outer,
            &sites,
            &ids,
            &y,
            SupportPool::PerClass { items: 1, seed },
        )
        .unwrap();
        let both = plan.mask(&[5, 8]).unwrap();
        let some = plan.mask(&[8]).unwrap();
        assert_eq!(some.train.rows, [0, 1]);
        assert_eq!(some.query, both.query);
        assert_eq!(some.withheld.counts[&5].items, 1);
        assert_eq!(some.support.counts[&8].items, 1);
        assert_eq!(some.query.rows.len(), 4);
        for pair in [&some.support.rows, &some.withheld.rows] {
            assert_eq!(pair.len(), 2);
            assert_eq!(ids[pair[0]], ids[pair[1]]);
            assert!(some.query.rows.iter().all(|&i| ids[i] != ids[pair[0]]));
        }
    }
}

#[test]
fn paired_site_mean_retains_small_contrasts_in_any_order() {
    let a = (10, Some(1e16), Some(0.));
    let b = (20, Some(1.), Some(0.));
    let c = (30, Some(0.), Some(1e16));
    for rows in [
        [a, b, c],
        [a, c, b],
        [b, a, c],
        [b, c, a],
        [c, a, b],
        [c, b, a],
    ] {
        for swap in [false, true] {
            let mut scores = rows
                .map(|(i, x, y)| if swap { (i, y, x) } else { (i, x, y) })
                .to_vec();
            let expected = Some(if swap { -1. / 3. } else { 1. / 3. });
            assert_eq!(paired_sites(&scores).unwrap().mean_difference, expected);
            scores.insert(1, (40, None, Some(8.)));
            scores.push((50, Some(7.), None));
            let result = paired_sites(&scores).unwrap();
            assert_eq!(result.mean_difference, expected);
            assert_eq!(result.eligible, 3);
            assert_eq!(result.undefined, [40, 50]);
        }
    }
    // The low part can be lost within one pair, before summing differences.
    let result = paired_sites(&[(0, Some(1e20), Some(1.)), (1, Some(0.), Some(1e20))]).unwrap();
    assert_eq!(result.mean_difference, Some(-0.5));
    assert!(paired_sites(&[(1, Some(f64::MAX), Some(-f64::MAX))]).is_err());
    assert!(paired_sites(&[(1, Some(f64::INFINITY), None)]).is_err());
}

#[test]
fn one_paired_difference_per_eligible_site() {
    let result = paired_sites(&[
        (8, Some(0.75), Some(0.5)),
        (4, None, Some(0.)),
        (2, Some(0.5), Some(0.625)),
    ])
    .unwrap();
    assert_eq!(result.eligible, 2);
    assert_eq!(result.undefined, [4]);
    assert_eq!(result.mean_difference, Some(0.0625));
    assert!(paired_sites(&[(8, None, None), (8, None, None)]).is_err());
    assert!(paired_sites(&[(8, None, Some(f64::NAN))]).is_err());
    assert_eq!(
        paired_sites(&[(8, None, None)]).unwrap().mean_difference,
        None
    );
}
