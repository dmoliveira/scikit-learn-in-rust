use sklearn_rust::{tree::*, *};

#[test]
fn cuts_compare_rounded_features_and_send_unseen_nans_by_active_row_count() -> Result<()> {
    // The last NaN has zero weight. Two active rows on the left beat
    // one on the right, although the right child has much more mass.
    let x = array![[0.], [2.], [0.], [f64::NAN]];
    let y = array![0., 1., 0., 9.];
    let cfg = DecisionTreeRegressor::new();
    let fit = cfg.fit_with_sample_weight(&x, &y, &array![1., 100., 1., 0.])?;
    let halfway = 1. + 2_f64.powi(-24);
    let q = array![
        [1.],
        [1_f64.next_up()],
        [halfway],
        [halfway.next_up()],
        [f64::NAN]
    ];
    assert_eq!(fit.apply(&q)?, array![1, 1, 1, 2, 1]);
    assert_eq!(fit.predict(&q)?, array![0., 0., 0., 1., 0.]);
    let tie = cfg.fit_with_sample_weight(&x, &y, &array![100., 1., 0., 0.])?;
    assert_eq!(tie.apply(&array![[f64::NAN]])?, array![2]);
    for bad in [f64::INFINITY, f64::NEG_INFINITY, f64::MAX] {
        assert!(fit.apply(&array![[bad]]).is_err());
        assert!(cfg.fit(&array![[bad]], &array![1.]).is_err());
    }
    Ok(())
}

#[test]
fn a_missing_only_cut_keeps_every_finite_query_on_the_left() -> Result<()> {
    let x = array![[3.], [f64::NAN], [3.], [f64::NAN]];
    let y = array![0, 1, 0, 1];
    let max = f32::MAX as f64;
    let q = array![[-max], [-0.], [0.], [max], [f64::NAN]];
    for model in [
        DecisionTreeClassifier::new().fit(&x, &y)?,
        ExtraTreeClassifier::new().fit(&x, &y)?,
    ] {
        assert!(matches!(
            model.nodes()[0],
            Node::Split {
                threshold: f64::INFINITY,
                missing_left: false,
                ..
            }
        ));
        assert_eq!(model.apply(&q)?, array![1, 1, 1, 1, 2]);
        assert_eq!(model.predict(&q)?, array![0, 0, 0, 0, 1]);
    }
    Ok(())
}

// Parse the preorder stream without following the stored right links.
// Repartition fresh row lists and reconstruct every leaf from its active
// rows. The expected router also handles the inactive rows as queries.
fn audit_layout(
    tree: &Tree,
    x: &Matrix,
    w: &Vector,
    targets: Option<&Vector>,
    minimum: usize,
) -> Result<()> {
    struct Audit<'a> {
        nodes: &'a [Node],
        x: &'a Matrix,
        w: &'a Vector,
        targets: Option<&'a Vector>,
        minimum: usize,
        ids: Labels,
        leaves: usize,
        depth: usize,
    }
    impl Audit<'_> {
        fn visit(&mut self, id: usize, depth: usize, rows: Vec<usize>) -> usize {
            let active = |i: &usize| self.w[*i] > 0.;
            match &self.nodes[id] {
                Node::Leaf(values) => {
                    self.leaves += 1;
                    self.depth = self.depth.max(depth);
                    let mass = rows.iter().map(|&i| self.w[i]).sum::<f64>();
                    assert!(mass > 0.);
                    if let Some(y) = self.targets {
                        assert_eq!(values.len(), 1);
                        let sum = rows.iter().map(|&i| self.w[i] * y[i]).sum::<f64>();
                        assert!((values[0] - sum / mass).abs() < 1e-13);
                    } else {
                        // Each original index is its own class. This
                        // exposes the entire weighted membership vector.
                        assert_eq!(values.len(), self.x.nrows());
                        for (i, &prob) in values.iter().enumerate() {
                            let expected = if rows.contains(&i) {
                                self.w[i] / mass
                            } else {
                                0.
                            };
                            assert_eq!(prob, expected);
                        }
                    }
                    for i in rows {
                        assert_eq!(self.ids[i], usize::MAX);
                        self.ids[i] = id;
                    }
                    id + 1
                }
                &Node::Split {
                    feature,
                    threshold,
                    missing_left,
                    right,
                } => {
                    let value = |i| self.x[[i, feature]] as f32;
                    let missing = rows.iter().any(|&i| self.w[i] > 0. && value(i).is_nan());
                    let (lo, hi): (Vec<_>, Vec<_>) = rows.into_iter().partition(|&i| {
                        if value(i).is_nan() {
                            missing_left
                        } else {
                            f64::from(value(i)) <= threshold
                        }
                    });
                    let a = lo.iter().copied().filter(active).count();
                    let b = hi.iter().copied().filter(active).count();
                    assert!(a >= self.minimum && b >= self.minimum);
                    if !missing {
                        assert_eq!(missing_left, a > b);
                    }
                    let next = self.visit(id + 1, depth + 1, lo);
                    assert_eq!(right, next);
                    self.visit(next, depth + 1, hi)
                }
            }
        }
    }
    let mut audit = Audit {
        nodes: tree.nodes(),
        x,
        w,
        targets,
        minimum,
        ids: Labels::from_elem(x.nrows(), usize::MAX),
        leaves: 0,
        depth: 0,
    };
    assert_eq!(
        audit.visit(0, 0, (0..x.nrows()).collect()),
        tree.nodes().len()
    );
    assert_eq!(audit.depth, tree.depth());
    assert_eq!(audit.leaves, tree.n_leaves());
    let n = w.iter().filter(|&&v| v > 0.).count();
    assert!(tree.n_leaves() <= (n / minimum).max(1));
    assert!(tree.depth() < tree.n_leaves());
    assert_eq!(tree.apply(x)?, audit.ids);
    Ok(())
}

#[test]
fn preorder_links_and_weighted_membership_match_all_four_tree_routers() -> Result<()> {
    let labels = array![7, 11, 21, 101, 222];
    let targets = array![3., -4., 7., -13., 16.];
    let values = [-1., 0., 2., f64::NAN];
    for code in 0..4_usize.pow(5) {
        let x = Matrix::from_shape_fn((5, 1), |(i, _)| values[(code >> (2 * i)) & 3]);
        for w in [Vector::ones(5), array![0., 1., 2., 4., 8.]] {
            for minimum in [1, 2] {
                let options = TreeOptions {
                    min_samples_leaf: minimum,
                    random_state: code as u64,
                    ..Default::default()
                };
                let cart = DecisionTreeClassifier {
                    options,
                    ..Default::default()
                };
                let extra = ExtraTreeClassifier {
                    options,
                    ..Default::default()
                };
                for model in [
                    cart.fit_with_sample_weight(&x, &labels, &w)?,
                    extra.fit_with_sample_weight(&x, &labels, &w)?,
                ] {
                    audit_layout(&model, &x, &w, None, minimum)?;
                }
                for model in [
                    DecisionTreeRegressor { options }.fit_with_sample_weight(&x, &targets, &w)?,
                    ExtraTreeRegressor { options }.fit_with_sample_weight(&x, &targets, &w)?,
                ] {
                    audit_layout(&model, &x, &w, Some(&targets), minimum)?;
                }
            }
        }
    }
    Ok(())
}

#[test]
fn weighted_classifier_routes_missing_and_keeps_class_order() -> Result<()> {
    let x = array![[0.], [1.], [2.], [3.], [f64::NAN], [f64::NAN]];
    let y = array![10, 10, 90, 90, 10, 90];
    let w = array![1., 1., 1., 1., 3., 1.];
    let model = DecisionTreeClassifier::new()
        .with_max_depth(Some(1))
        .fit_with_sample_weight(&x, &y, &w)?;
    assert_eq!(model.classes(), &[10, 90]);
    assert_eq!(model.n_leaves(), 2);
    assert_eq!(model.depth(), 1);
    assert_eq!(model.apply(&x)?, array![1, 1, 2, 2, 1, 1]);
    assert_eq!(
        model.predict_proba(&array![[f64::NAN], [3.]])?,
        array![[5. / 6., 1. / 6.], [0., 1.]]
    );
    let fit = DecisionTreeClassifier::new().fit(&x, &array![0, 0, 0, 0, 1, 1])?;
    assert_eq!(fit.predict(&array![[100.], [f64::NAN]])?, array![0, 1]);
    Ok(())
}

#[test]
fn zero_gain_root_unlocks_xor_and_respects_leaf_limits() -> Result<()> {
    let x = array![[0., 0.], [0., 1.], [1., 0.], [1., 1.]];
    let y = array![40, 10, 10, 40];
    let cfg = DecisionTreeClassifier::new().with_criterion(ClassificationCriterion::Entropy);
    let model = cfg.fit(&x, &y)?;
    assert_eq!(model.predict(&x)?, y);
    assert_eq!(model.n_leaves(), 4);
    assert_eq!(model.feature_importances().sum(), 1.);
    assert_eq!(cfg.with_min_samples_leaf(2).fit(&x, &y)?.depth(), 1);
    assert_eq!(
        cfg.with_min_samples_leaf(usize::MAX)
            .fit(&x, &y)?
            .n_leaves(),
        1
    );
    assert_eq!(cfg.with_min_impurity_decrease(0.01).fit(&x, &y)?.depth(), 0);
    assert!(cfg.with_min_samples_split(1).fit(&x, &y).is_err());
    Ok(())
}

#[test]
fn large_offset_regression_and_reproducible_extra_trees() -> Result<()> {
    let x = array![[0.], [1.], [2.], [3.], [4.], [5.]];
    let y = array![0., 1., 0., 8., 9., 8.] + 1e12;
    let fit = DecisionTreeRegressor::new()
        .with_max_depth(Some(1))
        .fit(&x, &y)?;
    assert_eq!(
        fit.predict(&array![[2.5], [3.]])?,
        array![1e12 + 1. / 3., 1e12 + 8. + 1. / 3.]
    );
    let extra = ExtraTreeRegressor::new().with_random_state(10);
    assert_eq!(extra.fit(&x, &y)?.predict(&x)?, y);
    let cfg = ExtraTreeClassifier::new().with_random_state(55);
    let labels = array![0, 1, 0, 1, 0, 1];
    assert_eq!(
        cfg.fit(&x, &labels)?.apply(&x)?,
        cfg.fit(&x, &labels)?.apply(&x)?
    );
    assert!(
        extra
            .fit_with_sample_weight(&x, &y, &Vector::zeros(6))
            .is_err()
    );
    Ok(())
}
