# How much does a repeated recording count?

Common spatial patterns find directions whose variance differs between
two classes of multichannel signals. Each trial is a matrix with time
samples along rows and channels along columns. Center each channel
within the trial, compute its population covariance, and optionally
divide by the trace. The time axes can have different lengths.

Suppose group 1 supplies a trial in the `(1, 1)` direction for class 4.
Group 2 supplies two trials in the `(1, −1)` direction for that class.
Both groups supply only the second direction for class 9. All trial
covariances have unit trace:

| Class | Group 1 | Group 2 |
|---|---|---|
| 4 | `U` | `V, V` |
| 9 | `V` | `V` |

Equal trial weights give \(A=(U+2V)/3\). Equal group weights give
\(A=(U+V)/2\). In both cases \(B=V\). A group with no trials in a class
does not contribute to that class. Duplicating all trials from a given
group in each class leaves the equal-group estimate unchanged apart from
roundoff. Duplicating only one of its distinct trials can change its mean.

For the smaller class label solve \(Aw=\lambda(A+B)w\) using symmetric
whitening. The second eigenvalue is \(2/5\) with trial weights or
\(1/3\) with group weights. Rows of `filters()` are the directions:
\(W(A+B)W^\mathsf{T}=I\) and \(WAW^\mathsf{T}=\operatorname{diag}(\lambda)\).

```rust
use sklearn_rust::{
    array,
    decomposition::{CommonSpatialPatterns, CspWeighting},
};

fn main() -> sklearn_rust::Result<()> {
    let u = array![[1., 1.], [-1., -1.]];
    let v = array![[1., -1.], [-1., 1.]];
    let trials = [u, v.clone(), v.clone(), v.clone(), v];
    let labels = array![4, 4, 4, 9, 9];
    let groups = [1, 2, 2, 1, 2];
    let config = CommonSpatialPatterns {
        weighting: CspWeighting::Groups,
        ..Default::default()
    };
    let fit = config.fit(&trials, &labels, Some(&groups))?;
    assert_eq!(fit.classes(), [4, 9]);
    assert!((fit.eigenvalues()[1] - 1. / 3.).abs() < 1e-12);
    let support = fit.group_support().unwrap();
    assert_eq!(support.groups_per_class, [2, 2]);
    assert_eq!(support.shared_groups, 2);
    assert_eq!(support.shared_trials_per_class, [3, 2]);
    let probe = array![[1., 0.], [-1., 0.], [0., 1.], [0., -1.]];
    let features = fit.transform(&[probe])?;
    assert!(features[[0, 0]].abs() < 1e-12);
    assert!((features[[0, 1]] - (1_f64 / 3.).ln()).abs() < 1e-12);
    Ok(())
}
```

Equal group weights in each class do not make those groups the same.
`group_support()` distinguishes no shared groups from a trial-weighted fit,
which has no report. Use `groups_per_class` and `shared_groups` to inspect a
training fold. If the question is about the shared population, select the
groups observed in both classes within that training fold and refit for a
sensitivity analysis. Groups present in just one class still contribute under
the original group-weighted objective.

An eigenvalue close to one favors the smaller label, and one close to
zero favors the larger label. Use `CspOrder::Alternating` to retain both
extremes when selecting only a few components. The model orients each
filter by its largest loading, but equal eigenvalues identify a subspace:
individual directions within it need not be unique.

`selection_boundaries()` reports each cut between retained and discarded
eigenvalues in descending spectral order. With both extremes retained
this can give two cuts; with all channels retained there are none. In the
[#1002 example](https://github.com/dmoliveira/scikit-learn-in-rust/issues/1002),
the leading eigenvalue stays near 0.500000001, with a gap of about \(2\times10^{-9}\).
Perturbing the class covariances switches the leading direction and
changes the power on the same query from 0.99 to 0.01. A small gap flags
sensitivity to training covariances. It does not set a universal cutoff or
measure held-out performance. Choose any gap policy within training folds.

The optional `shrinkage` mixes each class covariance with its own
trace divided by the channel count, times the identity. For example,
10% shrinkage gives \(10/11\) and \(10/29\) above. Fitting rejects a
combined covariance whose smallest eigenvalue is at most \(10^{-12}\)
times its largest. A constant channel can be removed or regularized.
An entirely constant trial has zero trace and cannot be used.

`transform` uses only the fitted filters and the query trial's covariance.
It applies the same centering and trace policy, but no shrinkage. The
output is the natural log of each variance, with `power_floor` as a lower
bound. A direction with zero variance therefore gives `ln(power_floor)`.
With trace normalization off, the trial covariance and its trace must
fit in `f64`. `fit_covariances` and `transform_covariances` accept the
same information when covariances were computed separately.

Use one channel order for every trial. Split by the independent unit
before estimating filters; if a person's trials must travel together,
keep the full person in one fold. Group weighting changes the training
population, and does not substitute for group-aware validation.
