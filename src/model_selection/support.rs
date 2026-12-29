//! Hold out one site, reserve whole items there and compare availability
//! masks on the same queries. Each mask exposes labels for selected classes
//! only. Never refit the global model on support, withheld or query rows.
//!
//! ```
//! use sklearn_rust::model_selection::{Split, support::{SupportPlan, SupportPool}};
//! let split = Split {train: vec![0,1], test: vec![2,3,4]};
//! let plan = SupportPlan::new(0, &split, &[1,1,2,2,2], &[4,5,6,6,7],
//!                             &[0,1,0,0,1], SupportPool::Items(&[6])).unwrap();
//! let hidden = plan.mask(&[]).unwrap();
//! let shown = plan.mask(&[0]).unwrap();
//! assert_eq!(hidden.withheld.rows, [2,3]);
//! assert_eq!(shown.support.rows, [2,3]);
//! assert_eq!(hidden.query.rows, [4]);
//! assert_eq!(hidden.query, shown.query);
//! ```
use super::{Split, validate_partitions};
use crate::{
    Result,
    binary_units::{common_unit, integer, mean},
    mt19937::Mt19937,
};
use num_bigint::BigInt;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, Copy)]
pub enum SupportPool<'a> {
    /// Distinct held-out item IDs. Every reading of an item follows it.
    Items(&'a [usize]),
    /// Uniform sample without replacement for each class in the data.
    /// A positive budget requires that class at the held-out site too.
    /// Use a distinct seed per site for independent selections.
    PerClass { items: usize, seed: u32 },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SupportError {
    pub split: usize,
    pub class: Option<usize>,
    pub reason: &'static str,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ClassCount {
    pub rows: usize,
    pub items: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Partition {
    pub rows: Vec<usize>,
    /// Includes zero counts for absent classes.
    pub counts: BTreeMap<usize, ClassCount>,
}

/// The outer training and evaluation rows are shared across masks.
#[derive(Debug)]
pub struct Episode<'a> {
    pub train: &'a Partition,
    pub query: &'a Partition,
    pub support: Partition,
    pub withheld: Partition,
}

#[derive(Debug)]
pub struct SupportPlan<'a> {
    split: usize,
    site: usize,
    items: &'a [usize],
    labels: &'a [usize],
    train: Partition,
    query: Partition,
    pool: Vec<usize>,
}

fn partition(
    rows: Vec<usize>,
    items: &[usize],
    labels: &[usize],
    classes: &BTreeSet<usize>,
) -> Partition {
    let mut seen = BTreeSet::new();
    let mut counts: BTreeMap<_, _> = classes
        .iter()
        .map(|&c| (c, ClassCount::default()))
        .collect();
    for &i in &rows {
        let count = counts.get_mut(&labels[i]).unwrap();
        count.rows += 1;
        count.items += usize::from(seen.insert(items[i]));
    }
    Partition { rows, counts }
}

impl<'a> SupportPlan<'a> {
    /// `outer` must cover every row exactly once, with one complete test
    /// site. Each stable item belongs to exactly one site and one class.
    /// Sampling starts from sorted item IDs, independent of input row order.
    pub fn new(
        split: usize,
        outer: &Split,
        sites: &[usize],
        items: &'a [usize],
        labels: &'a [usize],
        pool: SupportPool<'_>,
    ) -> std::result::Result<Self, SupportError> {
        let err = |class, reason| SupportError {
            split,
            class,
            reason,
        };
        let n = sites.len();
        if n != items.len() || n != labels.len() || outer.train.len() + outer.test.len() != n {
            return Err(err(None, "expected aligned rows and exact outer coverage"));
        }
        validate_partitions(n, std::slice::from_ref(outer)).map_err(|msg| err(None, msg))?;
        let site = sites[outer.test[0]];
        if outer.test.iter().any(|&i| sites[i] != site)
            || outer.train.iter().any(|&i| sites[i] == site)
        {
            return Err(err(None, "expected a single complete held-out site"));
        }
        let mut identity = BTreeMap::new();
        let mut local = BTreeMap::new();
        let classes: BTreeSet<_> = labels.iter().copied().collect();
        for i in 0..n {
            let key = (sites[i], labels[i]);
            if identity.insert(items[i], key).is_some_and(|old| old != key) {
                return Err(err(Some(labels[i]), "item reused across sites or classes"));
            }
            if sites[i] == site {
                local.insert(items[i], labels[i]);
            }
        }
        let mut selected = BTreeSet::new();
        match pool {
            SupportPool::Items(ids) => {
                for &id in ids {
                    if !local.contains_key(&id) || !selected.insert(id) {
                        return Err(err(None, "expected distinct local support item IDs"));
                    }
                }
            }
            SupportPool::PerClass { items, seed } => {
                let mut buckets: BTreeMap<_, Vec<_>> =
                    classes.iter().map(|&class| (class, Vec::new())).collect();
                for (id, class) in local {
                    buckets.get_mut(&class).unwrap().push(id);
                }
                let mut rng = Mt19937::new(seed);
                for (class, mut ids) in buckets {
                    if items > ids.len() {
                        return Err(err(
                            Some(class),
                            "too few items for the requested class budget",
                        ));
                    }
                    rng.shuffle(&mut ids);
                    selected.extend(&ids[..items]);
                }
            }
        }
        let (pool, query): (Vec<_>, Vec<_>) = (0..n)
            .filter(|&i| sites[i] == site)
            .partition(|&i| selected.contains(&items[i]));
        if query.is_empty() {
            return Err(err(None, "expected at least one query item"));
        }
        let train = (0..n).filter(|&i| sites[i] != site).collect();
        Ok(Self {
            split,
            site,
            items,
            labels,
            pool,
            train: partition(train, items, labels, &classes),
            query: partition(query, items, labels, &classes),
        })
    }

    pub fn site(&self) -> usize {
        self.site
    }

    /// Supply the class IDs whose reserved labels are available. Hiding a
    /// class only transfers its support readings to the withheld partition.
    pub fn mask(&self, exposed: &[usize]) -> std::result::Result<Episode<'_>, SupportError> {
        let classes: BTreeSet<_> = self.query.counts.keys().copied().collect();
        let mut visible = BTreeSet::new();
        for &class in exposed {
            if !classes.contains(&class) || !visible.insert(class) {
                return Err(SupportError {
                    split: self.split,
                    class: Some(class),
                    reason: "unknown or repeated class in mask",
                });
            }
        }
        let (shown, hidden) = self
            .pool
            .iter()
            .copied()
            .partition(|&i| visible.contains(&self.labels[i]));
        Ok(Episode {
            train: &self.train,
            query: &self.query,
            support: partition(shown, self.items, self.labels, &classes),
            withheld: partition(hidden, self.items, self.labels, &classes),
        })
    }
}

#[derive(Debug, PartialEq)]
pub struct PairedSites {
    pub eligible: usize,
    pub undefined: Vec<usize>,
    pub mean_difference: Option<f64>,
}

/// Supply `(site, first, second)` once per site for one mask comparison.
/// Give each paired site equal weight. Use `None` for an undefined metric,
/// for example AUC on a single-class query. Masks on the same site are
/// correlated; report a separate comparison for each pair of masks.
/// Accumulate the two scores in exact binary units before dividing by
/// the number of eligible sites. Site order cannot change the result.
pub fn paired_sites(scores: &[(usize, Option<f64>, Option<f64>)]) -> Result<PairedSites> {
    let invalid = "expected distinct sites and finite scores or None";
    let unit =
        common_unit(scores.iter().flat_map(|&(_, a, b)| a.into_iter().chain(b))).ok_or(invalid)?;
    let mut seen = BTreeSet::new();
    let mut undefined = Vec::new();
    let mut eligible = 0;
    let mut total = BigInt::default();
    for &(site, a, b) in scores {
        if !seen.insert(site) {
            return Err(invalid);
        }
        if let (Some(x), Some(y)) = (a, b) {
            eligible += 1;
            total += integer(x, unit);
            total -= integer(y, unit);
        } else {
            undefined.push(site);
        }
    }
    let mean_difference = (eligible > 0).then(|| mean(&total, unit, eligible));
    if mean_difference.is_some_and(|v| !v.is_finite()) {
        return Err("site difference overflow");
    }
    Ok(PairedSites {
        eligible,
        undefined,
        mean_difference,
    })
}
