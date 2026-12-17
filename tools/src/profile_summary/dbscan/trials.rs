//! Both radius studies measure fit only. The follow-up decides on the
//! unrounded lower endpoint for CSR on the boundary input.
use super::{
    Case, ENGINES, Orders,
    study::{Comparison, Table},
};
use anyhow::Result;
use serde::Deserialize;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Comparisons {
    old_dense_over_new_dense: Comparison,
    old_csr_over_new_csr: Comparison,
    new_dense_over_new_csr: Comparison,
    sklearn_csr_over_new_csr: Comparison,
}

impl Case {
    pub(super) fn summarize(
        &self,
        name: &str,
        orders: &Orders,
        times: &mut String,
        comparisons: &mut String,
    ) -> Result<f64> {
        let table = Table::collect(ENGINES, &self.trials, orders, |worker| worker)?;
        table.times(name, times)?;
        let mut compare = |a, b, ratio| table.compare(name, a, b, ratio, comparisons);
        compare(0, 1, &self.ratios.old_dense_over_new_dense)?;
        let csr_lower = compare(2, 3, &self.ratios.old_csr_over_new_csr)?.lower;
        compare(1, 3, &self.ratios.new_dense_over_new_csr)?;
        compare(4, 3, &self.ratios.sklearn_csr_over_new_csr)?;
        Ok(csr_lower)
    }
}
