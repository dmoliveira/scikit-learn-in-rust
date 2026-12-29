//! Save the eigensystem once. Both the forward coefficients and the
//! inverse training coordinates follow from the same ordered axes.
use super::{
    Basis, CsrMatrix, Kernel, KernelFit, KernelProjection, Matrix, Vector, coefficients, linear,
};
use serde::{Deserialize, Deserializer, Serialize, Serializer, de::Error};

pub(super) fn inverse<S: Serializer>(model: &Option<KernelFit>, s: S) -> Result<S::Ok, S::Error> {
    #[derive(Serialize)]
    struct Dual<'a>(#[serde(with = "crate::matrix_state::layout")] &'a Matrix);
    model.as_ref().map(|fit| Dual(&fit.dual_coef)).serialize(s)
}

impl<'de> Deserialize<'de> for KernelProjection {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        struct Dual(#[serde(with = "crate::matrix_state::layout")] Matrix);
        #[derive(Deserialize)]
        #[serde(rename = "KernelProjection", deny_unknown_fields)]
        struct State {
            eigenvalues: Vector,
            #[serde(with = "crate::matrix_state::layout")]
            eigenvectors: Matrix,
            kernel: Kernel,
            basis: Basis,
            offset: Vector,
            inverse: Option<Dual>,
            #[serde(default)]
            origin: Option<CsrMatrix>,
        }
        let State {
            eigenvalues,
            eigenvectors,
            kernel,
            basis,
            offset,
            inverse,
            origin,
        } = State::deserialize(d)?;
        let (n, p) = basis.checked_shape(kernel).map_err(D::Error::custom)?;
        let k = eigenvalues.len();
        // A constant training kernel can retain no axes after zero removal.
        if k > n
            || eigenvectors.dim() != (n, k)
            || offset.len() != k
            || origin
                .as_ref()
                .is_some_and(|a| kernel != Kernel::Linear || a.shape() != (1, p))
            || !eigenvalues.iter().rev().is_sorted()
            || eigenvalues.iter().any(|&v| !v.is_finite() || v < 0.)
            || eigenvectors.iter().chain(&offset).any(|v| !v.is_finite())
            || eigenvalues
                .iter()
                .zip(&offset)
                .any(|(&v, &b)| v == 0. && b != 0.)
        {
            return Err(D::Error::custom("invalid kernel principal axes"));
        }
        let inverse = if let Some(Dual(dual)) = inverse {
            if !matches!(basis, Basis::Dense(_)) || dual.dim() != (n, p) || k == 0 {
                return Err(D::Error::custom("invalid kernel inverse dimensions"));
            }
            let z = &eigenvectors * &eigenvalues.mapv(f64::sqrt);
            Some(KernelFit::from_parts(dual, kernel, Basis::Dense(z)).map_err(D::Error::custom)?)
        } else {
            None
        };
        let coef = coefficients(&eigenvectors, &eigenvalues);
        if coef.iter().any(|v| !v.is_finite()) {
            return Err(D::Error::custom("kernel projection coefficient overflow"));
        }
        let raw_offset =
            linear::raw_offset(&origin, &basis, &coef, &offset).map_err(D::Error::custom)?;
        Ok(Self {
            eigenvalues,
            eigenvectors,
            kernel,
            basis,
            coef,
            offset,
            inverse,
            origin,
            raw_offset,
        })
    }
}
