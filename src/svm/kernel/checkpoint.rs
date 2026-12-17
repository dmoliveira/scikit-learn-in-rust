//! Save a single support expansion. Derive the lookup positions from
//! checked support indices rather than trusting a second set of offsets.
use super::{Basis, Kernel, OneClassSVMFit, SVRFit, SolverStatus, SupportModel, Vector, Vectors};
use serde::{Deserialize, Serialize, de::Error};

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct State<S, C, B> {
    shape: (usize, usize),
    kernel: Kernel,
    basis: B,
    support: S,
    dual_coef: C,
    intercept: f64,
    status: SolverStatus,
}

impl<'a> State<&'a [usize], &'a Vector, &'a Option<Basis>> {
    fn new(rows: usize, model: &'a SupportModel, vectors: &'a Vectors) -> Self {
        Self {
            shape: (rows, vectors.width),
            kernel: vectors.kernel,
            basis: &vectors.basis,
            support: &model.support,
            dual_coef: &model.dual_coef,
            intercept: model.intercept,
            status: model.status,
        }
    }
}

type Expansion = State<Vec<usize>, Vector, Option<Basis>>;

impl Expansion {
    fn restore(self, one_class: bool) -> crate::Result<(usize, SupportModel, Vectors)> {
        let State {
            shape: (training_rows, width),
            kernel,
            basis,
            support,
            dual_coef,
            intercept,
            status,
        } = self;
        let count = support.len();
        if training_rows == 0
            || width == 0
            || (one_class && count == 0)
            || count != dual_coef.len()
            || support.last().is_some_and(|&i| i >= training_rows)
            || support.windows(2).any(|ids| ids[0] >= ids[1])
            || dual_coef
                .iter()
                .any(|&c| !c.is_finite() || c == 0. || (one_class && c < 0.))
            || !intercept.is_finite()
            || !status.violation.is_finite()
            || status.violation < 0.
        {
            return Err("invalid kernel support or coefficients");
        }
        let positions = match (kernel, &basis) {
            (Kernel::Precomputed, None) if width == training_rows => support.clone(),
            (
                Kernel::Linear
                | Kernel::Rbf(_)
                | Kernel::Laplacian(_)
                | Kernel::Sigmoid { .. }
                | Kernel::Polynomial { .. },
                basis,
            ) => {
                match basis {
                    Some(b) if b.checked_shape(kernel)? == (count, width) => {}
                    // An epsilon tube can contain every target. In that
                    // case the predictor stores only its intercept.
                    None if count == 0 => kernel.validate_parameters()?,
                    _ => return Err("invalid kernel basis"),
                }
                (0..count).collect()
            }
            _ => return Err("invalid kernel basis"),
        };
        Ok((
            training_rows,
            SupportModel {
                support,
                dual_coef,
                intercept,
                nu_scale: None,
                status,
                positions,
            },
            Vectors {
                kernel,
                width,
                basis,
                count,
            },
        ))
    }
}

impl Serialize for OneClassSVMFit {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        State::new(self.training_rows, &self.model, &self.vectors).serialize(s)
    }
}

impl<'de> Deserialize<'de> for OneClassSVMFit {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let (training_rows, model, vectors) = Expansion::deserialize(d)?
            .restore(true)
            .map_err(D::Error::custom)?;
        Ok(Self {
            training_rows,
            model,
            vectors,
        })
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Tube<T> {
    epsilon: f64,
    expansion: T,
    #[serde(default, skip_serializing_if = "is_zero")]
    intercept_tail: f64,
}

fn is_zero(v: &f64) -> bool {
    *v == 0.
}

impl Serialize for SVRFit {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        Tube {
            epsilon: self.epsilon,
            expansion: State::new(self.training_rows, &self.model, &self.vectors),
            intercept_tail: self.intercept_tail,
        }
        .serialize(s)
    }
}

impl<'de> Deserialize<'de> for SVRFit {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let Tube {
            epsilon,
            expansion,
            intercept_tail,
        } = Tube::<Expansion>::deserialize(d)?;
        if !epsilon.is_finite() || epsilon < 0. {
            return Err(D::Error::custom("invalid regression epsilon"));
        }
        let (training_rows, model, vectors) = expansion.restore(false).map_err(D::Error::custom)?;
        if model.intercept + intercept_tail != model.intercept {
            return Err(D::Error::custom("invalid regression intercept remainder"));
        }
        Ok(Self {
            epsilon,
            training_rows,
            model,
            vectors,
            intercept_tail,
        })
    }
}
