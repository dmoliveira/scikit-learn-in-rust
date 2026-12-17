//! Save support expansions. Derive the lookup positions from
//! checked support indices rather than trusting a second set of offsets.
use super::{
    Basis, Kernel, OneClassSVMFit, SVCFit, SVRFit, SolverStatus, SupportModel, Vector, Vectors,
};
use serde::{Deserialize, Serialize, de::Error};
use std::collections::HashMap;

impl SupportModel {
    fn validate(&self, training_rows: usize) -> crate::Result<()> {
        if self.support.len() != self.dual_coef.len()
            || self.support.last().is_some_and(|&i| i >= training_rows)
            || self.support.windows(2).any(|ids| ids[0] >= ids[1])
            || self.dual_coef.iter().any(|&c| !c.is_finite() || c == 0.)
            || !self.intercept.is_finite()
            || !self.status.violation.is_finite()
            || self.status.violation < 0.
        {
            return Err("invalid kernel support or coefficients");
        }
        Ok(())
    }
}

impl Vectors {
    fn restore(
        (training_rows, width): (usize, usize),
        kernel: Kernel,
        basis: Option<Basis>,
        models: &mut [SupportModel],
    ) -> crate::Result<Self> {
        if training_rows == 0 || width == 0 {
            return Err("invalid training shape");
        }
        for model in models.iter() {
            model.validate(training_rows)?;
        }
        let count = Self::index(kernel, models).len();
        match (kernel, &basis) {
            (Kernel::Precomputed, None) if width == training_rows => {}
            (
                Kernel::Linear
                | Kernel::Rbf(_)
                | Kernel::Laplacian(_)
                | Kernel::Sigmoid { .. }
                | Kernel::Polynomial { .. },
                basis,
            ) => match basis {
                Some(b) if b.checked_shape(kernel)? == (count, width) => {}
                // A constant regressor or zero-update classifier needs no basis.
                None if count == 0 => kernel.validate_parameters()?,
                _ => return Err("invalid kernel basis"),
            },
            _ => return Err("invalid kernel basis"),
        }
        Ok(Self {
            kernel,
            width,
            basis,
            count,
        })
    }
}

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
        if one_class && (support.is_empty() || dual_coef.iter().any(|&c| c < 0.)) {
            return Err("invalid kernel support or coefficients");
        }
        let mut model = SupportModel {
            support,
            dual_coef,
            intercept,
            nu_scale: None,
            status,
            positions: Vec::new(),
        };
        let vectors = Vectors::restore(
            (training_rows, width),
            kernel,
            basis,
            std::slice::from_mut(&mut model),
        )?;
        Ok((training_rows, model, vectors))
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Classifier<C, M, B> {
    shape: (usize, usize),
    kernel: Kernel,
    basis: B,
    classes: C,
    models: M,
    reference_votes: bool,
}

impl Serialize for SVCFit {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        Classifier {
            shape: self.shape_fit(),
            kernel: self.vectors.kernel,
            basis: &self.vectors.basis,
            classes: &self.classes,
            models: &self.models,
            reference_votes: self.reference_votes,
        }
        .serialize(s)
    }
}

impl<'de> Deserialize<'de> for SVCFit {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let Classifier {
            shape,
            kernel,
            basis,
            classes,
            mut models,
            reference_votes,
        } = Classifier::<Vec<usize>, Vec<SupportModel>, Option<Basis>>::deserialize(d)?;
        let k = classes.len();
        if k < 2
            || k > shape.0
            || classes.windows(2).any(|c| c[0] >= c[1])
            || k.checked_mul(k - 1).map(|n| n / 2) != Some(models.len())
        {
            return Err(D::Error::custom("invalid class order or pair count"));
        }
        let vectors =
            Vectors::restore(shape, kernel, basis, &mut models).map_err(D::Error::custom)?;
        // In every native pair negative coefficients belong to the
        // first class. A shared support must always name the same class.
        let mut owners = HashMap::new();
        let nu = models[0].nu_scale.is_some();
        let pairs = (0..k).flat_map(|a| (a + 1..k).map(move |b| (a, b)));
        for (model, (a, b)) in models.iter().zip(pairs) {
            if model.nu_scale.is_some() != nu
                || model
                    .nu_scale
                    .is_some_and(|s| reference_votes || !s.is_finite() || s <= 0.)
            {
                return Err(D::Error::custom("invalid classifier scale"));
            }
            for (&id, &c) in model.support.iter().zip(&model.dual_coef) {
                let class = if c < 0. { a } else { b };
                if owners.insert(id, class).is_some_and(|prior| prior != class) {
                    return Err(D::Error::custom("inconsistent support class"));
                }
            }
        }
        Ok(Self {
            classes,
            models,
            vectors,
            training_rows: shape.0,
            reference_votes,
        })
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
}

impl Serialize for SVRFit {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        Tube {
            epsilon: self.epsilon,
            expansion: State::new(self.training_rows, &self.model, &self.vectors),
        }
        .serialize(s)
    }
}

impl<'de> Deserialize<'de> for SVRFit {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let Tube { epsilon, expansion } = Tube::<Expansion>::deserialize(d)?;
        if !epsilon.is_finite() || epsilon < 0. {
            return Err(D::Error::custom("invalid regression epsilon"));
        }
        let (training_rows, model, vectors) = expansion.restore(false).map_err(D::Error::custom)?;
        Ok(Self {
            epsilon,
            training_rows,
            model,
            vectors,
        })
    }
}
