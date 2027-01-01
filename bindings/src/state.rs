//! Pickle owns the Python attributes and object graph. Only the fitted Rust
//! value travels as versioned CBOR, with the same checks as native reloads.
//! For `deepcopy`, the bindings clone their owned Rust values directly.
//! Python's copy module memoizes each returned object, including shared steps.
use super::{
    BatchBayes, Bayes, Density, Linear, NormalEquations, Scale,
    adaboost::Ada,
    bagging::Bagging,
    boosting::Boost,
    centroid::Centroids,
    covariance::{Covariance, Moments},
    cross_decomposition::Paired,
    decomposition::Axes,
    dictionary::{MiniBatchSparseAxes, SparseAxes},
    discriminant::GaussianRule,
    distributions::Marginals,
    encoders::{LabelBin, LabelEnc, MultiLabelBin, OneHotEnc, OrdinalEnc},
    expansions::Poly,
    features::{DictVec, Tfidf, TfidfPostings, Vocabulary},
    forest::Grove,
    invalid,
    isolation::Isolation,
    isotonic::Isotonic,
    kernel_svc::KernelSvc,
    kernel_svr::KernelSvr,
    kernels::{DualRidge, FeatureMap, KernelAxes, Landmarks},
    latent::Latent,
    logistic::Logit,
    mlp::Mlp,
    naive_bayes::{Categories, Discrete},
    neighbors::{ClassMeans, Nca, NeighborIndex},
    nonnegative::Nonnegative,
    one_class::OneClass,
    ridge::{Margins, MultilabelMargins},
    robust::Responses,
    stochastic::Online,
    topics::Topics,
    transforms::{Chain, Impute, Indicator, NeighborFill, Scaler, Variance},
    tree::Branches,
    tree_embedding::TreeEmbedding,
};
use pyo3::{
    PyClass,
    prelude::*,
    types::{PyBytes, PyType},
};
use serde::{Serialize, de::DeserializeOwned};

const VERSION: u32 = 1;
pub(super) type Reduction<'py> = (
    Bound<'py, PyAny>,
    (u32, Bound<'py, PyType>, Bound<'py, PyBytes>),
);

pub(super) fn reduce<'py, T: PyClass + Serialize + Sync>(
    py: Python<'py>,
    model: &T,
) -> PyResult<Reduction<'py>> {
    let restore = py
        .import("sklearn_rust._native")?
        .getattr("_restore_fitted")?;
    let bytes = py.detach(|| {
        let mut bytes = Vec::new();
        ciborium::into_writer(model, &mut bytes)
            .map_err(|_| invalid("cannot save fitted model"))?;
        Ok::<_, PyErr>(bytes)
    })?;
    Ok((
        restore,
        (VERSION, py.get_type::<T>(), PyBytes::new(py, &bytes)),
    ))
}

fn decode<T: DeserializeOwned + Send>(py: Python<'_>, bytes: &[u8]) -> PyResult<T> {
    py.detach(|| {
        // Decode numerical arrays directly from the contiguous Python
        // buffer. Check consumption explicitly: one record per reducer.
        let mut reader = minicbor_serde::Deserializer::new(bytes);
        let value = T::deserialize(&mut reader).map_err(|_| invalid("invalid fitted model"))?;
        if reader.decoder().position() != bytes.len() {
            return Err(invalid("trailing data after fitted model"));
        }
        Ok(value)
    })
}

// Dispatch by type identity, without calling a training constructor or
// exposing a partially initialized native object to Python.
#[pyfunction]
pub(super) fn _restore_fitted<'py>(
    py: Python<'py>,
    version: u32,
    class: &Bound<'py, PyType>,
    data: &[u8],
) -> PyResult<Bound<'py, PyAny>> {
    if version != VERSION {
        return Err(invalid("unsupported fitted model version"));
    }
    macro_rules! models {
        ($($ty:ty),*) => {
            $(if class.is(py.get_type::<$ty>()) {
                return Ok(Bound::new(py, decode::<$ty>(py, data)?)?.into_any());
            })*
        };
    }
    models!(
        Scale,
        Scaler,
        Marginals,
        Impute,
        Indicator,
        NeighborFill,
        Chain,
        Variance,
        LabelEnc,
        LabelBin,
        MultiLabelBin,
        OneHotEnc,
        OrdinalEnc,
        DictVec,
        Vocabulary,
        Tfidf,
        TfidfPostings,
        Poly,
        NormalEquations,
        Linear,
        Responses,
        Margins,
        MultilabelMargins,
        Logit,
        Bayes,
        BatchBayes,
        Categories,
        Discrete,
        Online,
        Mlp,
        Centroids,
        ClassMeans,
        Density,
        Isolation,
        Nca,
        NeighborIndex,
        Axes,
        KernelAxes,
        SparseAxes,
        MiniBatchSparseAxes,
        Landmarks,
        FeatureMap,
        Latent,
        Paired,
        Nonnegative,
        OneClass,
        KernelSvc,
        KernelSvr,
        Topics,
        Branches,
        TreeEmbedding,
        DualRidge,
        Moments,
        Covariance,
        GaussianRule,
        Isotonic,
        Boost,
        Grove,
        Bagging,
        Ada
    );
    Err(invalid("unknown fitted model type"))
}
