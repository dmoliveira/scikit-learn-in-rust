use super::{
    Classes, X,
    features::{Input, output},
    invalid, state,
};
use num_bigint::{BigInt, Sign};
use num_traits::{FromPrimitive, ToPrimitive};
use numpy::{IntoPyArray, PyArray1, PyArray2, ToPyArray};
use pyo3::{
    exceptions::PyValueError,
    prelude::*,
    types::{PyBool, PyBytes, PyFloat, PyInt, PyList, PyString},
};
use sklearn_rust::{
    Array2, Matrix,
    preprocessing::{
        CategoryOptions, DecodedCategory, DropCategory, LabelBinarizer, LabelEncoder, MinFrequency,
        OneHotEncoder, OrdinalEncoder, UnknownCategory,
    },
};
use std::cmp::Ordering;

mod multilabel;
mod ordinal;
pub use multilabel::MultiLabelBin;

// MultiLabelBinarizer uses this same scalar order inside tuple labels.
// Keep the variants stable for vocabularies saved before tuples were allowed.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
enum CatVal {
    Bool(bool),
    Int(i64),
    // Values above i64::MAX only. Keep common signed categories compact
    // and avoid rounding adjacent unsigned IDs through an f64.
    Upper(#[serde(deserialize_with = "upper_id")] u64),
    // Keep the common cell size unchanged. Only out-of-range Python
    // integers take the arbitrary-precision path.
    Wide(#[serde(deserialize_with = "wide_id")] Box<BigInt>),
    Float(#[serde(deserialize_with = "ordered_float")] f64),
    Bytes(Vec<u8>),
    Text(String),
    Null,
    Nan,
}

fn upper_id<'de, D: serde::Deserializer<'de>>(d: D) -> Result<u64, D::Error> {
    let id = <u64 as serde::Deserialize>::deserialize(d)?;
    if id <= i64::MAX as u64 {
        return Err(serde::de::Error::custom(
            "expected an unsigned-only category",
        ));
    }
    Ok(id)
}

fn wide_id<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Box<BigInt>, D::Error> {
    let id: Box<BigInt> = serde::Deserialize::deserialize(d)?;
    if id.to_i64().is_some() || id.to_u64().is_some() {
        return Err(serde::de::Error::custom(
            "expected a category outside the 64-bit ranges",
        ));
    }
    Ok(id)
}

fn ordered_float<'de, D: serde::Deserializer<'de>>(d: D) -> Result<f64, D::Error> {
    let value = <f64 as serde::Deserialize>::deserialize(d)?;
    if value.is_nan() {
        return Err(serde::de::Error::custom(
            "expected the dedicated NaN category",
        ));
    }
    Ok(value)
}

impl PartialEq for CatVal {
    fn eq(&self, other: &Self) -> bool {
        self.partial_cmp(other) == Some(Ordering::Equal)
    }
}

fn cmp_int_float(a: i128, b: f64) -> Option<Ordering> {
    if b.is_nan() {
        return None;
    }
    // Truncating casts saturate at i128 bounds, both strictly outside
    // the union of i64 and u64. Only an equal integer part needs a tie check.
    let trunc = b as i128;
    match a.cmp(&trunc) {
        Ordering::Equal => {
            let frac = b.fract();
            if frac > 0.0 {
                Some(Ordering::Less)
            } else if frac < 0.0 {
                Some(Ordering::Greater)
            } else {
                Some(Ordering::Equal)
            }
        }
        ord => Some(ord),
    }
}

fn cmp_wide_float(a: &BigInt, b: f64) -> Option<Ordering> {
    // Any fractional f64 has magnitude below 2^53. Truncation cannot
    // change its order relative to an integer outside both 64-bit ranges.
    if b.is_infinite() {
        return 0_f64.partial_cmp(&b);
    }
    Some(a.cmp(&BigInt::from_f64(b)?))
}

impl PartialOrd for CatVal {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        match (self, other) {
            // Python bools compare like 0 and 1, but must round-trip as bools.
            (CatVal::Bool(a), CatVal::Bool(b)) => Some(a.cmp(b)),
            (CatVal::Bool(a), b) => CatVal::Int(i64::from(*a)).partial_cmp(b),
            (a, CatVal::Bool(b)) => a.partial_cmp(&CatVal::Int(i64::from(*b))),
            (CatVal::Int(a), CatVal::Int(b)) => Some(a.cmp(b)),
            (CatVal::Upper(a), CatVal::Upper(b)) => Some(a.cmp(b)),
            (CatVal::Int(_), CatVal::Upper(_)) => Some(Ordering::Less),
            (CatVal::Upper(_), CatVal::Int(_)) => Some(Ordering::Greater),
            (CatVal::Wide(a), CatVal::Wide(b)) => Some(a.cmp(b)),
            (CatVal::Wide(a), CatVal::Int(_) | CatVal::Upper(_)) => {
                Some(a.sign().cmp(&Sign::NoSign))
            }
            (CatVal::Int(_) | CatVal::Upper(_), CatVal::Wide(b)) => {
                Some(Sign::NoSign.cmp(&b.sign()))
            }
            (CatVal::Wide(a), CatVal::Float(b)) => cmp_wide_float(a, *b),
            (CatVal::Float(a), CatVal::Wide(b)) => cmp_wide_float(b, *a).map(Ordering::reverse),
            (CatVal::Float(a), CatVal::Float(b)) => a.partial_cmp(b),
            (CatVal::Int(a), CatVal::Float(b)) => cmp_int_float((*a).into(), *b),
            (CatVal::Upper(a), CatVal::Float(b)) => cmp_int_float((*a).into(), *b),
            (CatVal::Float(a), CatVal::Int(b)) => {
                cmp_int_float((*b).into(), *a).map(Ordering::reverse)
            }
            (CatVal::Float(a), CatVal::Upper(b)) => {
                cmp_int_float((*b).into(), *a).map(Ordering::reverse)
            }
            (CatVal::Bytes(a), CatVal::Bytes(b)) => Some(a.cmp(b)),
            (CatVal::Text(a), CatVal::Text(b)) => Some(a.cmp(b)),
            (CatVal::Null, CatVal::Null) | (CatVal::Nan, CatVal::Nan) => Some(Ordering::Equal),
            (CatVal::Null, CatVal::Nan) => Some(Ordering::Less),
            (CatVal::Nan, CatVal::Null) => Some(Ordering::Greater),
            (CatVal::Null | CatVal::Nan, _) => Some(Ordering::Greater),
            (_, CatVal::Null | CatVal::Nan) => Some(Ordering::Less),
            (CatVal::Text(_), _) => Some(Ordering::Greater),
            (_, CatVal::Text(_)) => Some(Ordering::Less),
            (CatVal::Bytes(_), _) => Some(Ordering::Greater),
            (_, CatVal::Bytes(_)) => Some(Ordering::Less),
        }
    }
}

fn cat_to_py<'py>(py: Python<'py>, v: &CatVal) -> PyResult<Bound<'py, PyAny>> {
    match v {
        CatVal::Bool(b) => Ok(PyBool::new(py, *b).to_owned().into_any()),
        CatVal::Int(i) => Ok(i.into_pyobject(py)?.into_any()),
        CatVal::Upper(i) => Ok(i.into_pyobject(py)?.into_any()),
        CatVal::Wide(i) => Ok(i.as_ref().into_pyobject(py)?.into_any()),
        CatVal::Float(f) => Ok(f.into_pyobject(py)?.into_any()),
        CatVal::Bytes(b) => Ok(PyBytes::new(py, b).into_any()),
        CatVal::Text(s) => Ok(s.into_pyobject(py)?.into_any()),
        CatVal::Null => Ok(py.None().into_bound(py)),
        CatVal::Nan => Ok(f64::NAN.into_pyobject(py)?.into_any()),
    }
}

fn cats_to_py<'py>(py: Python<'py>, vals: &[CatVal]) -> PyResult<Bound<'py, PyList>> {
    let list = PyList::empty(py);
    for v in vals {
        list.append(cat_to_py(py, v)?)?;
    }
    Ok(list)
}

fn extract_cat(obj: &Bound<'_, PyAny>) -> PyResult<CatVal> {
    if obj.is_none() {
        Ok(CatVal::Null)
    } else if obj.is_instance_of::<PyString>() {
        Ok(CatVal::Text(obj.extract::<String>()?))
    } else if obj.is_instance_of::<PyInt>() {
        if obj.is_instance_of::<PyBool>() {
            return obj.extract::<bool>().map(CatVal::Bool);
        }
        obj.extract::<i64>()
            .map(CatVal::Int)
            .or_else(|_| obj.extract::<u64>().map(CatVal::Upper))
            .or_else(|_| obj.extract::<BigInt>().map(|i| CatVal::Wide(Box::new(i))))
    } else if obj.is_instance_of::<PyFloat>() {
        let f = obj.extract::<f64>()?;
        Ok(if f.is_nan() {
            CatVal::Nan
        } else {
            CatVal::Float(f)
        })
    } else if let Ok(bytes) = obj.cast::<PyBytes>() {
        Ok(CatVal::Bytes(bytes.as_bytes().to_vec()))
    } else if let Ok(b) = obj.extract::<bool>() {
        // A NumPy boolean scalar is not a PyBool, but PyO3 recognizes
        // it. Keep its type before trying the numeric conversions.
        Ok(CatVal::Bool(b))
    } else if let Ok(i) = obj.extract::<i64>() {
        Ok(CatVal::Int(i))
    } else if let Ok(i) = obj.extract::<u64>() {
        Ok(CatVal::Upper(i))
    } else if let Ok(f) = obj.extract::<f64>() {
        Ok(if f.is_nan() {
            CatVal::Nan
        } else {
            CatVal::Float(f)
        })
    } else {
        Ok(CatVal::Text(obj.str()?.extract::<String>()?))
    }
}

fn extract_seq(items: &Bound<'_, PyList>) -> PyResult<Vec<CatVal>> {
    items.iter().map(|item| extract_cat(&item)).collect()
}

// The input is column-major and ragged, unlike a training table. Keep
// the supplied order; the native encoder builds a separate search index.
fn declared_columns(items: &Bound<'_, PyList>) -> PyResult<Vec<Vec<CatVal>>> {
    items
        .iter()
        .map(|column| {
            let values = extract_seq(column.cast::<PyList>()?)?;
            check_nan_last(&values).map_err(invalid)?;
            // Object columns may mix numeric types, but the reference
            // rejects a mixture of numbers and strings in one vocabulary.
            let mut kinds = values.iter().filter_map(|v| match v {
                CatVal::Null | CatVal::Nan => None,
                CatVal::Text(_) => Some("text"),
                CatVal::Bytes(_) => Some("bytes"),
                _ => Some("number"),
            });
            if let Some(first) = kinds.next()
                && kinds.any(|kind| kind != first)
            {
                return Err(pyo3::exceptions::PyTypeError::new_err(
                    "Categories in a column must be uniformly strings or numbers",
                ));
            }
            Ok(values)
        })
        .collect()
}

fn check_nan_last(values: &[CatVal]) -> sklearn_rust::Result<()> {
    if let Some((_, prefix)) = values.split_last()
        && prefix.iter().any(|v| matches!(v, CatVal::Nan))
    {
        return Err("Nan should be the last element in user provided categories");
    }
    Ok(())
}

fn extract_table(items: &Bound<'_, PyAny>) -> PyResult<Array2<CatVal>> {
    let outer: Vec<Vec<Bound<'_, PyAny>>> = items.extract()?;
    if outer.is_empty() || outer[0].is_empty() {
        return Err(invalid("expected non-empty 2D table"));
    }
    let rows = outer.len();
    let cols = outer[0].len();
    if outer.iter().any(|r| r.len() != cols) {
        return Err(invalid("expected rectangular 2D table"));
    }
    let mut flat = Vec::with_capacity(rows * cols);
    for row in outer {
        for cell in row {
            flat.push(extract_cat(&cell)?);
        }
    }
    Array2::from_shape_vec((rows, cols), flat).map_err(|_| invalid("invalid table shape"))
}

// Counts must not pass through f64. In particular 1 and 1.0 are different
// constructor inputs (one occurrence vs. an invalid fraction).
type Frequency = (Option<usize>, Option<f64>, Option<usize>);

fn options<T>(
    categories: Option<Vec<Vec<T>>>,
    frequency: Option<Frequency>,
) -> PyResult<CategoryOptions<T>> {
    let (count, fraction, max_categories) = frequency.unwrap_or_default();
    let min_frequency = match (count, fraction) {
        (Some(_), Some(_)) => return Err(invalid("expected a count or a fraction")),
        (Some(n), _) => Some(MinFrequency::Count(n)),
        (_, Some(v)) => Some(MinFrequency::Fraction(v)),
        _ => None,
    };
    Ok(CategoryOptions {
        categories,
        min_frequency,
        max_categories,
    })
}

fn positions(py: Python<'_>, columns: Vec<Vec<usize>>) -> Vec<Option<Bound<'_, PyArray1<usize>>>> {
    columns
        .into_iter()
        .map(|c| (!c.is_empty()).then(|| c.into_pyarray(py)))
        .collect()
}

fn decoded_to_py<'py, T>(
    py: Python<'py>,
    arr: &Array2<DecodedCategory<&T>>,
    convert: impl Fn(&T) -> PyResult<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyList>> {
    let outer = PyList::empty(py);
    let pooled = PyString::new(py, "infrequent_sklearn");
    for values in arr.rows() {
        let row = PyList::empty(py);
        for value in values {
            match value {
                DecodedCategory::Value(v) => row.append(convert(v)?)?,
                DecodedCategory::Infrequent => row.append(&pooled)?,
                DecodedCategory::Unknown => row.append(py.None())?,
            }
        }
        outer.append(row)?;
    }
    Ok(outer)
}

#[pyclass(frozen, module = "sklearn_rust._native")]
#[derive(serde::Serialize, serde::Deserialize)]
pub struct LabelEnc(LabelEncoder<CatVal>);

impl LabelEnc {
    fn encode<'py>(
        &self,
        py: Python<'py>,
        vals: &[CatVal],
    ) -> PyResult<Bound<'py, PyArray1<usize>>> {
        let codes = py.detach(|| self.0.transform(vals)).map_err(invalid)?;
        Ok(codes.into_pyarray(py))
    }
}

#[pymethods]
impl LabelEnc {
    fn __deepcopy__(&self, py: Python<'_>, _memo: &Bound<'_, PyAny>) -> Self {
        py.detach(|| Self(self.0.clone()))
    }

    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<state::Reduction<'py>> {
        state::reduce(py, self)
    }

    #[staticmethod]
    fn fit<'py>(
        py: Python<'py>,
        y: &Bound<'_, PyList>,
        transform: bool,
    ) -> PyResult<(Self, Option<Bound<'py, PyArray1<usize>>>)> {
        let vals = extract_seq(y)?;
        let model = Self(py.detach(|| LabelEncoder::fit(&vals)).map_err(invalid)?);
        let codes = transform.then(|| model.encode(py, &vals)).transpose()?;
        Ok((model, codes))
    }

    fn classes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        cats_to_py(py, self.0.classes())
    }

    fn transform<'py>(
        &self,
        py: Python<'py>,
        y: &Bound<'_, PyList>,
    ) -> PyResult<Bound<'py, PyArray1<usize>>> {
        self.encode(py, &extract_seq(y)?)
    }

    fn inverse<'py>(&self, py: Python<'py>, codes: Classes<'_>) -> PyResult<Bound<'py, PyList>> {
        let codes = codes.as_array().to_owned();
        let vals = py
            .detach(|| self.0.inverse_transform(&codes))
            .map_err(invalid)?;
        cats_to_py(py, &vals)
    }
}

#[pyclass(frozen, module = "sklearn_rust._native")]
#[derive(serde::Serialize, serde::Deserialize)]
pub struct LabelBin(LabelBinarizer<CatVal>);

impl LabelBin {
    fn encode<'py>(
        &self,
        py: Python<'py>,
        vals: &[CatVal],
        sparse: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        if vals.is_empty() {
            return Err(invalid("expected non-empty labels"));
        }
        if sparse {
            let z = py
                .detach(|| self.0.transform_sparse(vals))
                .map_err(invalid)?;
            return output(py, z, true);
        }
        let z = py.detach(|| self.0.transform(vals)).map_err(invalid)?;
        Ok(z.into_pyarray(py).into_any())
    }
}

#[pymethods]
impl LabelBin {
    fn __deepcopy__(&self, py: Python<'_>, _memo: &Bound<'_, PyAny>) -> Self {
        py.detach(|| Self(self.0.clone()))
    }

    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<state::Reduction<'py>> {
        state::reduce(py, self)
    }

    #[staticmethod]
    fn fit<'py>(
        py: Python<'py>,
        y: &Bound<'_, PyList>,
        neg_label: f64,
        pos_label: f64,
        sparse: Option<bool>,
    ) -> PyResult<(Self, Option<Bound<'py, PyAny>>)> {
        let vals = extract_seq(y)?;
        let model = Self(
            py.detach(|| LabelBinarizer::fit(&vals)?.with_labels(neg_label, pos_label))
                .map_err(invalid)?,
        );
        let z = sparse.map(|s| model.encode(py, &vals, s)).transpose()?;
        Ok((model, z))
    }

    fn classes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        cats_to_py(py, self.0.classes())
    }

    fn transform<'py>(
        &self,
        py: Python<'py>,
        y: &Bound<'_, PyList>,
        sparse: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        self.encode(py, &extract_seq(y)?, sparse)
    }

    fn inverse<'py>(
        &self,
        py: Python<'py>,
        y: &Input,
        threshold: Option<f64>,
    ) -> PyResult<Bound<'py, PyList>> {
        let vals = py
            .detach(|| match threshold {
                Some(t) => self.0.inverse_at(y.view(), t),
                None => self.0.inverse_transform(y.view()),
            })
            .map_err(invalid)?;
        cats_to_py(py, &vals)
    }
}

#[derive(Clone, serde::Serialize, serde::Deserialize)]
enum OrdinalModel {
    Numeric(#[serde(with = "ordinal")] OrdinalEncoder<f64>),
    Mixed(#[serde(with = "ordinal")] OrdinalEncoder<CatVal>),
    // A different tag lets old Mixed records retain strict order checks.
    Declared(
        #[serde(
            serialize_with = "ordinal::serialize",
            deserialize_with = "ordinal::declared"
        )]
        OrdinalEncoder<CatVal>,
    ),
}

#[pyclass(frozen, module = "sklearn_rust._native")]
#[derive(serde::Serialize, serde::Deserialize)]
pub struct OrdinalEnc(OrdinalModel);

fn numbers(x: X<'_>) -> PyResult<Matrix> {
    let table = x.as_array();
    if table.iter().any(|v| v.is_infinite()) {
        return Err(invalid("expected finite categories or NaN"));
    }
    Ok(table.to_owned())
}

// A numeric fit can still receive an object query. An integer not exactly
// representable in f64 cannot equal any learned key. Infinity is outside the
// fitted domain, so these values go through the regular unknown policy.
fn numeric_key(value: CatVal) -> f64 {
    match value {
        CatVal::Bool(b) => f64::from(b),
        CatVal::Float(f) => f,
        CatVal::Nan => f64::NAN,
        CatVal::Int(i) if cmp_int_float(i.into(), i as f64) == Some(Ordering::Equal) => i as f64,
        CatVal::Upper(i) if cmp_int_float(i.into(), i as f64) == Some(Ordering::Equal) => i as f64,
        CatVal::Wide(i) => i
            .to_f64()
            .filter(|&v| cmp_wide_float(&i, v) == Some(Ordering::Equal))
            .unwrap_or(f64::INFINITY),
        _ => f64::INFINITY,
    }
}

#[pymethods]
impl OrdinalEnc {
    fn __deepcopy__(&self, py: Python<'_>, _memo: &Bound<'_, PyAny>) -> Self {
        py.detach(|| Self(self.0.clone()))
    }

    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<state::Reduction<'py>> {
        state::reduce(py, self)
    }

    #[new]
    #[pyo3(signature = (x, unknown_value, encoded_missing_value, categories=None, frequency=None, feature_names=None))]
    fn new(
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
        unknown_value: Option<f64>,
        encoded_missing_value: f64,
        categories: Option<&Bound<'_, PyList>>,
        frequency: Option<Frequency>,
        feature_names: Option<&Bound<'_, PyList>>,
    ) -> PyResult<Self> {
        let model = if let Ok(array) = x.extract::<X<'_>>() {
            let table = numbers(array)?;
            let opts = options(
                categories.map(|cols| cols.extract()).transpose()?,
                frequency,
            )?;
            let m = ordinal::fit(
                py,
                &table,
                encoded_missing_value,
                unknown_value,
                opts,
                feature_names,
            )?;
            if m.has_custom_order() {
                return Err(invalid(
                    "Unsorted categories are not supported for numerical categories",
                ));
            }
            OrdinalModel::Numeric(m)
        } else {
            let table = extract_table(x)?;
            let opts = options(categories.map(declared_columns).transpose()?, frequency)?;
            let m = ordinal::fit(
                py,
                &table,
                encoded_missing_value,
                unknown_value,
                opts,
                feature_names,
            )?;
            if m.has_custom_order() {
                OrdinalModel::Declared(m)
            } else {
                OrdinalModel::Mixed(m)
            }
        };
        Ok(Self(model))
    }

    fn has_missing(&self) -> bool {
        match &self.0 {
            OrdinalModel::Numeric(m) => m.has_missing(),
            OrdinalModel::Mixed(m) | OrdinalModel::Declared(m) => m.has_missing(),
        }
    }

    fn has_unknown_code(&self) -> bool {
        match &self.0 {
            OrdinalModel::Numeric(m) => m.codes().0.is_some(),
            OrdinalModel::Mixed(m) | OrdinalModel::Declared(m) => m.codes().0.is_some(),
        }
    }

    fn code_domain(&self) -> (usize, Option<f64>, Option<f64>) {
        match &self.0 {
            OrdinalModel::Numeric(m) => m.code_domain(),
            OrdinalModel::Mixed(m) | OrdinalModel::Declared(m) => m.code_domain(),
        }
    }

    fn missing_indices(&self) -> Vec<usize> {
        match &self.0 {
            OrdinalModel::Numeric(m) => m.missing_features().map(|(j, _)| j).collect(),
            OrdinalModel::Mixed(m) | OrdinalModel::Declared(m) => {
                m.missing_features().map(|(j, _)| j).collect()
            }
        }
    }

    fn has_infrequent(&self) -> bool {
        match &self.0 {
            OrdinalModel::Numeric(m) => m.has_infrequent(),
            OrdinalModel::Mixed(m) | OrdinalModel::Declared(m) => m.has_infrequent(),
        }
    }

    fn infrequent_indices<'py>(&self, py: Python<'py>) -> Vec<Option<Bound<'py, PyArray1<usize>>>> {
        let indices = match &self.0 {
            OrdinalModel::Numeric(m) => m.infrequent_indices(),
            OrdinalModel::Mixed(m) | OrdinalModel::Declared(m) => m.infrequent_indices(),
        };
        positions(py, indices)
    }

    fn categories<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let outer = PyList::empty(py);
        match &self.0 {
            OrdinalModel::Numeric(m) => {
                for col in m.categories() {
                    outer.append(col.to_pyarray(py))?;
                }
            }
            OrdinalModel::Mixed(m) | OrdinalModel::Declared(m) => {
                for col in m.categories() {
                    outer.append(cats_to_py(py, col)?)?;
                }
            }
        }
        Ok(outer)
    }

    fn transform<'py>(
        &self,
        py: Python<'py>,
        x: &Bound<'_, PyAny>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let z = match &self.0 {
            OrdinalModel::Numeric(m) => {
                let table = match x.extract::<X<'_>>() {
                    Ok(array) => numbers(array)?,
                    Err(_) => extract_table(x)?.mapv_into_any(numeric_key),
                };
                py.detach(|| m.transform_owned(table))
            }
            OrdinalModel::Mixed(m) | OrdinalModel::Declared(m) => {
                let table = extract_table(x)?;
                py.detach(|| m.transform(&table))
            }
        }
        .map_err(invalid)?;
        Ok(z.into_pyarray(py))
    }

    fn inverse<'py>(&self, py: Python<'py>, z: X<'_>) -> PyResult<Bound<'py, PyList>> {
        let z = z.as_array().to_owned();
        match &self.0 {
            OrdinalModel::Numeric(m) if m.has_infrequent() => {
                let decoded = py.detach(|| m.inverse_categories(&z)).map_err(invalid)?;
                decoded_to_py(py, &decoded, |v| Ok(v.into_pyobject(py)?.into_any()))
            }
            OrdinalModel::Numeric(m) => {
                let decoded = py.detach(|| m.inverse_transform(&z)).map_err(invalid)?;
                let outer = PyList::empty(py);
                for row in decoded.rows() {
                    outer.append(row.to_vec())?;
                }
                Ok(outer)
            }
            OrdinalModel::Mixed(m) | OrdinalModel::Declared(m) => {
                let decoded = py.detach(|| m.inverse_categories(&z)).map_err(invalid)?;
                decoded_to_py(py, &decoded, |v| cat_to_py(py, v))
            }
        }
    }
}

#[pyclass(frozen, module = "sklearn_rust._native")]
#[derive(serde::Serialize, serde::Deserialize)]
pub struct OneHotEnc(#[serde(deserialize_with = "restore_one_hot")] OneHotEncoder<CatVal>);

type Indicators<'py> = (Bound<'py, PyAny>, Vec<usize>, Vec<usize>);
type Recovered<'py> = (Bound<'py, PyList>, Bound<'py, PyArray2<bool>>);

fn check_drops(py: Python<'_>, model: &OneHotEncoder<CatVal>, values: &[CatVal]) -> PyResult<()> {
    if values.len() != model.categories().count() {
        return Err(invalid(
            "`drop` should have length equal to the number of features",
        ));
    }
    for (j, v) in values.iter().enumerate() {
        match model.category(j, v).map_err(invalid)? {
            DecodedCategory::Value(_) => (),
            DecodedCategory::Infrequent => {
                return Err(PyValueError::new_err(format!(
                    "Unable to drop category {} from feature {j} because it is infrequent",
                    cat_to_py(py, v)?.repr()?
                )));
            }
            DecodedCategory::Unknown => {
                return Err(PyValueError::new_err(format!(
                    "Drop category {} was not found in feature {j}",
                    cat_to_py(py, v)?.repr()?
                )));
            }
        }
    }
    Ok(())
}

// Look for the offending values only on the error path. A successful sparse
// transform still needs only one membership lookup per cell.
fn transform_error(
    py: Python<'_>,
    model: &OneHotEncoder<CatVal>,
    table: &Array2<CatVal>,
    error: sklearn_rust::Error,
) -> PyErr {
    if error == "Found unknown categories during transform" {
        for (j, column) in table.columns().into_iter().enumerate() {
            for value in column {
                if matches!(model.category(j, value), Ok(DecodedCategory::Unknown))
                    && let Ok(label) = cat_to_py(py, value).and_then(|v| v.repr())
                {
                    return PyValueError::new_err(format!(
                        "Found unknown categories [{label}] in column {j} during transform"
                    ));
                }
            }
        }
    }
    invalid(error)
}

fn restore_one_hot<'de, D: serde::Deserializer<'de>>(
    d: D,
) -> Result<OneHotEncoder<CatVal>, D::Error> {
    let model: OneHotEncoder<CatVal> = serde::Deserialize::deserialize(d)?;
    for column in model.categories() {
        check_nan_last(column).map_err(serde::de::Error::custom)?;
    }
    Ok(model)
}

fn inverse_error(model: &OneHotEncoder<CatVal>, z: &Input, error: sklearn_rust::Error) -> PyErr {
    // The regular decoder visits each nonzero once. Seek into individual
    // blocks only for a rejected inverse and bound the diagnostic size.
    if error == "empty indicator block" && model.options() == (DropCategory::None, false) {
        for j in 0..model.categories().count() {
            let Ok(mut rows) = model.empty_indicator_rows(z.view(), j) else {
                break;
            };
            let sample = rows
                .by_ref()
                .take(10)
                .map(|i| i.to_string())
                .collect::<Vec<_>>();
            if !sample.is_empty() {
                let more = if rows.next().is_some() { " …" } else { "" };
                return PyValueError::new_err(format!(
                    "Samples [{}{more}] can not be inverted when drop=None and handle_unknown='error' because they contain all zeros in feature {j}",
                    sample.join(" ")
                ));
            }
        }
    }
    invalid(error)
}

#[pymethods]
impl OneHotEnc {
    fn __deepcopy__(&self, py: Python<'_>, _memo: &Bound<'_, PyAny>) -> Self {
        py.detach(|| Self(self.0.clone()))
    }

    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<state::Reduction<'py>> {
        state::reduce(py, self)
    }

    fn drop_indices(&self) -> Option<Vec<Option<usize>>> {
        self.0.drop_indices()
    }

    fn infrequent_indices<'py>(&self, py: Python<'py>) -> Vec<Option<Bound<'py, PyArray1<usize>>>> {
        positions(py, self.0.infrequent_indices())
    }

    #[new]
    #[pyo3(signature = (x, drop, ignore_unknown, categories=None, frequency=None, route_unknown=false))]
    fn new(
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
        drop: Option<&Bound<'_, PyAny>>,
        ignore_unknown: bool,
        categories: Option<&Bound<'_, PyList>>,
        frequency: Option<Frequency>,
        route_unknown: bool,
    ) -> PyResult<Self> {
        let (drop, manual) = match drop {
            None => (DropCategory::None, None),
            Some(values) if values.is_instance_of::<PyList>() => (
                DropCategory::None,
                Some(extract_seq(values.cast::<PyList>()?)?),
            ),
            Some(name) if name.eq("first")? => (DropCategory::First, None),
            Some(name) if name.eq("if_binary")? => (DropCategory::IfBinary, None),
            Some(_) => {
                return Err(invalid(
                    "expected None, 'first', 'if_binary' or one value per field",
                ));
            }
        };
        let policy = match (ignore_unknown, route_unknown) {
            (false, _) => UnknownCategory::Error,
            (true, true) => UnknownCategory::InfrequentIfExist,
            (true, false) => UnknownCategory::Ignore,
        };
        let table = extract_table(x)?;
        let opts = options(categories.map(declared_columns).transpose()?, frequency)?;
        let model = py
            .detach(|| opts.fit_one_hot(&table, drop, policy))
            .map_err(invalid)?;
        if let Some(values) = manual {
            check_drops(py, &model, &values)?;
            return model
                .with_dropped_categories(&values)
                .map(Self)
                .map_err(invalid);
        }
        Ok(Self(model))
    }

    fn categories<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let outer = PyList::empty(py);
        for col in self.0.categories() {
            outer.append(cats_to_py(py, col)?)?;
        }
        Ok(outer)
    }

    fn n_features_out(&self) -> usize {
        self.0.n_features_out()
    }

    fn transform<'py>(
        &self,
        py: Python<'py>,
        x: &Bound<'_, PyAny>,
        sparse: bool,
        warn: bool,
    ) -> PyResult<Indicators<'py>> {
        let table = extract_table(x)?;
        let (drop, ignore) = self.0.options();
        let report = ignore && (warn || drop != DropCategory::None);
        let mut seen = vec![false; if report { table.ncols() } else { 0 }];
        let mark = |j: usize| {
            if report {
                seen[j] = true;
            }
        };
        let result = if sparse {
            let z = py
                .detach(|| self.0.transform_sparse_with_unknowns(&table, mark))
                .map_err(|err| transform_error(py, &self.0, &table, err))?;
            output(py, z, true)?
        } else {
            let z = py
                .detach(|| self.0.transform_with_unknowns(&table, mark))
                .map_err(|err| transform_error(py, &self.0, &table, err))?;
            z.into_pyarray(py).into_any()
        };
        let columns: Vec<_> = seen
            .into_iter()
            .enumerate()
            .filter_map(|(i, v)| v.then_some(i))
            .collect();
        let pooled = columns
            .iter()
            .copied()
            .filter(|&j| self.0.maps_unknown_to_infrequent(j))
            .collect();
        Ok((result, columns, pooled))
    }

    fn inverse<'py>(&self, py: Python<'py>, z: &Input) -> PyResult<Bound<'py, PyList>> {
        let decoded = py.detach(|| {
            self.0
                .inverse_categories(z.view())
                .map_err(|e| inverse_error(&self.0, z, e))
        })?;
        decoded_to_py(py, &decoded, |v| cat_to_py(py, v))
    }

    fn recover<'py>(&self, py: Python<'py>, z: &Input) -> PyResult<Recovered<'py>> {
        let decoded = py
            .detach(|| self.0.recover_categories(z.view()))
            .map_err(invalid)?;
        let lost = decoded.mapv(|value| !matches!(value, DecodedCategory::Value(_)));
        let values = decoded_to_py(py, &decoded, |v| cat_to_py(py, v))?;
        Ok((values, lost.into_pyarray(py)))
    }
}
