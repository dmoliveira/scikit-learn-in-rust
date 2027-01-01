//! Principal components, sparse codes and online dictionary updates.
use crate::{Axis, Matrix, Result, check};
use rand::{SeedableRng, rngs::StdRng, seq::SliceRandom};

mod coding;
mod dictionary;
mod kernel;
mod latent;
mod nonnegative;
mod projection;
mod sparse_axes;
mod spatial;
mod topics;
pub use coding::{CodingAlgorithm, SparseCoding};
pub use dictionary::{DictionaryLearning, DictionaryMethod, LearnedDictionary};
pub use kernel::{KernelPCA, KernelProjection};
pub use latent::{
    FactorAnalysis, FactorModel, FactorRotation, FactorSolver, FastICA, IcaAlgorithm, IcaContrast,
    IcaSolver, IcaWhiten, IndependentSources,
};
pub use nonnegative::{MiniBatchNMF, NMF, NmfInit, NmfModel, NmfOptions, NmfSolver, OnlineNmf};
pub(crate) use projection::decompose;
pub use projection::{IncrementalPCA, PCA, Projection, StreamingPCA, TruncatedSVD};
pub use sparse_axes::{MiniBatchSparsePCA, SparseAxes, SparsePCA, SparseProjection};
pub use spatial::{
    CommonSpatialPatterns, CspGroupSupport, CspOrder, CspSelectionBoundary, CspWeighting,
    FittedCommonSpatialPatterns,
};
pub use topics::{LatentDirichletAllocation, TopicLearning, TopicModel};

#[cfg(feature = "full")]
pub use ferrolearn_decomp as backend;

pub struct SparseCoder {
    pub dictionary: Matrix,
    pub alpha: f64,
}

impl SparseCoder {
    /// Round each atom to float32 while keeping float64 coding arithmetic.
    pub fn into_f32_atoms(mut self) -> Result<Self> {
        dictionary::round_atoms(&mut self.dictionary)?;
        Ok(self)
    }

    /// Encode new rows with independent coding settings, using the training
    /// penalty when no transform penalty is supplied. To decode split signs,
    /// use [`SparseCoding::inverse_transform`] with the same settings.
    pub fn transform_with(&self, x: &Matrix, mut coding: SparseCoding) -> Result<Matrix> {
        coding.alpha.get_or_insert(self.alpha);
        coding.transform(x, &self.dictionary)
    }

    pub fn transform(&self, x: &Matrix) -> Result<Matrix> {
        self.transform_with(
            x,
            SparseCoding {
                algorithm: CodingAlgorithm::LassoCd,
                ..Default::default()
            },
        )
    }

    pub fn inverse_transform(&self, codes: &Matrix) -> Result<Matrix> {
        SparseCoding::default().inverse_transform(codes, &self.dictionary)
    }
}

#[derive(Clone, Copy)]
pub struct MiniBatchDictionaryLearning {
    pub n_components: usize,
    pub alpha: f64,
    pub batch_size: usize,
    pub epochs: usize,
    pub seed: u64,
}

/// Options for the sparse coding and atom updates during mini-batch training.
/// New rows are encoded separately with [`SparseCoder::transform_with`].
#[derive(Clone, Copy, Debug)]
pub struct MiniBatchTraining {
    pub method: DictionaryMethod,
    /// Restrict training coefficients to nonnegative values (coordinate descent only).
    pub positive_code: bool,
    /// Project every updated or resampled atom onto the nonnegative unit ball.
    pub positive_dict: bool,
    pub shuffle: bool,
}

impl Default for MiniBatchTraining {
    fn default() -> Self {
        Self {
            method: DictionaryMethod::CoordinateDescent,
            positive_code: false,
            positive_dict: false,
            shuffle: true,
        }
    }
}

/// Optional convergence checks. The default runs every requested epoch.
#[derive(Clone, Copy, Debug, Default)]
pub struct DictionaryStopping {
    /// Stop when the Frobenius change divided by the atom count is at
    /// most this value. Zero disables this check.
    pub tol: f64,
    /// Consecutive batches without a new minimum smoothed cost. `None`
    /// disables cost tracking; zero stops at the first monitored batch.
    pub max_no_improvement: Option<usize>,
}

/// Fitted atoms and the amount of training actually performed.
pub struct MiniBatchDictionaryFit {
    pub coder: SparseCoder,
    pub steps: usize,
    /// Includes the last, possibly incomplete epoch.
    pub epochs: usize,
}

impl MiniBatchDictionaryLearning {
    pub fn fit(&self, x: &Matrix) -> Result<SparseCoder> {
        self.fit_with_shuffle(x, true)
    }

    /// Choose whether to shuffle training rows before each epoch. When
    /// disabled, batches follow input order. Initialization still uses `seed`.
    pub fn fit_with_shuffle(&self, x: &Matrix, shuffle: bool) -> Result<SparseCoder> {
        self.fit_with_options(
            x,
            None,
            MiniBatchTraining {
                shuffle,
                ..Default::default()
            },
        )
    }

    /// Start from a borrowed dictionary with one column per input feature.
    /// Extra atoms are ignored, missing atoms start at zero, and unused
    /// atoms are resampled from the batch. The initial values are copied
    /// without normalization before the first sparse coding step. Training
    /// statistics start empty; this does not resume a previous optimizer.
    pub fn fit_with_init(
        &self,
        x: &Matrix,
        initial: &Matrix,
        shuffle: bool,
    ) -> Result<SparseCoder> {
        self.fit_with_options(
            x,
            Some(initial),
            MiniBatchTraining {
                shuffle,
                ..Default::default()
            },
        )
    }

    /// Fit with a choice of Lasso solver and independent positivity constraints.
    /// An optional starting dictionary follows [`Self::fit_with_init`].
    /// To constrain new codes too, set [`SparseCoding::positive`] when calling
    /// [`SparseCoder::transform_with`].
    pub fn fit_with_options(
        &self,
        x: &Matrix,
        initial: Option<&Matrix>,
        options: MiniBatchTraining,
    ) -> Result<SparseCoder> {
        Ok(self
            .fit_with_stopping(x, initial, options, DictionaryStopping::default())?
            .coder)
    }

    /// Check convergence after each update, skipping the first 100 steps
    /// or one epoch, whichever is shorter (using the current batch size).
    /// The smoothed objective uses the codes and atoms before the update.
    pub fn fit_with_stopping(
        &self,
        x: &Matrix,
        initial: Option<&Matrix>,
        options: MiniBatchTraining,
        stopping: DictionaryStopping,
    ) -> Result<MiniBatchDictionaryFit> {
        if !stopping.tol.is_finite() || stopping.tol < 0. {
            return Err("tol must be finite and nonnegative");
        }
        check(x, x.ncols())?;
        if let Some(d) = initial {
            check(d, x.ncols())?;
        }
        let MiniBatchTraining {
            method,
            positive_code,
            positive_dict,
            shuffle,
        } = options;
        if positive_code && method == DictionaryMethod::Lars {
            return Err("positive training codes require coordinate descent");
        }
        let coding = SparseCoding {
            algorithm: method.lasso(),
            positive: positive_code,
            ..Default::default()
        };
        let k = self.n_components;
        if k == 0
            || (initial.is_none() && k > x.nrows())
            || k > isize::MAX as usize / size_of::<f64>() / k
            || k > isize::MAX as usize / size_of::<f64>() / x.ncols()
            || self.batch_size == 0
            || self.epochs == 0
            || self.alpha < 0.
            || !self.alpha.is_finite()
        {
            return Err("invalid dictionary dimensions or optimizer settings");
        }
        let mut rng = StdRng::seed_from_u64(self.seed);
        let mut order: Vec<_> = (0..x.nrows()).collect();
        let mut restart = initial.map(|_| crate::mt19937::Mt19937::new(self.seed as u32));
        let dictionary = if let Some(atoms) = initial {
            let mut d = Matrix::zeros((k, x.ncols()));
            for (mut to, from) in d.rows_mut().into_iter().zip(atoms.rows()) {
                if !from.dot(&from).is_finite() {
                    return Err("initial dictionary norm overflow");
                }
                to.assign(&from);
            }
            d
        } else {
            order.shuffle(&mut rng);
            let mut d = x.select(Axis(0), &order[..k]);
            if !shuffle {
                for (i, row) in order.iter_mut().enumerate() {
                    *row = i;
                }
            }
            for mut atom in d.rows_mut() {
                let norm = atom.dot(&atom).sqrt();
                if norm > 0. {
                    atom /= norm;
                }
            }
            d
        };
        let mut coder = SparseCoder {
            dictionary,
            alpha: self.alpha,
        };
        let mut gram = Matrix::zeros((k, k));
        let mut rhs = Matrix::zeros((k, x.ncols()));
        let mut steps = 0usize;
        let mut previous = (stopping.tol > 0.).then(|| Matrix::zeros(coder.dictionary.dim()));
        let mut average = None;
        let mut best = f64::INFINITY;
        let mut stale = 0;
        'training: for _ in 0..self.epochs {
            if shuffle {
                order.shuffle(&mut rng);
            }
            for indices in order.chunks(self.batch_size) {
                let batch = x.select(Axis(0), indices);
                let codes = coder.transform_with(&batch, coding)?;
                steps = steps.checked_add(1).ok_or("too many dictionary updates")?;
                let monitor = steps > 100.min(x.nrows() / batch.nrows());
                if monitor {
                    if let Some(old) = &mut previous {
                        old.assign(&coder.dictionary);
                    }
                    if stopping.max_no_improvement.is_some() {
                        let cost =
                            dictionary::objective(&batch, &codes, &coder.dictionary, self.alpha)?
                                / batch.nrows() as f64;
                        let weight = batch.nrows() as f64 / (x.nrows() as f64 + 1.);
                        let current =
                            average.map_or(cost, |v: f64| v * (1. - weight) + cost * weight);
                        average = Some(current);
                        if current < best {
                            best = current;
                            stale = 0;
                        } else {
                            stale += 1;
                        }
                    }
                }
                gram += &codes.t().dot(&codes);
                rhs += &codes.t().dot(&batch);
                for j in 0..k {
                    let den = gram[[j, j]];
                    if !den.is_finite() {
                        return Err("nonfinite training code energy");
                    }
                    if den <= 1e-6
                        && let Some(random) = &mut restart
                    {
                        dictionary::resample_atom(&batch, &mut coder.dictionary, j, random);
                    } else if den >= 1e-12 {
                        let update = (&rhs.row(j) - &gram.row(j).dot(&coder.dictionary)) / den;
                        let mut atom = coder.dictionary.row_mut(j);
                        atom += &update;
                    } else if !positive_dict {
                        continue;
                    }
                    let mut atom = coder.dictionary.row_mut(j);
                    if positive_dict {
                        if atom.iter().any(|v| !v.is_finite()) {
                            return Err("nonfinite dictionary update");
                        }
                        atom.mapv_inplace(|v| v.max(0.));
                    }
                    let norm = atom.dot(&atom).sqrt();
                    if !norm.is_finite() {
                        return Err("nonfinite dictionary update");
                    }
                    atom /= norm.max(1.);
                }
                if monitor {
                    if let Some(old) = &previous {
                        let change = old
                            .iter()
                            .zip(&coder.dictionary)
                            .map(|(a, b)| (a - b).powi(2))
                            .sum::<f64>()
                            .sqrt();
                        if change / k as f64 <= stopping.tol {
                            break 'training;
                        }
                    }
                    if stopping
                        .max_no_improvement
                        .is_some_and(|limit| stale >= limit)
                    {
                        break 'training;
                    }
                }
            }
        }
        Ok(MiniBatchDictionaryFit {
            coder,
            steps,
            epochs: steps.div_ceil(x.nrows().div_ceil(self.batch_size)),
        })
    }
}
