use super::{ClassWeight, Kernel, KernelOptions, SVC, SVCFit, SVR, SVRFit};
use crate::{Labels, Result, Vector, csr::Features};

/// Nu classification. Each class in a pair must supply half of nu
/// times the pair's total weight. The solver tolerance and reported
/// violation refer to the fixed-mass dual, before margin normalization.
#[derive(Clone, Debug)]
pub struct NuSVC {
    pub nu: f64,
    pub class_weight: ClassWeight,
    pub options: KernelOptions,
}

impl Default for NuSVC {
    fn default() -> Self {
        Self {
            nu: 0.5,
            class_weight: ClassWeight::Uniform,
            options: KernelOptions::default(),
        }
    }
}

impl NuSVC {
    pub fn new(nu: f64) -> Self {
        Self {
            nu,
            ..Default::default()
        }
    }

    pub fn with_kernel(mut self, kernel: Kernel) -> Self {
        self.options.kernel = Some(kernel);
        self
    }

    pub fn fit<'a>(&self, x: impl Into<Features<'a>>, y: &Labels) -> Result<SVCFit> {
        self.train(x.into(), y, None)
    }

    pub fn fit_with_sample_weight<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: &Labels,
        w: &Vector,
    ) -> Result<SVCFit> {
        self.train(x.into(), y, Some(w))
    }

    /// Use LIBSVM's two working sets, rounded training kernel and vote
    /// convention. At a zero margin the higher label wins a binary vote.
    /// `shrinking` periodically sets aside bound variables. An optional
    /// kernel diagonal keeps the caller's dot-product rounding in row order.
    ///
    /// The Rust `class_weight` multipliers and sample weights determine
    /// each row's cap. Each class must supply `nu` times half of the
    /// pair's total cap. Use [`ClassWeight::Uniform`] to follow Python's
    /// NuSVC convention. Saturated classes use the finite KKT bound.
    /// A nonpositive normalization margin is an error. For indefinite
    /// kernels, convergence need not imply a global minimum.
    ///
    /// ```
    /// use sklearn_rust::{array, svm::{Kernel, NuSVC}};
    /// let x = array![[0.], [6.], [1.], [5.]];
    /// let fit = NuSVC::new(0.25).with_kernel(Kernel::Linear)
    ///     .fit_with_reference_updates(&x, &array![4, 9, 4, 9], None, true, None)?;
    /// assert_eq!(fit.models[0].support, [2, 3]);
    /// assert_eq!(fit.models[0].nu_scale, Some(4.));
    /// assert_eq!(fit.predict(&array![[2.], [3.]])?, array![4, 9]);
    /// # Ok::<(), sklearn_rust::Error>(())
    /// ```
    pub fn fit_with_reference_updates<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: &Labels,
        weights: Option<&Vector>,
        shrinking: bool,
        diagonal: Option<&Vector>,
    ) -> Result<SVCFit> {
        SVC {
            c: 1.,
            class_weight: self.class_weight.clone(),
            options: self.options,
        }
        .train(
            x.into(),
            y,
            weights,
            super::kernel::Classification::Reference {
                shrinking,
                diagonal,
                nu: Some(self.nu),
            },
        )
    }

    fn train(&self, x: Features<'_>, y: &Labels, w: Option<&Vector>) -> Result<SVCFit> {
        SVC {
            c: 1.,
            class_weight: self.class_weight.clone(),
            options: self.options,
        }
        .train(x, y, w, super::kernel::Classification::Nu(self.nu))
    }
}

/// Nu regression learns the epsilon tube. The two dual blocks each
/// have total mass C * nu * sum(weights) / 2. Opposing coefficients
/// on the same observation cancel in the returned expansion.
#[derive(Clone, Copy, Debug)]
pub struct NuSVR {
    pub nu: f64,
    pub c: f64,
    pub options: KernelOptions,
}

impl Default for NuSVR {
    fn default() -> Self {
        Self {
            nu: 0.5,
            c: 1.,
            options: KernelOptions::default(),
        }
    }
}

impl NuSVR {
    pub fn new(nu: f64) -> Self {
        Self {
            nu,
            ..Default::default()
        }
    }

    pub fn with_kernel(mut self, kernel: Kernel) -> Self {
        self.options.kernel = Some(kernel);
        self
    }

    pub fn fit<'a>(&self, x: impl Into<Features<'a>>, y: &Vector) -> Result<SVRFit> {
        self.train(x.into(), y, None, None)
    }

    pub fn fit_with_sample_weight<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: &Vector,
        w: &Vector,
    ) -> Result<SVRFit> {
        self.train(x.into(), y, Some(w), None)
    }

    /// Use second-order pair selection within each fixed-mass block,
    /// with f32 training kernel rows and an f64 prediction expansion.
    /// A zero update budget returns the initial constant predictor.
    /// `shrinking` temporarily excludes bound coordinates. For indefinite
    /// kernels a stationary point need not be a global minimum.
    pub fn fit_with_reference_updates<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: &Vector,
        weights: Option<&Vector>,
        shrinking: bool,
    ) -> Result<SVRFit> {
        self.train(x.into(), y, weights, Some(shrinking))
    }

    fn train(
        &self,
        x: Features<'_>,
        y: &Vector,
        w: Option<&Vector>,
        reference: Option<bool>,
    ) -> Result<SVRFit> {
        SVR {
            c: self.c,
            epsilon: 0.,
            options: self.options,
        }
        .train(x, y, w, super::kernel::Regression::Nu(self.nu), reference)
    }
}
