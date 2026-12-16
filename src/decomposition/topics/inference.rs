use super::{Features, LatentDirichletAllocation, Matrix, Mt19937, Range, Result};
use rayon::prelude::*;
use statrs::function::gamma::ln_gamma;

// Marsaglia–Tsang Gamma(100, 0.01) draws, in RandomState order.
pub(super) fn initial(rng: &mut Mt19937) -> f64 {
    const D: f64 = 100. - 1. / 3.;
    let c = 1. / (9. * D).sqrt();
    loop {
        let z = rng.normal();
        let v = 1. + c * z;
        if v <= 0. {
            continue;
        }
        let v = v * v * v;
        let u = rng.uniform();
        if u < 1. - 0.0331 * z.powi(4) || u.ln() < 0.5 * z * z + D * (1. - v + v.ln()) {
            return 0.01 * (D * v);
        }
    }
}

// AS 103: move a positive argument into the asymptotic regime by
// recurrence. Use the same approximation in inference and the bound.
fn psi(mut x: f64) -> f64 {
    if x <= 1e-6 {
        return -statrs::consts::EULER_MASCHERONI - 1. / x;
    }
    let mut shift = 0.;
    while x < 6. {
        shift -= 1. / x;
        x += 1.;
    }
    let r = 1. / x;
    let q = r * r;
    shift + (x.ln() - 0.5 * r) - q * (1. / 12. - q * (1. / 120. - q / 252.))
}

#[derive(Clone)]
pub(super) struct Topics {
    pub components: Matrix,
    pub expected: Matrix,
    psi_totals: Vec<f64>,
}

struct Document {
    terms: Vec<(usize, f64)>,
    theta: Vec<f64>,
    weights: Vec<f64>,
    next: Vec<f64>,
}

impl Document {
    fn new(k: usize) -> Self {
        Self {
            terms: vec![],
            theta: vec![0.; k],
            weights: vec![0.; k],
            next: vec![0.; k],
        }
    }

    fn expect(&mut self, gamma: &[f64]) {
        let center = psi(gamma.iter().sum());
        for (e, &a) in self.theta.iter_mut().zip(gamma) {
            *e = (psi(a) - center).exp();
        }
    }

    // Responsibilities factor into document and word expectations.
    // Use log weights when very small priors underflow in product space.
    fn assign(&mut self, topics: &Topics, gamma: &[f64], word: usize, count: f64) {
        let col = topics.expected.column(word);
        let mut sum = 0.;
        for ((w, &a), &b) in self.weights.iter_mut().zip(&self.theta).zip(col) {
            *w = a * b;
            sum += *w;
        }
        if sum < f64::MIN_POSITIVE {
            topics.log_weights(gamma, word, &mut self.weights);
            let max = self
                .weights
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max);
            sum = 0.;
            for v in &mut self.weights {
                *v = (*v - max).exp();
                sum += *v;
            }
        }
        for v in &mut self.weights {
            *v = (*v / sum) * count;
        }
    }

    fn refine(&mut self, topics: &Topics, gamma: &mut [f64], cfg: &LatentDirichletAllocation) {
        for _ in 0..cfg.max_doc_update_iter {
            self.expect(gamma);
            self.next.fill(cfg.alpha());
            for i in 0..self.terms.len() {
                let (word, count) = self.terms[i];
                self.assign(topics, gamma, word, count);
                for (a, &v) in self.next.iter_mut().zip(&self.weights) {
                    *a += v;
                }
            }
            let mut change = 0.;
            for (a, &v) in gamma.iter_mut().zip(&self.next) {
                change += (*a - v).abs();
                *a = v;
            }
            if change < cfg.mean_change_tol * gamma.len() as f64 {
                break;
            }
        }
    }
}

impl Topics {
    pub fn new(components: Matrix) -> Result<Self> {
        let (k, p) = components.dim();
        let mut expected = Matrix::zeros((p, k)).reversed_axes();
        let mut psi_totals = Vec::with_capacity(k);
        for (j, row) in components.rows().into_iter().enumerate() {
            let sum = row.iter().sum::<f64>();
            if !sum.is_finite() || sum <= 0. {
                return Err("invalid topic mass; rescale input counts");
            }
            let center = psi(sum);
            psi_totals.push(center);
            for (dest, &a) in expected.row_mut(j).iter_mut().zip(row) {
                *dest = (psi(a) - center).exp();
            }
        }
        Ok(Self {
            components,
            expected,
            psi_totals,
        })
    }

    // Draw initial values serially. Local iterations can then run in
    // parallel without making the fitted model depend on worker count.
    pub fn infer(
        &self,
        x: Features<'_>,
        rows: Range<usize>,
        cfg: &LatentDirichletAllocation,
        rng: Option<&mut Mt19937>,
    ) -> Result<Matrix> {
        let k = cfg.n_components;
        let shape = (rows.len(), k);
        let mut out = match rng {
            Some(rng) => Matrix::from_shape_fn(shape, |_| initial(rng)),
            None => Matrix::ones(shape),
        };
        out.as_slice_mut()
            .unwrap()
            .par_chunks_mut(k)
            .with_min_len(32)
            .enumerate()
            .try_for_each_init(
                || Document::new(k),
                |doc, (i, gamma)| {
                    doc.terms.clear();
                    x.visit(rows.start + i, |word, count| {
                        if count > 0. {
                            doc.terms.push((word, count));
                        }
                    });
                    doc.refine(self, gamma, cfg);
                    if !gamma.iter().sum::<f64>().is_finite() {
                        return Err("document topic mass overflow");
                    }
                    Ok(())
                },
            )?;
        Ok(out)
    }

    pub fn accumulate(&self, x: Features<'_>, start: usize, docs: &Matrix, stats: &mut Matrix) {
        let mut scratch = Document::new(docs.ncols());
        for (i, row) in docs.rows().into_iter().enumerate() {
            let gamma = row.as_slice().unwrap();
            scratch.expect(gamma);
            x.visit(start + i, |word, count| {
                if count > 0. {
                    scratch.assign(self, gamma, word, count);
                    for (s, &w) in stats.row_mut(word).iter_mut().zip(&scratch.weights) {
                        *s += w;
                    }
                }
            });
        }
    }

    fn log_weights(&self, gamma: &[f64], word: usize, dst: &mut [f64]) {
        for (j, v) in dst.iter_mut().enumerate() {
            *v = psi(gamma[j]) + (psi(self.components[[j, word]]) - self.psi_totals[j]);
        }
    }

    pub fn evidence(&self, x: Features<'_>, start: usize, docs: &Matrix, alpha: f64) -> (f64, f64) {
        let mut score = prior_term(docs, alpha);
        let mut mass = 0.;
        let mut logs = vec![0.; docs.ncols()];
        for (i, row) in docs.rows().into_iter().enumerate() {
            let gamma = row.as_slice().unwrap();
            let center = psi(gamma.iter().sum());
            x.visit(start + i, |word, count| {
                if count > 0. {
                    self.log_weights(gamma, word, &mut logs);
                    let max = logs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    let sum = logs.iter().map(|v| (*v - max).exp()).sum::<f64>();
                    score += count * (max - center + sum.ln());
                    mass += count;
                }
            });
        }
        (score, mass)
    }
}

// E_q[log p - log q] for independent Dirichlet rows with a common
// symmetric prior. An unseen term at its prior contributes exactly zero.
pub(super) fn prior_term(params: &Matrix, prior: f64) -> f64 {
    let base = ln_gamma(prior * params.ncols() as f64);
    let single = ln_gamma(prior);
    let mut out = 0.;
    for row in params.rows() {
        let sum = row.iter().sum::<f64>();
        let center = psi(sum);
        out += base - ln_gamma(sum);
        for &q in row {
            if q != prior {
                out += (prior - q) * (psi(q) - center) + (ln_gamma(q) - single);
            }
        }
    }
    out
}
