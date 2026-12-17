"""Audit fitted kernel coordinates against independent, small direct calculations."""
from itertools import product
import math
import pickle

import numpy as np
from scipy.sparse import csr_matrix, issparse
from sklearn import kernel_approximation as reference

from sklearn_rust import (
    AdditiveChi2Sampler, KernelCenterer, Nystroem, PolynomialCountSketch, RBFSampler,
    SkewedChi2Sampler,
)


def dense(x):
    return x.toarray() if issparse(x) else x


def training():
    reads = changed = cells = fits = 0
    for seed in range(32):
        x = np.random.RandomState(seed).uniform(.1, .8, size=(7, 7))

        class Provider:
            calls = 0

            def __array__(self, dtype=None, **kwargs):
                self.calls += 1
                data = x if self.calls == 1 else x + np.eye(len(x))
                return np.asarray(data, dtype=dtype)

        for cls in (AdditiveChi2Sampler, RBFSampler, SkewedChi2Sampler,
                    PolynomialCountSketch, Nystroem, KernelCenterer):
            opts = {} if cls in (KernelCenterer, AdditiveChi2Sampler) else dict(
                random_state=seed, n_components=5)
            source = Provider()
            step = cls(**opts)
            actual = step.fit_transform(source)
            expected = pickle.loads(pickle.dumps(step)).transform(x)
            reads += source.calls != 1
            changed += np.count_nonzero(actual != expected)
            cells += expected.size
            fits += 1
    print(f"{fits} training batches: {reads} rereads, {changed}/{cells} inconsistent cells")
    return reads + changed


def histogram():
    tiny = math.ulp(0.)
    high = np.finfo(float).max.item()
    x = [0., high] + [math.ldexp(1., i) for i in range(-1074, 1024, 13)]
    wrong = rejected = checks = 0
    for t in [tiny, 1e-250, 1e-12, .1, .4, .8, 1., 10., 100., 225., 331., 480., 680., 999., high]:
        model = AdditiveChi2Sampler(sample_steps=6, sample_interval=t)
        # Evaluate the logarithm of the envelope, independent of phase
        # rotation, direct products, square roots and finite cosh range.
        def envelope(v, k):
            if not v:
                return 0.
            log = (math.log(v) + math.log(t)) / 2
            if k:
                z = math.pi * t * k
                log += math.log(2) - (z + math.log1p(math.exp(-2 * z))) / 2
            return math.exp(log)

        expected = np.array([[envelope(v, k) for v in x] for k in range(6)])
        for make in (np.asarray, csr_matrix):
            checks += expected.size
            try:
                z = dense(model.transform(make([x]))).reshape(11, len(x))
            except ValueError:
                rejected += 1
                continue
            amplitudes = np.vstack([z[0], np.hypot(z[1::2], z[2::2])])
            wrong += np.count_nonzero(~np.isclose(amplitudes, expected, rtol=2e-12, atol=4*tiny))
    print(f"{checks} histogram amplitudes: {rejected} rejected batches, {wrong} wrong returned values")
    return rejected + wrong


def fourier():
    failures = 0
    for cls in (RBFSampler, SkewedChi2Sampler):
        fits = rejected = cells = wrong = 0
        worst = 0.
        for seed, p, m in product(range(8), [2, 5, 13], [1, 7, 24]):
            base = np.random.RandomState(seed).randint(-4, 5, size=(9, p)) / 4.
            base[0] = 0.
            base[1, :2] = [-1., 1.]
            rng = np.random.RandomState(seed)
            if cls is RBFSampler:
                normal = rng.normal(size=(p, m))
                # Work in unscaled units. Scaling the entire training
                # matrix by a positive constant cancels in the phase.
                mean = math.fsum(base.flat) / base.size
                energy = math.fsum((v - mean) ** 2 for v in base.flat)
                weights = math.sqrt(2 * len(base) / energy) * normal
                projected = base @ weights
                cases = [(dict(gamma="scale"), np.ldexp(base, e), projected)
                         for e in (-500, -100, 0, 506, 510, 512, 520, 650, 999, 1023)]
                cases.append((dict(gamma=2.**1023), np.ldexp(base, -512), base @ normal))
            else:
                weights = np.log(np.tan(rng.uniform(size=(p, m)) * math.pi / 2)) / math.pi
                cases = []
                for skew in (1., 2.**800, 2.**1023, np.finfo(float).max):
                    x = abs(base) * skew
                    logs = np.log1p(abs(base)) + math.log(skew)
                    cases.append((dict(skewedness=skew), x, logs @ weights))
            offsets = rng.uniform(0., 2 * math.pi, size=m)
            for opts, x, phase in cases:
                expected = math.sqrt(2 / m) * np.cos(phase + offsets)
                for make in (np.asarray, csr_matrix):
                    fits += 1
                    step = cls(**opts, n_components=m, random_state=seed)
                    try:
                        model = pickle.loads(pickle.dumps(step.fit(make(x))))
                        actual = model.transform(make(x))
                    except ValueError:
                        rejected += 1
                        continue
                    errors = abs(expected - actual)
                    cells += expected.size
                    wrong += np.count_nonzero(~np.isfinite(errors) | (errors > 5e-12))
                    worst = max(worst, errors[np.isfinite(errors)].max(initial=0.))
        print(f"{cls.__name__}: {rejected}/{fits} rejected, {wrong}/{cells} wrong, "
              f"worst finite error {worst:.3g}")
        failures += wrong + rejected
    return failures


def polynomial():
    checks = cells = 0
    worst = 0.
    for seed, degree, m, bias in product(range(8), range(1, 5), (1, 2, 3, 8, 17), (0, 3)):
        x = np.random.RandomState(seed).randint(-2, 3, (5, 3))
        args = dict(degree=degree, n_components=m, random_state=seed, gamma=4., coef0=bias**2)
        fit = PolynomialCountSketch(**args).fit(x)
        ref = reference.PolynomialCountSketch(**args).fit(x)
        np.testing.assert_array_equal(fit.indexHash_, ref.indexHash_)
        np.testing.assert_array_equal(fit.bitHash_, ref.bitHash_)
        values = 2 * x
        if bias:
            values = np.column_stack((values, [bias] * len(x)))
        # Expand every tensor term, bypassing both the count sketch
        # accumulation and the spectral convolution.
        expected = np.zeros((len(x), m), dtype=np.int64)
        for term in product(range(values.shape[1]), repeat=degree):
            addr = (np.arange(degree), term)
            bucket = ref.indexHash_[addr].sum() % m
            signed = values[:, term] * ref.bitHash_[addr]
            expected[:, bucket] += signed.prod(axis=1)
        for make in (np.asarray, csr_matrix):
            actual = fit.transform(make(x))
            np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-10)
            worst = max(worst, np.max(abs(actual - expected)))
            cells += expected.size
            checks += 1
    print(f"{checks} direct polynomial expansions: {cells} cells, worst error {worst:.3g}")
    wrong = cases = 0
    for seed, m in product(range(50), (1, 2, 3, 5, 8, 17)):
        width = 2 * m + 1
        fit = PolynomialCountSketch(degree=1, n_components=m, random_state=seed).fit(np.ones((1, width)))
        buckets = fit.indexHash_[0]
        target = np.bincount(buckets.astype(int)).argmax()
        cols = np.flatnonzero(buckets == target)[:3]
        x = np.zeros((8, width))
        small = np.arange(1., 9.)
        x[:, cols] = np.column_stack(([2.**62]*8, small, [-2.**62]*8)) * fit.bitHash_[0, cols]
        for make in (np.asarray, csr_matrix):
            actual = fit.transform(make(x))
            wrong += np.count_nonzero(~np.isclose(actual[:, target], small, rtol=1e-13, atol=0.))
            cases += len(x)
    print(f"{wrong}/{cases} lost signed collision remainders")
    return wrong


if __name__ == "__main__":
    failures = training() + histogram() + fourier() + polynomial()
    assert not failures
