"""Find ambiguous cells by grouping complete outputs of ColumnTransformer."""
from itertools import product
import pickle

import numpy as np

from sklearn_rust import ColumnTransformer, MaxAbsScaler, MinMaxScaler, OneHotEncoder


def collisions(x, z):
    # The grid includes both tails, exact endpoints, interiors and missing
    # readings. Treat every NaN as one token, including in a group key.
    groups = {}
    for i, values in enumerate(z.toarray() if hasattr(z, "toarray") else z):
        key = tuple(None if np.isnan(v) else v for v in values)
        groups.setdefault(key, []).append(i)
    missing = np.zeros(x.shape, dtype=bool)
    for indices in groups.values():
        if len(indices) > 1:
            values = x[indices]
            same = (values == values[0]) | (np.isnan(values) & np.isnan(values[0]))
            missing[indices] = ~same.all(axis=0)
    return missing


def cases():
    for step in (MaxAbsScaler(copy=False), MinMaxScaler((-1., 1.), copy=False)):
        for dtype, layout, clip, constant, empty in product(
                (np.float16, np.float32, np.float64), ("alone", "dense", "csr"),
                (True, False), (True, False), (True, False)):
            # The second field tests a unit fallback as well as an ordinary
            # divisor. A third field, when present, independently changes
            # the width, precision and storage of the joined matrix.
            train = np.array([[-2., -2., 0.], [2., 2., 1.]], dtype)
            if constant:
                train[:, 1] = 0.
            if empty:
                train[:, 0] = np.nan
            steps = [("scale", step, [1, 0])]
            if layout == "alone":
                train = train[:, :2]
            else:
                steps.append(("key", OneHotEncoder(sparse_output=layout == "csr"), [2]))
            model = ColumnTransformer(steps, sparse_threshold=1.).fit(train)
            fitted = model.transformers_[0][1]
            fitted.set_params(clip=clip)
            for bounds in ([None, (-.5, .75), (.25, 1.5)] if isinstance(step, MinMaxScaler) else [None]):
                if bounds is not None:
                    fitted.set_params(feature_range=bounds)
                yield pickle.loads(pickle.dumps(model)), dtype, layout, clip


def main():
    grid = [-8., -6., -4., -3., -2., -1., -.5, 0., .5, 1., 2., 3., 4., 6., 8., np.nan]
    for enabled in (False, True):
        fits = cells = hidden = strict = bad_flags = bad_values = bad_strict = 0
        for model, dtype, layout, clip in cases():
            if enabled != clip:
                continue
            features = [grid, grid] if layout == "alone" else [grid, grid, [0., 1.]]
            x = np.array(list(product(*features)), dtype)
            z = model.transform(x)
            assert hasattr(z, "tocsr") == (layout == "csr")
            before = z.copy()
            missing = collisions(x, z)
            part = model.inverse_transform(z, partial=True)
            fits += 1
            cells += x.size
            hidden += int(missing.sum())
            bad_flags += np.count_nonzero(missing != part.missing)
            bad_values += sum(v is not None for v in part.values[missing])
            bad_values += np.count_nonzero(~np.isclose(part.values[~missing].astype(float), x[~missing],
                                                       rtol=0, atol=0, equal_nan=True))
            for rows in (missing.any(axis=1), ~missing.any(axis=1)):
                if not rows.any():
                    continue
                strict += 1
                try:
                    recovered = model.inverse_transform(z[rows])
                except ValueError:
                    bad_strict += not missing[rows].any()
                else:
                    bad_strict += bool(missing[rows].any()) or not np.array_equal(
                        recovered.astype(float), x[rows], equal_nan=True)
            if layout == "csr":
                np.testing.assert_array_equal(z.data, before.data)
            else:
                np.testing.assert_array_equal(z, before)
        print(f"clip={enabled}: {fits} reloaded fits; {cells} cells; {hidden} ambiguous; {strict} strict checks")
        print(f"mismatches: {bad_flags} flags, {bad_values} values, {bad_strict} strict decisions")
        assert not (bad_flags or bad_values or bad_strict)


if __name__ == "__main__":
    main()
