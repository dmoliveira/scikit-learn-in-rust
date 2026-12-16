# How can six numbers fit in fifty trillion columns?

Take three input columns and a row `[2, 0, −3]`. A degree-two expansion
with a bias places the linear terms first, then the upper triangle of
products, including the diagonal.

| Output column | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Term | 1 | a | b | c | a² | ab | ac | b² | bc | c² |
| Value | 1 | 2 | 0 | −3 | 4 | 0 | −6 | 0 | 0 | 9 |

CSR stores six values at positions `[0, 1, 3, 4, 6, 9]`. To find `ac`,
skip the bias and three linear terms, then move two places into the first
row of the triangle. More generally, with `p` inputs and zero-based
`i ≤ j`, the product's position is

```text
1 + p  +  i·p − i·(i−1)/2  +  (j−i)
prefix    preceding rows        offset in row i
```

The [Rust implementation](../src/preprocessing/polynomial.rs) counts
combinations *after* each product, which also works for higher degrees.
[Lean checks](../proofs/Kernels.lean) that both counts agree for degree
two in `quadratic_column_rank`.

To label the columns, call `get_feature_names_out(["a", "b", "c"])` on
the fitted Python transformer. Column 4 is `"a^2"` and column 6 is `"a c"`.
Rust's `PolynomialMap::feature_names(None)` uses `x0`, `x1`, … as the input
names. Both walk the fitted terms directly. Each output needs a string, so
reserve this request for expansions whose labels fit in memory.

Now move the two nonzero readings to the first and last of **ten million**
inputs. There are `(p+1)(p+2)/2 = 50,000,015,000,001` output columns,
but the same six values. The [sparse test](../tests/test_polynomial.py)
also checks an empty row: only the bias remains.

`powers_` answers a different question: how often does **each** input
occur in **each** term? For `ac` above the answer is `[1, 0, 1]`. The
whole table would need `p` integers per output, more than a 64-bit
address space can index in the ten-million-input example. Asking for
that table raises an error, but the fitted transformer can still process
sparse queries. On small examples each read returns a fresh array.

[Measurements and reproduction](../BENCHMARKS.md#when-does-a-polynomial-fit-need-its-powers-table)
· [Raw paired measurements](profiles/polynomial-powers.json)
