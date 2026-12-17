use crate::{Matrix, distance2};
use ndarray::ArrayView1;

pub(super) fn nearest(row: ArrayView1<'_, f64>, book: &Matrix, midpoint: Option<f64>) -> usize {
    // For either binary alphabet, (bit - midpoint)² is constant. Drop
    // the shared terms in the squared distance and maximize the dot
    // product instead. This keeps tiny margins away from a large offset.
    let cost = |word: ArrayView1<'_, f64>| match midpoint {
        Some(m) => -row.iter().zip(word).map(|(x, v)| (x - m) * v).sum::<f64>(),
        None => distance2(row, word),
    };
    let scale = midpoint.map_or(f64::MIN_POSITIVE, |m| {
        row.iter().map(|x| (x - m).abs()).sum()
    });
    if scale == 0. {
        return 0;
    }
    let mut winner = 0;
    let mut best = cost(book.row(0));
    // Bound both rounding errors (at most n additions and three rounding
    // factors per term). Use absolute mass for signed sums, and floor
    // squared distances at the smallest normal to cover underflow.
    let guard = 4. * f64::EPSILON * (row.len() as f64 + 3.);
    for (j, code) in book.rows().into_iter().enumerate().skip(1) {
        let d = cost(code);
        let closer = if (d - best).abs() > guard * d.max(best).max(scale) {
            d < best
        } else {
            // Includes overflow: neither infinity nor a rounded tie is
            // evidence that two finite words are equally far away.
            closer_exact(row, code, book.row(winner))
        };
        if closer {
            winner = j;
            best = d;
        }
    }
    winner
}

// A finite binary64 value is an integer times 2^(shift - 1074).
// Subnormals have no implicit leading bit.
fn parts(x: f64) -> (i128, usize) {
    let bits = x.to_bits();
    let exponent = ((bits >> 52) & 0x7ff) as usize;
    let fraction = bits & ((1 << 52) - 1);
    let significand = i128::from(fraction | (u64::from(exponent != 0) << 52));
    let signed = if x.is_sign_negative() {
        -significand
    } else {
        significand
    };
    (signed, exponent.saturating_sub(1))
}

// Exact difference of squares in units of 2^-2148. The largest product
// shift is 2*2045; a shifted 107-bit product touches at most three limbs.
// Four contributions per column fit in signed 128-bit bins even for the
// largest possible f64 matrix (fewer than 2^60 entries).
fn add(bins: &mut [i128; 66], value: i128, shift: usize) {
    let i = shift / 64;
    let offset = shift % 64;
    let high = value >> (64 - offset);
    bins[i] += i128::from((value << offset) as u64);
    bins[i + 1] += i128::from(high as u64);
    bins[i + 2] += high >> 64;
}

#[cold]
fn closer_exact(row: ArrayView1<'_, f64>, a: ArrayView1<'_, f64>, b: ArrayView1<'_, f64>) -> bool {
    let mut bins = [0; 66];
    for ((&x, &u), &v) in row.iter().zip(a).zip(b) {
        if u == v || (x == 0. && u == -v) {
            continue;
        }
        // Cancel the common x² before comparing u² - 2xu with v² - 2xv.
        let (x, i) = parts(x);
        let (u, j) = parts(u);
        let (v, k) = parts(v);
        add(&mut bins, u * u, 2 * j);
        add(&mut bins, -v * v, 2 * k);
        add(&mut bins, -2 * x * u, i + j);
        add(&mut bins, 2 * x * v, i + k);
    }
    // Arithmetic shifts round toward minus infinity, so even a negative
    // difference of one unit leaves a negative carry. Exact ties stay put.
    bins.into_iter().fold(0, |carry, bin| (bin + carry) >> 64) < 0
}
