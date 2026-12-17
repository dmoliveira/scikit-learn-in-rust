use crate::{Result, Vector, array_all};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Signs {
    Nonnegative,
    Common,
    Any,
}

#[derive(Clone, Copy)]
pub(crate) struct Rules {
    pub signs: Signs,
    pub zero_mass: bool,
    pub finite_total: bool,
}

impl Rules {
    pub const POSITIVE: Self = Self {
        signs: Signs::Nonnegative,
        zero_mass: false,
        finite_total: false,
    };
    pub const FINITE_MASS: Self = Self {
        finite_total: true,
        ..Self::POSITIVE
    };
    /// A signed total divides every loss term. The normalized weights
    /// must be nonnegative, even before tiny ratios round down to zero.
    pub const COMMON_SIGN: Self = Self {
        signs: Signs::Common,
        ..Self::FINITE_MASS
    };
    /// Each weight must be finite and at least one must be nonzero.
    /// The algorithm uses individual entries, never their global sum.
    pub const SIGNED: Self = Self {
        signs: Signs::Any,
        ..Self::POSITIVE
    };
}

// Specialize at each call site. A caller that ignores the total and does
// not require finite mass can skip the reduction altogether.
#[inline]
pub(crate) fn check(w: Option<&Vector>, n: usize, rules: Rules) -> Result<f64> {
    let Some(w) = w else {
        return Ok(n as f64);
    };
    // Keep the usual nonnegative case to one validation pass. For a
    // common sign retry with the opposite inequality only if needed.
    let valid = || {
        array_all(w.view(), |v| {
            v.is_finite() & ((rules.signs == Signs::Any) | (v >= 0.))
        }) || (rules.signs == Signs::Common && array_all(w.view(), |v| v.is_finite() & (v <= 0.)))
    };
    if w.len() != n || !valid() {
        return Err(match rules.signs {
            Signs::Nonnegative => "expected one finite nonnegative weight per sample",
            Signs::Common => {
                "expected one finite weight per sample, with all nonzero weights of the same sign"
            }
            Signs::Any => "expected one finite weight per sample",
        });
    }
    let total = w.sum();
    if rules.finite_total && !total.is_finite() {
        return Err("sample weight overflow");
    }
    // For signed weights, cancellation is valid. Only reject a vector
    // consisting entirely of positive and negative zeros.
    let all_zero = || {
        if rules.finite_total && rules.signs != Signs::Any {
            total == 0.
        } else {
            array_all(w.view(), |v| v == 0.)
        }
    };
    if !rules.zero_mass && all_zero() {
        return Err(if rules.signs != Signs::Nonnegative {
            "sample weights must not all be zero"
        } else {
            "sample weights must have positive mass; all weights are zero"
        });
    }
    Ok(total)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn signed_cancellation_differs_from_all_zero_even_in_strided_inputs() {
        let signed = Rules::SIGNED;
        let mut w = Vector::from_elem(1031, f64::NAN);
        w.slice_mut(ndarray::s![..;2]).fill(-0.);
        w[0] = 2.;
        w[1030] = -2.;
        let w = w.slice_move(ndarray::s![..;-2]);
        for mut input in [w.to_owned(), w] {
            let n = input.len();
            assert_eq!(check(Some(&input), n, signed), Ok(0.));
            assert!(check(Some(&input), n, Rules::POSITIVE).is_err());
            input[0] = 0.;
            assert_eq!(check(Some(&input), n, Rules::FINITE_MASS), Ok(2.));
            input[n - 1] = -0.;
            assert!(check(Some(&input), n, signed).is_err());
            input[n - 1] = f64::INFINITY;
            assert!(check(Some(&input), n, signed).is_err());
        }
    }

    #[test]
    fn rules_select_which_weights_are_rejected() {
        let signed = Rules::SIGNED;
        let streaming = Rules {
            zero_mass: true,
            ..Rules::POSITIVE
        };
        assert_eq!(check(None, 3, Rules::FINITE_MASS), Ok(3.));
        for w in [
            array![1., 1.],
            array![1., f64::NAN, 1.],
            array![1., f64::INFINITY, 1.],
            array![1., -1., 1.],
        ] {
            assert_eq!(
                check(Some(&w), 3, Rules::POSITIVE),
                Err("expected one finite nonnegative weight per sample")
            );
        }
        let zeros = array![0., 0., 0.];
        assert_eq!(
            check(Some(&zeros), 3, Rules::POSITIVE),
            Err("sample weights must have positive mass; all weights are zero")
        );
        assert_eq!(check(Some(&zeros), 3, streaming), Ok(0.));
        assert_eq!(
            check(Some(&zeros), 3, signed),
            Err("sample weights must not all be zero")
        );
        assert_eq!(check(Some(&array![0., -2., 0.]), 3, signed), Ok(-2.));
        assert_eq!(
            check(Some(&array![0., f64::NAN, 0.]), 3, signed),
            Err("expected one finite weight per sample")
        );
        let huge = array![f64::MAX, f64::MAX, 0.];
        assert_eq!(check(Some(&huge), 3, Rules::POSITIVE), Ok(f64::INFINITY));
        assert_eq!(
            check(Some(&huge), 3, Rules::FINITE_MASS),
            Err("sample weight overflow")
        );
        assert_eq!(
            check(Some(&array![0., 5e-324, 0.]), 3, Rules::FINITE_MASS),
            Ok(5e-324)
        );
    }
}
