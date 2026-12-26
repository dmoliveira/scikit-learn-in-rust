use crate::Matrix;
use ndarray::ArrayView2;
use std::ffi::c_int;

const ROW_MAJOR: c_int = 101;
const LOWER: c_int = 122;
const NO_TRANSPOSE: c_int = 111;
const TRANSPOSE: c_int = 112;

#[link(name = "Accelerate", kind = "framework")]
unsafe extern "C" {
    fn cblas_dsyrk(
        layout: c_int,
        uplo: c_int,
        transpose: c_int,
        order: c_int,
        inner: c_int,
        alpha: f64,
        block: *const f64,
        stride: c_int,
        beta: f64,
        gram: *mut f64,
        gram_stride: c_int,
    );

    fn cblas_dgemm(
        layout: c_int,
        transpose_left: c_int,
        transpose_right: c_int,
        rows: c_int,
        columns: c_int,
        inner: c_int,
        alpha: f64,
        left: *const f64,
        left_stride: c_int,
        right: *const f64,
        right_stride: c_int,
        beta: f64,
        output: *mut f64,
        output_stride: c_int,
    );
}

/// Add the lower triangle of `blockᵀ block` without forming a transpose.
/// Unsupported dimensions or strides leave the output untouched.
pub(super) fn add_gram(block: ArrayView2<'_, f64>, gram: &mut Matrix) -> bool {
    let (rows, width) = block.dim();
    if rows == 0
        || width == 0
        || gram.dim() != (width, width)
        || gram.len() > c_int::MAX as usize
        || block.len() > c_int::MAX as usize
    {
        return false;
    }
    let (Ok(inner), Ok(order), Some(a), Some(g)) = (
        c_int::try_from(rows),
        c_int::try_from(width),
        block.as_slice(),
        gram.as_slice_mut(),
    ) else {
        return false;
    };
    // SAFETY: these disjoint row-major slices contain rows*width and
    // width*width elements. With transposed input both row strides are
    // `width`. BLAS reads from `a` and writes the lower triangle of `g`
    // before returning and cannot retain either pointer.
    unsafe {
        cblas_dsyrk(
            ROW_MAJOR,
            LOWER,
            TRANSPOSE,
            order,
            inner,
            1.,
            a.as_ptr(),
            order,
            1.,
            g.as_mut_ptr(),
            order,
        );
    }
    true
}

/// Add the cross-product of two corresponding blocks of centered rows.
pub(super) fn add_cross(a: ArrayView2<'_, f64>, b: ArrayView2<'_, f64>, rhs: &mut Matrix) -> bool {
    let (rows, width) = a.dim();
    let targets = b.ncols();
    if a.is_empty()
        || b.is_empty()
        || rows != b.nrows()
        || rhs.dim() != (width, targets)
        || a.len().max(b.len()).max(rhs.len()) > c_int::MAX as usize
    {
        return false;
    }
    let (Some(a), Some(b), Some(rhs)) = (a.as_slice(), b.as_slice(), rhs.as_slice_mut()) else {
        return false;
    };
    // SAFETY: both nonempty row-major inputs are disjoint from the
    // mutable output. A is rows × width, B is rows ×
    // targets, and the initialized output is width × targets. The length
    // checks bound every size and stride; BLAS retains no pointers.
    unsafe {
        cblas_dgemm(
            ROW_MAJOR,
            TRANSPOSE,
            NO_TRANSPOSE,
            width as c_int,
            targets as c_int,
            rows as c_int,
            1.,
            a.as_ptr(),
            width as c_int,
            b.as_ptr(),
            targets as c_int,
            1.,
            rhs.as_mut_ptr(),
            targets as c_int,
        );
    }
    true
}

/// Multiply a large row-major query batch by all response weights.
pub(super) fn score_product(query: &Matrix, weights: &Matrix) -> Matrix {
    gemm_scores(query.view(), weights).unwrap_or_else(|| query.dot(&weights.t()))
}

/// Row products for a contiguous block, without copying the input rows.
pub(super) fn gemm_scores(query: ArrayView2<'_, f64>, weights: &Matrix) -> Option<Matrix> {
    let targets = weights.nrows();
    if query.nrows() < 256 || targets < 2 || query.len().saturating_mul(targets) < (1 << 21) {
        return None;
    }
    multiply(query, weights.t())
}

/// Product of a contiguous row block and a contiguous matrix in either
/// layout. Callers choose the minimum useful workload for their kernels.
pub(super) fn multiply(query: ArrayView2<'_, f64>, rhs: ArrayView2<'_, f64>) -> Option<Matrix> {
    let (rows, width) = query.dim();
    let targets = rhs.ncols();
    if query.is_empty()
        || rhs.is_empty()
        || rhs.nrows() != width
        || query.len() > c_int::MAX as usize
        || rhs.len() > c_int::MAX as usize
        || rows.checked_mul(targets)? > c_int::MAX as usize
    {
        return None;
    }
    let query = query.as_slice()?;
    let transposed = rhs.t();
    let (weights, transpose, stride) = if let Some(slice) = rhs.as_slice() {
        (slice, NO_TRANSPOSE, targets)
    } else {
        (transposed.as_slice()?, TRANSPOSE, width)
    };
    let mut scores = Matrix::zeros((rows, targets));
    // SAFETY: the contiguous query has rows*width entries; the right
    // operand stores either width-by-targets or targets-by-width as
    // described by transpose and stride. The disjoint output is
    // row-major with rows*targets entries. The guards bound all sizes
    // and strides by c_int::MAX, and BLAS retains no pointers.
    unsafe {
        cblas_dgemm(
            ROW_MAJOR,
            NO_TRANSPOSE,
            transpose,
            rows as c_int,
            targets as c_int,
            width as c_int,
            1.,
            query.as_ptr(),
            width as c_int,
            weights.as_ptr(),
            stride as c_int,
            0.,
            scores.as_mut_ptr(),
            targets as c_int,
        );
    }
    Some(scores)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::array;
    use ndarray::s;

    #[test]
    fn accumulates_only_the_lower_triangle() {
        let block = array![[1., 2.], [3., 4.], [-1., 0.]];
        let mut gram = array![[1., -9.], [0., 1.]];
        assert!(add_gram(block.view(), &mut gram));
        assert!(add_gram(block.view(), &mut gram));
        assert_eq!(gram, array![[23., -9.], [28., 41.]]);
        assert!(!add_gram(block.slice(s![..;-1, ..]), &mut gram));
        assert_eq!(gram, array![[23., -9.], [28., 41.]]);
    }

    #[test]
    fn cross_product_accumulates_rectangular_blocks_and_rejects_bad_layouts() {
        let a = array![[1., 2.], [3., 4.], [-1., 0.]];
        let b = array![[2., 3., 5., 7.], [4., 1., 2., 0.], [3., -1., 0., 5.]];
        let mut rhs = Matrix::ones((2, 4));
        assert!(add_cross(a.view(), b.view(), &mut rhs));
        let want = a.t().dot(&b) + 1.;
        assert_eq!(rhs, want);
        assert!(!add_cross(a.view(), b.slice(s![..2, ..]), &mut rhs));
        assert!(!add_cross(a.view(), b.slice(s![.., ..;-1]), &mut rhs));
        assert!(!add_cross(
            a.slice(s![..0, ..]),
            b.slice(s![..0, ..]),
            &mut rhs
        ));
        assert_eq!(rhs, want);
    }

    #[test]
    fn multiply_handles_short_tails_and_declines_invalid_layouts() {
        let a = array![[1., 2., 3.], [-1., 4., 2.]];
        let b = array![[3., 4.], [1., 2.], [2., 1.]];
        assert_eq!(multiply(a.view(), b.view()).unwrap(), a.dot(&b));
        let tail = a.slice(s![1.., ..]);
        assert_eq!(multiply(tail, a.t()).unwrap(), tail.dot(&a.t()));
        assert!(multiply(a.view(), a.view()).is_none());
        assert!(multiply(a.view(), b.slice(s![..;-1, ..])).is_none());
        assert!(multiply(a.slice(s![..0, ..]), b.view()).is_none());
    }

    #[test]
    fn scores_match_for_both_weight_layouts() {
        let a = Matrix::from_shape_fn((1024, 128), |(i, j)| ((i + j) % 17) as f64 - 8.);
        let b = Matrix::from_shape_fn((16, 128), |(i, j)| ((2 * i + j) % 11) as f64 - 5.);
        let want = a.dot(&b.t());
        assert_eq!(gemm_scores(a.view(), &b).unwrap(), want);
        let column_major = b.t().as_standard_layout().into_owned().reversed_axes();
        assert_eq!(gemm_scores(a.view(), &column_major).unwrap(), want);
        let small = a.slice(s![..32, ..]).to_owned();
        assert!(gemm_scores(small.view(), &b).is_none());
        assert_eq!(score_product(&small, &b), small.dot(&b.t()));
    }

    #[test]
    fn row_products_respect_the_view_offset_and_reject_strides() {
        let a = Matrix::from_shape_fn((1031, 256), |(i, j)| (i + j) as f64);
        let b = Matrix::from_shape_fn((8, 256), |(i, j)| ((i + j) % 5) as f64);
        let block = a.slice(s![7.., ..]);
        assert_eq!(gemm_scores(block, &b).unwrap(), block.dot(&b.t()));
        assert!(gemm_scores(a.slice(s![7.., ..;-1]), &b).is_none());
    }
}
