//! Sliding windows in image, row, column, channel order.
use crate::{Matrix, Result, array_all, mt19937::Mt19937};
use ndarray::{ArrayView3, ArrayView4, Axis};

/// A patch height and width, in pixels.
pub struct PatchExtractor(pub usize, pub usize);

/// Select windows independently in each image. A budget samples **with
/// replacement**, even when it reaches the number of valid locations.
#[derive(Clone, Copy)]
pub enum PatchSelection<'a> {
    /// Visit every top-left corner once in row-major order.
    All,
    /// Draw up to `max` patches per image, starting a single stream for the batch.
    Count { max: usize, seed: u32 },
    /// Round the fraction of available locations down, possibly to zero.
    Fraction { fraction: f64, seed: u32 },
    /// Coordinates from an external stream: `(images, 2, draws)` with
    /// the row indices first, then the column indices.
    Positions(ArrayView3<'a, usize>),
}

impl PatchExtractor {
    /// Return all overlapping patches of a single grayscale image as rows.
    pub fn transform(&self, image: &Matrix) -> Result<Matrix> {
        self.transform_batch(
            image.view().insert_axis(Axis(0)).insert_axis(Axis(3)),
            PatchSelection::All,
        )
    }

    /// Extract from a single image with `channels` adjacent columns per
    /// pixel. Optional row-major origin IDs can repeat, in any order.
    pub fn transform_interleaved(
        &self,
        image: &Matrix,
        channels: usize,
        positions: Option<&[usize]>,
    ) -> Result<Matrix> {
        if channels == 0 || !image.ncols().is_multiple_of(channels) {
            return Err("invalid image channels");
        }
        let shape = (1, image.nrows(), image.ncols() / channels, channels);
        let images = image.to_shape(shape).map_err(|_| "invalid image shape")?;
        self.extract(images.view(), PatchSelection::All, positions)
    }

    /// Extract from `(images, height, width, channels)`. Each output row
    /// contains one patch, with the channels of each pixel kept together.
    /// No grid of unselected patches is materialized.
    ///
    /// ```
    /// use ndarray::Array4;
    /// use sklearn_rust::feature_extraction::{PatchExtractor, PatchSelection};
    /// let images = Array4::from_shape_fn((2, 3, 3, 1), |(i, y, x, _)| {
    ///     (100 * i + 3 * y + x) as f64
    /// });
    /// let half = PatchSelection::Fraction { fraction: 0.5, seed: 0 };
    /// let rows = PatchExtractor(2, 2).transform_batch(images.view(), half)?;
    /// assert_eq!(rows.dim(), (4, 4)); // two draws from each image
    /// assert!(rows.row(2).iter().all(|&v| v >= 100.));
    /// # Ok::<_, sklearn_rust::Error>(())
    /// ```
    pub fn transform_batch(
        &self,
        images: ArrayView4<'_, f64>,
        selection: PatchSelection<'_>,
    ) -> Result<Matrix> {
        self.extract(images, selection, None)
    }

    fn extract(
        &self,
        images: ArrayView4<'_, f64>,
        selection: PatchSelection<'_>,
        positions: Option<&[usize]>,
    ) -> Result<Matrix> {
        let (n, height, width, channels) = images.dim();
        let (h, w) = (self.0, self.1);
        if images.is_empty() || h == 0 || w == 0 || h > height || w > width {
            return Err("invalid patch size or empty image batch");
        }
        let (ny, nx) = (height - h + 1, width - w + 1);
        let available = ny * nx;
        let (count, seed) = match selection {
            PatchSelection::All => (positions.map_or(available, <[usize]>::len), None),
            PatchSelection::Count { max, seed } if max > 0 => (max.min(available), Some(seed)),
            PatchSelection::Fraction { fraction, seed } if fraction > 0. && fraction < 1. => {
                ((fraction * available as f64) as usize, Some(seed))
            }
            PatchSelection::Positions(indices) => {
                let (batch, axes, count) = indices.dim();
                if batch != n || axes != 2 || count > available {
                    return Err("expected row and column indices for each image");
                }
                (count, None)
            }
            _ => return Err("max_patches must be a positive count or a fraction in (0, 1)"),
        };
        if !array_all(images, f64::is_finite) {
            return Err("X must be finite");
        }
        // Each factor alone fits in the input. Overlap can make their
        // product much larger, so check both the element and byte counts.
        let rows = n * count;
        let cols = h * w * channels;
        let mut output = Vec::new();
        output
            .try_reserve_exact(rows.checked_mul(cols).ok_or("patch output too large")?)
            .map_err(|_| "patch output too large")?;
        let data = images.as_standard_layout();
        let stride = width * channels;
        let mut rng = seed.map(Mt19937::new);
        let mut ys = Vec::new();
        for (i, image) in data
            .as_slice()
            .unwrap()
            .chunks_exact(height * stride)
            .enumerate()
        {
            let mut copy = |y: usize, x: usize| {
                let start = y * stride + x * channels;
                for dy in 0..h {
                    let offset = start + dy * stride;
                    output.extend_from_slice(&image[offset..offset + w * channels]);
                }
            };
            if let Some(ids) = positions {
                for &id in ids {
                    if id >= available {
                        return Err("patch position outside image");
                    }
                    copy(id / nx, id % nx);
                }
            } else if let Some(rng) = &mut rng {
                // RandomState draws the whole row vector before any columns.
                ys.clear();
                ys.extend((0..count).map(|_| rng.interval(ny - 1)));
                for &y in &ys {
                    copy(y, rng.interval(nx - 1));
                }
            } else if let PatchSelection::Positions(indices) = selection {
                for j in 0..count {
                    let (y, x) = (indices[[i, 0, j]], indices[[i, 1, j]]);
                    if y >= ny || x >= nx {
                        return Err("patch position outside image");
                    }
                    copy(y, x);
                }
            } else {
                for y in 0..ny {
                    for x in 0..nx {
                        copy(y, x);
                    }
                }
            }
        }
        Matrix::from_shape_vec((rows, cols), output).map_err(|_| "invalid patch output shape")
    }
}
