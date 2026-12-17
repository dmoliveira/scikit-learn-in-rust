#![cfg(feature = "reference")]

//! Each pixel identifies the image, location and channel that produced it.
use anyhow::{Error, Result, ensure};
use numpy::{PyReadonlyArrayDyn, ToPyArray, ndarray::Array4};
use pyo3::{prelude::*, types::PyDict};
use sklearn_rust::feature_extraction::{PatchExtractor, PatchSelection::*};

#[test]
#[ignore = "requires the pinned scikit-learn reference environment"]
fn patch_pixels_match_in_image_row_column_channel_order() -> Result<()> {
    const N: usize = 257;
    Python::initialize();
    Python::attach(|py| -> Result<()> {
        ensure!(py.import("sklearn")?.getattr("__version__")?.eq("1.10.0")?);
        let class = py
            .import("sklearn.feature_extraction.image")?
            .getattr("PatchExtractor")?;
        for c in [1, 3] {
            let images = Array4::from_shape_fn((N, 17, 23, c), |(i, y, x, k)| {
                let pixel = ((i * 17 + y) * 23 + x) * c + k;
                -(pixel as f64)
            });
            let input = images.to_pyarray(py);
            let seed = u32::MAX;
            for (h, w, selection) in [
                (3, 5, All),
                (
                    4,
                    6,
                    Fraction {
                        fraction: 0.375,
                        seed,
                    },
                ),
                (17, 4, Count { max: 100, seed }),
                (7, 23, Count { max: 5, seed: 0 }),
                (
                    17,
                    23,
                    Fraction {
                        fraction: 0.5,
                        seed,
                    },
                ),
            ] {
                let opts = PyDict::new(py);
                opts.set_item("patch_size", (h, w))?;
                match selection {
                    All => (),
                    Count { max, seed } => {
                        opts.set_item("max_patches", max)?;
                        opts.set_item("random_state", seed)?;
                    }
                    Fraction { fraction, seed } => {
                        opts.set_item("max_patches", fraction)?;
                        opts.set_item("random_state", seed)?;
                    }
                    Positions(_) => unreachable!(),
                }
                let patches = PatchExtractor(h, w)
                    .transform_batch(images.view(), selection)
                    .map_err(Error::msg)?;
                let reference = class
                    .call((), Some(&opts))?
                    .call_method1("transform", (&input,))?;
                let expected = reference
                    .extract::<PyReadonlyArrayDyn<'_, f64>>()
                    .map_err(PyErr::from)?;
                let mut shape = vec![patches.nrows(), h, w];
                if c > 1 {
                    shape.push(c);
                }
                ensure!(expected.as_array().shape() == shape);
                ensure!(patches.ncols() == h * w * c);
                ensure!(
                    patches
                        .iter()
                        .map(|v| v.to_bits())
                        .eq(expected.as_array().iter().map(|v| v.to_bits()))
                );
                println!(
                    "{c} channels, {h}x{w}: {} patches, {} exact values",
                    patches.nrows(),
                    patches.len()
                );
            }
        }
        Ok(())
    })
}
