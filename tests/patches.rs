use ndarray::{Array3, Array4, array, s};
use sklearn_rust::{
    Result,
    feature_extraction::{PatchExtractor, PatchSelection::*},
};

#[test]
fn a_full_budget_is_not_an_exhaustive_scan() -> Result<()> {
    let x = Array4::from_shape_fn((2, 3, 3, 1), |(n, y, x, _)| (n * 9 + y * 3 + x) as f64);
    let window = PatchExtractor(2, 2);
    let full = window.transform_batch(x.view(), All)?;
    assert_eq!(full.column(0), array![0., 1., 3., 4., 9., 10., 12., 13.]);
    let sampled = window.transform_batch(x.view(), Count { max: 100, seed: 0 })?;
    // RandomState(0) draws 0,1,1,0 then 1,1,1,1 on the first image.
    assert_eq!(sampled.column(0), array![1., 4., 4., 1., 12., 13., 12., 9.]);
    assert_eq!(sampled.row(1), array![4., 5., 7., 8.]);
    let small = Fraction {
        fraction: 0.24,
        seed: 0,
    };
    assert_eq!(window.transform_batch(x.view(), small)?.dim(), (0, 4));
    Ok(())
}

#[test]
fn strided_images_and_external_draws_keep_pixels_together() -> Result<()> {
    let x = Array4::from_shape_fn((1, 2, 3, 2), |(_, y, x, c)| (y * 100 + x * 10 + c) as f64);
    let reversed = x.slice(s![.., .., ..;-1, ..]);
    let positions = array![[[0, 1], [1, 0]]];
    let patches = PatchExtractor(1, 2).transform_batch(reversed, Positions(positions.view()))?;
    assert_eq!(
        patches,
        array![[10., 11., 0., 1.], [120., 121., 110., 111.]]
    );
    Ok(())
}

#[test]
fn validate_every_pixel_even_for_empty_or_selective_draws() {
    let mut x = Array4::zeros((1, 2, 2, 1));
    let window = PatchExtractor(2, 1);
    for bad in [
        Count { max: 0, seed: 0 },
        Fraction {
            fraction: 1.,
            seed: 0,
        },
        Fraction {
            fraction: f64::NAN,
            seed: 0,
        },
    ] {
        assert!(window.transform_batch(x.view(), bad).is_err());
    }
    for bad in [
        array![[[1], [0]]],
        array![[[0], [2]]],
        Array3::zeros((2, 2, 1)),
    ] {
        assert!(
            window
                .transform_batch(x.view(), Positions(bad.view()))
                .is_err()
        );
    }
    x[[0, 1, 1, 0]] = f64::INFINITY;
    for draws in 0..=1 {
        let positions = Array3::zeros((1, 2, draws));
        assert!(
            window
                .transform_batch(x.view(), Positions(positions.view()))
                .is_err()
        );
    }
}
