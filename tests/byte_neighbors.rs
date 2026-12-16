use sklearn_rust::{Matrix, Result, neighbors::NearestNeighbors};

// A full stable sort by distance leaves lower training IDs first, with no
// pruning or dot-product rearrangement. Exclude a row by ID, not by value.
fn compare(train: &Matrix, queries: Option<&Matrix>, k: usize) -> Result<()> {
    let index = NearestNeighbors::new().fit(train)?;
    let graph = index.kneighbors(queries, Some(k))?;
    let q = queries.unwrap_or(train);
    assert_eq!(graph.len(), q.nrows());
    for (i, row) in q.rows().into_iter().enumerate() {
        let mut all: Vec<_> = train
            .rows()
            .into_iter()
            .enumerate()
            .filter(|(j, _)| queries.is_some() || *j != i)
            .map(|(j, x)| {
                let sq = row.iter().zip(x).map(|(a, b)| (a - b).powi(2)).sum::<f64>();
                (j, sq.sqrt())
            })
            .collect();
        all.sort_by(|a, b| a.1.total_cmp(&b.1));
        assert_eq!(graph[i], &all[..k], "query {i}, k={k}");
    }
    Ok(())
}

#[test]
fn byte_cutoffs_match_full_sort_with_duplicate_and_equidistant_rows() -> Result<()> {
    for width in [64, 127, 784, 1024] {
        let train = Matrix::from_shape_fn((131, width), |(i, j)| match i {
            0 | 1 => 0.,
            2 | 3 => 255.,
            // An entire shell ties at distance one from the origin;
            // its later IDs arrive after the first top-k partition.
            4..=22 => f64::from(j == (i - 4) % width),
            _ => ((17 * i + 73 * j + i * j) % 256) as f64,
        });
        let queries = Matrix::from_shape_fn((width, 33), |(j, i)| train[[i, j]]).reversed_axes();
        for k in [1, 5, 128] {
            compare(&train, Some(&queries), k)?;
            compare(&train, None, k)?;
        }
    }
    Ok(())
}

#[test]
fn a_single_non_byte_on_either_side_must_keep_its_distance() -> Result<()> {
    // Saturation or truncation would introduce a spurious exact match.
    for (source, query) in [(0., -1.), (255., 256.), (0., 0.25), (1., 1_f64.next_up())] {
        let x = Matrix::from_elem((128, 64), source);
        let mut q = x.clone();
        q[[127, 63]] = query;
        compare(&x, Some(&q), 5)?;
        compare(&q, Some(&x), 128)?;
    }
    Ok(())
}

#[test]
fn a_tied_pixel_sum_can_win_after_the_first_partition() -> Result<()> {
    // Both permutations have squared integer distance 16643 from zero.
    // Adding the two small terms first makes the rounded norm one ULP
    // smaller. Row 12 must displace an earlier ID at the k=5 cutoff,
    // even after partitioning the first 2*(k+1) rows.
    let train = Matrix::from_shape_fn((1024, 65), |(i, j)| {
        let pixels = if i < 12 { [129, 1, 1] } else { [1, 1, 129] };
        if i > 12 {
            1.
        } else {
            f64::from(*pixels.get(j).unwrap_or(&0)) / 255.
        }
    });
    let index = NearestNeighbors::new().fit(&train)?;
    let graph = index.kneighbors(Some(&Matrix::zeros((256, 65))), Some(5))?;
    for row in graph {
        assert_eq!(
            row.iter().map(|&(i, _)| i).collect::<Vec<_>>(),
            [12, 0, 1, 2, 3]
        );
        assert_eq!(row[0].1.next_up(), row[1].1);
    }
    Ok(())
}

#[test]
fn normalized_pixels_match_the_direct_float_fold_including_near_misses() -> Result<()> {
    let mut train = Matrix::from_shape_fn((1024, 65), |(i, j)| {
        ((i * (j + 37) + 41 * j) % 256) as f64 / 255.
    });
    let mut q = Matrix::from_shape_fn((65, 256), |(j, i)| train[[1023 - i, j]]).reversed_axes();
    let index = NearestNeighbors::new().fit(&train)?;
    let graph = index.kneighbors(Some(&q), Some(5))?;
    let reference = index.kneighbors(Some(&q), Some(17))?;
    for (a, b) in graph.iter().zip(&reference) {
        assert_eq!(a, &b[..5]);
    }
    // A single unrepresentable entry in the last block must be enough to
    // reject the packed path, whether in the training or query matrix.
    train[[1023, 64]] = train[[1023, 64]].next_up();
    let changed = NearestNeighbors::new()
        .fit(&train)?
        .kneighbors(Some(&q), Some(5))?;
    assert!(changed[0][3].1 > 0.);
    q[[255, 64]] = q[[255, 64]].next_up();
    let changed = index.kneighbors(Some(&q), Some(5))?;
    assert!(changed[255][0].1 > 0.);
    Ok(())
}

#[test]
fn normalized_pixel_shells_remain_separate_at_the_largest_width() -> Result<()> {
    // Exercise the hypothesis of separated_pixel_shells with every possible
    // byte pair. Repeat each gap in 1024 columns so the additions can drift.
    for a in 0..=255 {
        for b in 0..=a {
            let gap = f64::from(a) / 255. - f64::from(b) / 255.;
            let sum = (0..1024).fold(0., |s, _| s + gap * gap);
            let squared = 1024. * f64::from(a - b).powi(2);
            assert!(((sum.sqrt() * 255.).powi(2) - squared).abs() < 0.001);
        }
    }
    // One unit difference next to the largest possible squared sum.
    let mut train = Matrix::ones((1024, 1024));
    train.column_mut(1023).fill(1. / 255.);
    train[[1023, 1023]] = 0.;
    let index = NearestNeighbors::new().fit(&train)?;
    let graph = index.kneighbors(Some(&Matrix::zeros((256, 1024))), Some(1))?;
    assert!(graph.iter().all(|v| v == &[(1023, 1023_f64.sqrt())]));
    Ok(())
}

#[test]
fn normalized_self_search_excludes_only_the_query_from_a_zero_shell() -> Result<()> {
    let train = Matrix::from_elem((1024, 64), 128. / 255.);
    let graph = NearestNeighbors::new()
        .fit(&train)?
        .kneighbors(None, Some(16))?;
    for (i, row) in graph.iter().enumerate() {
        assert_eq!(row.len(), 16);
        for (j, &(id, d)) in row.iter().enumerate() {
            assert_eq!((id, d), (j + usize::from(j >= i), 0.));
        }
    }
    Ok(())
}
