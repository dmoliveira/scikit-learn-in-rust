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
