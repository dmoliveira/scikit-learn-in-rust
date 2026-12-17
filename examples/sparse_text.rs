//! Two labels, 50,000 shared terms, and only three nonzeros per document.
use sklearn_rust::{
    Labels, Result, array, feature_extraction::TfidfVectorizer, naive_bayes::MultinomialNB,
    neighbors::NearestCentroid,
};

fn main() -> Result<()> {
    let n = 100_000;
    let labels = Labels::from_shape_fn(n, |i| i / (n / 2));
    let docs: Vec<_> = labels
        .iter()
        .enumerate()
        .map(|(i, &label)| {
            let topic = ["garden", "stadium"][label];
            format!("{topic} {topic} shared term{}", i % (n / 2))
        })
        .collect();
    let words = TfidfVectorizer::fit(&docs)?;
    let x = words.transform_sparse(&docs)?;
    drop(docs);
    let model = MultinomialNB::default().fit(&x, &labels)?;
    let test = words.transform_sparse(&["garden roses", "stadium seats", "shared garden"])?;
    let predicted = model.predict(&test)?;
    assert_eq!(predicted, array![0, 1, 0]);
    // The training rectangle would need about 40 GB. The classifier
    // keeps just two dense means and scores the same compressed queries.
    let means = NearestCentroid::fit_sparse(&x, &labels)?;
    assert_eq!(means.centroids().dim(), (2, x.shape().1));
    assert_eq!(means.predict_sparse(&test)?, predicted);
    println!(
        "{:?}: {} stored values; predictions: {}",
        x.shape(),
        x.nnz(),
        predicted
    );
    Ok(())
}
