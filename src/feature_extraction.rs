//! Numeric dictionaries, text and image features.
#[cfg(feature = "full")]
pub use ferrolearn_preprocess as backend;

mod dictionary;
pub use dictionary::{DictVectorizer, Record};
mod hashing;
pub use hashing::FeatureHasher;
mod hashed_text;
pub use hashed_text::{DocumentHasher, HashAnalyzer, HashingOptions, HashingVectorizer};
mod patches;
pub use patches::{PatchExtractor, PatchSelection};
mod text;
pub use text::{CountVectorizer, TfidfOptions, TfidfTransformer, TfidfVectorizer};
mod vocabulary;
pub use vocabulary::{DocumentFrequency, TermIndex, TermQuery, VocabularyBuilder, VocabularyFit};

fn words(text: &str) -> impl Iterator<Item = &str> {
    text.split(|c: char| !c.is_alphanumeric() && c != '_')
        .filter(|word| word.chars().nth(1).is_some())
}
