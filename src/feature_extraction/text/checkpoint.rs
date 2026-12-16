use super::{CountVectorizer, DictVectorizer, TfidfTransformer, TfidfVectorizer, Vector};
use serde::{Deserialize, Deserializer, de::Error};

impl<'de> Deserialize<'de> for CountVectorizer {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let dictionary = DictVectorizer::deserialize(d)?;
        // A dictionary of arbitrary record keys can be empty. A fitted
        // word vocabulary must contain at least one nonempty token.
        if dictionary.vocabulary.is_empty() || dictionary.vocabulary[0].is_empty() {
            return Err(D::Error::custom("empty word vocabulary or token"));
        }
        Ok(Self { dictionary })
    }
}

impl<'de> Deserialize<'de> for TfidfTransformer {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let idf = Vector::deserialize(d)?;
        // Smoothed IDF is at least one, even when a term occurs in every
        // document. At most usize::MAX documents can contribute to fit.
        let range = 1.0..=1.0 + (usize::MAX as f64).ln_1p();
        if idf.is_empty() || idf.iter().any(|weight| !range.contains(weight)) {
            return Err(D::Error::custom("invalid inverse document frequencies"));
        }
        Ok(Self { idf })
    }
}

impl<'de> Deserialize<'de> for TfidfVectorizer {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(rename = "TfidfVectorizer", deny_unknown_fields)]
        struct State {
            dictionary: CountVectorizer,
            weighting: TfidfTransformer,
        }
        let state = State::deserialize(d)?;
        let dictionary = state.dictionary.dictionary;
        let weighting = state.weighting;
        if dictionary.vocabulary.len() != weighting.idf.len() {
            return Err(D::Error::custom("expected one weight per word"));
        }
        Ok(Self {
            dictionary,
            weighting,
        })
    }
}
