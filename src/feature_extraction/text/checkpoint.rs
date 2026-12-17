use super::{
    CountVectorizer, DictVectorizer, TfidfOptions, TfidfTransformer, TfidfVectorizer, Vector,
};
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
        #[derive(Deserialize)]
        #[serde(rename = "TfidfTransformer", deny_unknown_fields)]
        struct State {
            width: usize,
            options: TfidfOptions,
            #[serde(with = "crate::float_bits::vector")]
            idf: Vector,
        }
        let State {
            width,
            options,
            idf,
        } = State::deserialize(d)?;
        Self::from_idf(width, options, idf).map_err(D::Error::custom)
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
        if dictionary.vocabulary.len() != weighting.width
            || weighting.idf.iter().any(|v| !v.is_finite())
        {
            return Err(D::Error::custom("term weights do not match the vocabulary"));
        }
        Ok(Self {
            dictionary,
            weighting,
        })
    }
}
