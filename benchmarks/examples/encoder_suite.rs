//! Run a pinned feature encoding suite in a fresh process per implementation.
use anyhow::{Context, Result, ensure};
use pyo3::prelude::*;
use sha2::{Digest, Sha256};
use sklearn_bench::builds::hex;
use std::{env, fs, path::PathBuf};

fn main() -> Result<()> {
    let args = env::args().skip(1).collect::<Vec<_>>();
    let mut flags = args.iter().map(String::as_str).peekable();
    let target = flags.next_if(|&arg| arg != "--upstream");
    let upstream = flags.next_if_eq(&"--upstream").is_some();
    const USAGE: &str = "usage: encoder_suite [--dictionary|--feature-hasher|--hashing-vectorizer|--vocabulary|--patches] [--upstream]";
    ensure!(flags.next().is_none(), USAGE);
    let (module, suite, names, count): (_, _, &[&str], usize) = match target {
        Some("--dictionary") => (
            "sklearn.feature_extraction",
            "test_dict_vectorizer",
            &["DictVectorizer"],
            38,
        ),
        Some("--patches") => (
            "sklearn.feature_extraction.image",
            "test_image",
            &["PatchExtractor"],
            6,
        ),
        Some("--vocabulary") => (
            "sklearn.feature_extraction.text",
            "test_text",
            &["CountVectorizer", "TfidfVectorizer"],
            89,
        ),
        Some("--hashing-vectorizer") => (
            "sklearn.feature_extraction.text",
            "test_text",
            &["HashingVectorizer"],
            28,
        ),
        Some("--feature-hasher") => (
            "sklearn.feature_extraction",
            "test_feature_hasher",
            &["FeatureHasher"],
            12,
        ),
        None => (
            "sklearn.preprocessing",
            "test_encoders",
            &["OneHotEncoder", "OrdinalEncoder"],
            267,
        ),
        _ => anyhow::bail!(USAGE),
    };
    let words = target == Some("--vocabulary");
    let patches = target == Some("--patches");
    let dictionary = target == Some("--dictionary");
    Python::initialize();
    Python::attach(|py| -> Result<()> {
        let sys = py.import("sys")?;
        if let Some(venv) = env::var_os("VIRTUAL_ENV") {
            // Embedded CPython does not follow the active venv's pyvenv.cfg.
            let dirs = py
                .import("site")?
                .call_method1("getsitepackages", (vec![venv],))?;
            for dir in dirs.try_iter()? {
                sys.getattr("path")?.call_method1("insert", (0, dir?))?;
            }
        }
        let sklearn = py.import("sklearn")?;
        ensure!(sklearn.getattr("__version__")?.eq("1.10.0")?);
        if target.is_none() {
            println!("pandas {}", py.import("pandas")?.getattr("__version__")?);
        }
        let sk = py.import(module)?;
        let source = if upstream {
            sk.clone()
        } else {
            py.import("sklearn_rust")?
        };
        println!("{} · scikit-learn 1.10.0", source.getattr("__file__")?);

        // Parameterized tests capture the class objects at import time.
        let originals = names
            .iter()
            .map(|&name| sk.getattr(name))
            .collect::<PyResult<Vec<_>>>()?;
        for (&name, original) in names.iter().zip(&originals) {
            let encoder = source.getattr(name)?;
            ensure!(encoder.is(original) == upstream);
            if words && !upstream {
                // The pinned tests assume CSR and use .data and .toarray().
                // Opt into it in this fresh process, before importing tests.
                let defaults = encoder.getattr("__init__")?.getattr("__kwdefaults__")?;
                ensure!(
                    defaults
                        .get_item("sparse_output")?
                        .is(false.into_pyobject(py)?)
                );
                defaults.set_item("sparse_output", true)?;
                println!("{name}: sparse_output=True");
            }
            sk.setattr(name, encoder)?;
        }
        let parent = module
            .strip_suffix(".text")
            .or_else(|| module.strip_suffix(".image"))
            .unwrap_or(module);
        let tests = py.import(format!("{parent}.tests.{suite}"));
        for (&name, original) in names.iter().zip(originals) {
            sk.setattr(name, original)?;
        }
        let tests = tests?;
        for &name in names {
            ensure!(tests.getattr(name)?.is(&source.getattr(name)?));
        }
        let file = tests.getattr("__file__")?.extract::<PathBuf>()?;
        let source_hash = hex(Sha256::new().chain_update(fs::read(&file)?));
        println!("{suite}.py SHA-256 {source_hash}");
        if dictionary {
            ensure!(
                source_hash == "b097dcc3221ded78ebb3769a912f878e43efb74773b952ea22e0909a9c673795",
                "review the new dictionary tests before changing the pinned selection"
            );
        }
        if patches {
            ensure!(
                source_hash == "7d2026c66a7e20ae21028f9a1498ebea4431b736fd6cbb2d506b6e359800f384",
                "review the new image tests before changing the pinned selection"
            );
        }
        if words {
            ensure!(
                source_hash == "d5fce8b596a90e7e7af6d0f55ea89921e514f603225590a0baf8263489aaa33a",
                "review the new text tests before changing the pinned selection"
            );
        }
        // Pluggy inspects Python function signatures. Reject a second import
        // during collection: it would silently exercise the originals twice.
        let audit = PyModule::from_code(
            py,
            c"cases, passed = [], 0
def pytest_collection_modifyitems(items):
    if words:
        classes = (expected.CountVectorizer, expected.TfidfVectorizer)
        def uses_words(item):
            # Exclude the private in-place SciPy column reindexer. Rust
            # builds canonical rows directly and has no such helper.
            if item.name.startswith('test_countvectorizer_sort_features_64bit_sparse_indices'):
                return False
            if any(cls.__name__ in item.function.__code__.co_names for cls in classes):
                return True
            if not hasattr(item, 'callspec'):
                return False
            return any(p is cls or type(p) is cls or
                       any(p is getattr(cls, name) for name in
                           ('build_analyzer', 'build_preprocessor', 'build_tokenizer'))
                       for cls in classes for p in item.callspec.params.values())
        items[:] = [item for item in items if uses_words(item)]
    if text:
        cls = expected.HashingVectorizer
        def uses_hasher(item):
            # Nine tests construct the hasher inside the function. Other
            # cases receive either the class or an already-created instance.
            if not hasattr(item, 'callspec'):
                return item.name in {
                    'test_hashing_vectorizer', 'test_hashed_binary_occurrences',
                    'test_vectorizer_unicode', 'test_pickling_vectorizer',
                    'test_hashingvectorizer_nan_in_docs', 'test_vectorizer_stop_words_inconsistent',
                    'test_nonnegative_hashing_vectorizer_result_indices',
                    'test_hashing_vectorizer_requires_fit_tag', 'test_hashing_vectorizer_transform_without_fit',
                }
            return any(p is cls or type(p) is cls for p in item.callspec.params.values())
        items[:] = [item for item in items if uses_hasher(item)]
def pytest_collection_finish(session):
    for item in session.items:
        if item.module is not expected:
            raise RuntimeError('pytest collected a different test module')
        cases.append(item.name)
def pytest_runtest_logreport(report):
    global passed
    if report.when == 'call' and report.passed:
        passed += 1",
            c"encoder_audit.py",
            c"encoder_audit",
        )?;
        audit.setattr("expected", tests)?;
        audit.setattr("text", target == Some("--hashing-vectorizer"))?;
        audit.setattr("words", words)?;
        let mut args = vec![
            "-q",
            "--tb=short",
            "--disable-warnings",
            "--noconftest",
            "-p",
            "no:cacheprovider",
            file.to_str().context("non-UTF-8 test path")?,
        ];
        if target == Some("--feature-hasher") {
            // This case only calls scikit-learn's private Cython seed routine.
            args.extend(["-k", "not test_hashing_transform_seed"]);
        }
        let mut plugins = vec![audit.clone()];
        if dictionary {
            println!("Seed 566 for the deterministic vocabulary shuffle");
            plugins.push(PyModule::from_code(
                py,
                c"import pytest

@pytest.fixture
def global_random_seed():
    return 566",
                c"dictionary_fixtures.py",
                c"dictionary_fixtures",
            )?);
        }
        if patches {
            // Supply only the two missing conftest fixtures. Keep the actual
            // downsampler, color conversion and test bodies from scikit-learn.
            args.extend(["-k", "test_patch_extractor_"]);
            println!("Synthetic 768x1024 grayscale ramp · seed 561 · no image downloads");
            plugins.push(PyModule::from_code(
                py,
                c"import numpy as np
import pytest

@pytest.fixture
def raccoon_face_fxt():
    return np.arange(768 * 1024, dtype=np.int32).reshape(768, 1024) % 256

@pytest.fixture
def global_random_seed():
    return 561",
                c"patch_fixtures.py",
                c"patch_fixtures",
            )?);
        }
        let rc = py.import("pytest")?.call_method1("main", (args, plugins))?;
        sys.getattr("stdout")?.call_method0("flush")?;
        sys.getattr("stderr")?.call_method0("flush")?;
        let cases: Vec<String> = audit.getattr("cases")?.extract()?;
        let passed: usize = audit.getattr("passed")?.extract()?;
        let selection = hex(Sha256::new().chain_update(cases.join("\n")));
        println!(
            "{passed}/{} passed · ordered case names SHA-256 {selection}",
            cases.len()
        );
        if dictionary {
            ensure!(
                selection == "00d42d162ec6703c56eca8b32b4d14aa9e649c28006db663701f12ca81a07167",
                "different dictionary cases or collection order"
            );
        }
        if patches {
            ensure!(
                selection == "f3c6b4bd2cf9f5d40198b8e0d8dc1a63f58f334860718db5a43c7d91060b3c2b",
                "different patch cases or collection order"
            );
        }
        if words {
            ensure!(
                selection == "72c6ce1ee68a47ec2092b55c5990ba04058b8dd6b48a263500181e86475e9102",
                "different vocabulary cases or collection order"
            );
        }
        ensure!(
            rc.eq(0)? && cases.len() == count && passed == count,
            "expected all {count} selected {suite} cases to pass without skips"
        );
        Ok(())
    })
}
