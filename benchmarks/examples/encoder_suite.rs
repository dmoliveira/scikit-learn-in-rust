//! Run a pinned feature encoding suite in a fresh process per implementation.
use anyhow::{Context, Result, ensure};
use pyo3::prelude::*;
use sha2::{Digest, Sha256};
use sklearn_bench::builds::hex;
use std::{env, fs, path::PathBuf};

fn main() -> Result<()> {
    let args = env::args().skip(1).collect::<Vec<_>>();
    let mut flags = args.iter().map(String::as_str).peekable();
    let hashing = flags.next_if_eq(&"--feature-hasher").is_some();
    let text = !hashing && flags.next_if_eq(&"--hashing-vectorizer").is_some();
    let upstream = flags.next_if_eq(&"--upstream").is_some();
    ensure!(
        flags.next().is_none(),
        "usage: encoder_suite [--feature-hasher|--hashing-vectorizer] [--upstream]"
    );
    let (module, suite, names, count): (_, _, &[&str], usize) = if text {
        (
            "sklearn.feature_extraction.text",
            "test_text",
            &["HashingVectorizer"],
            28,
        )
    } else if hashing {
        (
            "sklearn.feature_extraction",
            "test_feature_hasher",
            &["FeatureHasher"],
            12,
        )
    } else {
        (
            "sklearn.preprocessing",
            "test_encoders",
            &["OneHotEncoder", "OrdinalEncoder"],
            267,
        )
    };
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
        if !hashing && !text {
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
            sk.setattr(name, encoder)?;
        }
        let parent = module.strip_suffix(".text").unwrap_or(module);
        let tests = py.import(format!("{parent}.tests.{suite}"));
        for (&name, original) in names.iter().zip(originals) {
            sk.setattr(name, original)?;
        }
        let tests = tests?;
        for &name in names {
            ensure!(tests.getattr(name)?.is(&source.getattr(name)?));
        }
        let file = tests.getattr("__file__")?.extract::<PathBuf>()?;
        println!(
            "{suite}.py SHA-256 {}",
            hex(Sha256::new().chain_update(fs::read(&file)?))
        );
        // Pluggy inspects Python function signatures. Reject a second import
        // during collection: it would silently exercise the originals twice.
        let audit = PyModule::from_code(
            py,
            c"cases, passed = [], 0
def pytest_collection_modifyitems(items):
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
        audit.setattr("text", text)?;
        let mut args = vec![
            "-q",
            "--tb=short",
            "--disable-warnings",
            "--noconftest",
            "-p",
            "no:cacheprovider",
            file.to_str().context("non-UTF-8 test path")?,
        ];
        if hashing {
            // This case only calls scikit-learn's private Cython seed routine.
            args.extend(["-k", "not test_hashing_transform_seed"]);
        }
        let rc = py
            .import("pytest")?
            .call_method1("main", (args, vec![&audit]))?;
        sys.getattr("stdout")?.call_method0("flush")?;
        sys.getattr("stderr")?.call_method0("flush")?;
        let cases: Vec<String> = audit.getattr("cases")?.extract()?;
        let passed: usize = audit.getattr("passed")?.extract()?;
        println!(
            "{passed}/{} passed · ordered case names SHA-256 {}",
            cases.len(),
            hex(Sha256::new().chain_update(cases.join("\n")))
        );
        ensure!(
            rc.eq(0)? && cases.len() == count && passed == count,
            "expected all {count} selected {suite} cases to pass without skips"
        );
        Ok(())
    })
}
