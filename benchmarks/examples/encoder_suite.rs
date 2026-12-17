//! Run the pinned encoder tests in a fresh process for each implementation.
use anyhow::{Context, Result, ensure};
use pyo3::prelude::*;
use sha2::{Digest, Sha256};
use sklearn_bench::builds::hex;
use std::{env, fs, path::PathBuf};

const ENCODERS: [&str; 2] = ["OneHotEncoder", "OrdinalEncoder"];

fn main() -> Result<()> {
    let upstream = match env::args().skip(1).collect::<Vec<_>>().as_slice() {
        [] => false,
        [flag] if flag == "--upstream" => true,
        _ => anyhow::bail!("usage: encoder_suite [--upstream]"),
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
        let pandas = py.import("pandas")?.getattr("__version__")?;
        let sk = py.import("sklearn.preprocessing")?;
        let source = if upstream {
            sk.clone()
        } else {
            py.import("sklearn_rust")?
        };
        println!(
            "{} · scikit-learn 1.10.0 · pandas {pandas}",
            source.getattr("__file__")?
        );

        // Parameterized tests capture the class objects at import time.
        let originals = [sk.getattr(ENCODERS[0])?, sk.getattr(ENCODERS[1])?];
        for (name, original) in ENCODERS.into_iter().zip(&originals) {
            let encoder = source.getattr(name)?;
            ensure!(encoder.is(original) == upstream);
            sk.setattr(name, encoder)?;
        }
        let tests = py.import("sklearn.preprocessing.tests.test_encoders");
        for (name, original) in ENCODERS.into_iter().zip(originals) {
            sk.setattr(name, original)?;
        }
        let tests = tests?;
        for name in ENCODERS {
            ensure!(tests.getattr(name)?.is(&source.getattr(name)?));
        }
        let file = tests.getattr("__file__")?.extract::<PathBuf>()?;
        println!(
            "test_encoders.py SHA-256 {}",
            hex(Sha256::new().chain_update(fs::read(&file)?))
        );
        // Pluggy inspects Python function signatures. Reject a second import
        // during collection: it would silently exercise the originals twice.
        let audit = PyModule::from_code(
            py,
            c"cases, passed = [], 0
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
        let args = [
            "-q",
            "--tb=short",
            "--disable-warnings",
            "--noconftest",
            "-p",
            "no:cacheprovider",
            file.to_str().context("non-UTF-8 test path")?,
        ];
        let rc = py
            .import("pytest")?
            .call_method1("main", (args.to_vec(), vec![&audit]))?;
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
            rc.eq(0)? && cases.len() == 267 && passed == 267,
            "expected all 267 encoder cases to pass without skips"
        );
        Ok(())
    })
}
