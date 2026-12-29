//! Check the reader's actual chart request. Fetching a second copy could
//! succeed even though the reader is still showing a static preview.
use super::Browser;
use anyhow::{Context, Result, ensure};
use serde_json::json;

pub(super) fn ready(browser: &mut Browser, id: &str) -> Result<()> {
    let probe = format!("const id={};", json!(id))
        + r#"
            const chart=document.querySelector(`[data-chart="${id}"]`), end=performance.now()+5000;
            // A direct result link must load even below the lazy-load threshold.
            if (!location.hash.startsWith('#result-')) chart.scrollIntoView({block:'center'});
            while (!chart.querySelector('.play')) {
                const error=chart.querySelector('[role=status]');
                if (error && !chart.querySelector('[aria-disabled=true]')) throw Error(error.textContent);
                if (performance.now()>end) throw Error('no playback controls after 5s');
                await frame();
            }
            return chart.dataset.retry;
            "#;
    let retry = browser
        .eval(&probe)
        .with_context(|| format!("loading notebooks/{id}.json"))?;
    if let Some(status) = retry.as_str() {
        eprintln!("notebooks/{id}.json loaded on retry after HTTP {status}");
    }
    Ok(())
}

/// Both local previews have individual readers. The public audit uses real responses.
pub(super) fn reader_recovery(browser: &mut Browser, url: &str) -> Result<()> {
    let hook = browser.call(
        "Page.addScriptToEvaluateOnNewDocument",
        json!({"source":r#"
            const request=window.fetch;
            window.reads=[];
            window.fetch=async (path,options)=>{
                const {pathname}=new URL(path,location.href);
                if (!pathname.includes('/notebooks/') || !pathname.endsWith('.json')) return request(path,options);
                const file=pathname.split('/').pop();
                const n=reads.push(options?.cache ?? 'default');
                if (n===1) window.started=performance.now();
                if (n===2 && performance.now()-started<950) throw Error('immediate retry');
                if (file==='kde.json' && n===1) return new Response('',{status:503});
                if (file==='kmeans.json' && n<=2) return new Response('',{status:n===1 ? 502 : 504});
                if (file==='ridge-cv.json') return new Response('',{status:503,headers:{'Retry-After':'30'}});
                if (file==='select-fdr.json') return new Response('',{status:404});
                if (file==='blank-note.json') return new Response('not JSON');
                if (file==='batch-loss.json') return Response.json({initial:0,frames:[]});
                if (file==='repeat-sensor.json') throw TypeError('offline');
                return request(path,options);
            };
        "#}),
    )?;
    for (id, expected) in [
        ("kde", None),
        ("kmeans", Some("HTTP 504")),
        ("ridge-cv", Some("HTTP 503")),
        ("select-fdr", Some("HTTP 404")),
        ("blank-note", Some("Invalid data")),
        ("batch-loss", Some("Invalid data")),
        ("repeat-sensor", Some("Unavailable")),
    ] {
        browser.open(&format!("{url}notebooks/{id}.html#result-{id}-1"))?;
        let result = ready(browser, id);
        if let Some(reason) = expected {
            let failure = result
                .err()
                .with_context(|| format!("expected {reason} for {id}"))?;
            let error = format!("{failure:#}");
            ensure!(
                error.contains(&format!("{id}.json")) && error.contains(reason),
                "{error}"
            );
            browser.eval(
                "const chart=el('chart'), image=chart.querySelector('img');
                 await image.decode();
                 if (!image.naturalWidth || chart.querySelector('input,.play') ||
                     !document.querySelector('a[download]') || document.documentElement.scrollWidth>innerWidth)
                     throw Error('broken notebook fallback')",
            )?;
        } else {
            result?;
        }
        let retry = matches!(id, "kde" | "kmeans");
        let reads = if retry {
            json!(["default", "reload"])
        } else {
            json!(["default"])
        };
        ensure!(
            browser.eval("return reads")? == reads,
            "unexpected reads for {id}"
        );
        if id == "kmeans" {
            browser.eval(
                "const retry=el('chart').querySelector('button');
                 retry.focus(); retry.click(); retry.click()",
            )?;
            ready(browser, id)?;
            ensure!(browser.eval("return reads")? == json!(["default", "reload", "reload"]));
            ensure!(browser.eval("return document.activeElement.matches('.play')")? == true);
        }
        if retry {
            browser.eval(
                "const chart=el('chart'), slider=chart.querySelector('input');
                 if (chart.querySelectorAll('.timeline').length!==1 || slider.valueAsNumber!==1 ||
                     chart.querySelector('img').alt!==slider.getAttribute('aria-valuetext') ||
                     chart.nextElementSibling.querySelector('a').hash!==location.hash)
                     throw Error('recovered chart lost the linked frame')",
            )?;
        }
    }
    browser.call("Page.removeScriptToEvaluateOnNewDocument", hook)?;
    Ok(())
}

/// Only the full site has a gallery at `/`. The standalone preview serves
/// `target/notebooks` and the assets needed to read those pages.
pub(super) fn gallery_recovery(browser: &mut Browser, url: &str) -> Result<()> {
    let hook = browser.call(
        "Page.addScriptToEvaluateOnNewDocument",
        json!({"source":r#"
            const request=window.fetch;
            window.reads=[];
            window.fetch=async (path,options)=>{
                const {pathname}=new URL(path,location.href);
                if (pathname.endsWith('/notebooks/kde.json')) {
                    reads.push('kde.json');
                    return new Response('',{status:504});
                }
                if (pathname.endsWith('/notebooks/kmeans.json')) reads.push('kmeans.json');
                return request(path,options);
            };
        "#}),
    )?;
    // Both cards become visible together. A failed download must not
    // reload the adjacent animation or break the saved result link.
    browser.resize(1280, 900, 1.)?;
    browser.open(url)?;
    ready(browser, "kmeans")?;
    let error = ready(browser, "kde")
        .err()
        .context("expected a single failed chart on the shelf")?;
    ensure!(format!("{error:#}").contains("HTTP 504"));
    browser.eval(
        "const card=el('book-kde');
         if (reads.sort().join()!=='kde.json,kde.json,kmeans.json' ||
             card.querySelector('[data-result]').hash!=='#result-kde-2' ||
             !card.querySelector('a[download]') || !el('book-kmeans').querySelector('.play'))
             throw Error(`chart recovery affected another card: ${reads}`)",
    )?;
    browser.call("Page.removeScriptToEvaluateOnNewDocument", hook)?;
    Ok(())
}

#[test]
#[ignore = "requires Chrome and cargo xtask site"]
fn notebook_chart_recovery() -> Result<()> {
    let site = crate::root()?
        .join(super::site::SITE)
        .canonicalize()
        .context("run cargo xtask site first")?;
    let url = super::site::preview(site, 0)?;
    let mut browser = Browser::launch()?;
    browser.resize(320, 850, 1.)?;
    reader_recovery(&mut browser, &url)?;
    gallery_recovery(&mut browser, &url)
}
