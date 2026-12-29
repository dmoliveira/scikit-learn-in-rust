use super::site::sha256;
use super::{chrome::Browser, notebooks::BOOKS, site};
use anyhow::{Context, Result, ensure};
use image::imageops::FilterType;
use serde_json::{Value, json};
use std::fs;

mod charts;
mod timings;

fn gallery(browser: &mut Browser) -> Result<Vec<String>> {
    ensure!(
        browser.eval("return el('modelLab').open && !el('mesh').hidden")? == true,
        "expected a WebGL 2 canvas in the open gallery"
    );
    Ok(serde_json::from_value(browser.eval(
        "return Array.from(el('modelSelect').options,o=>o.value)",
    )?)?)
}

fn select(browser: &mut Browser, id: &str) -> Result<()> {
    let value = browser.eval(&format!(
        "const menu=el('modelSelect');menu.value={};
        menu.dispatchEvent(new Event('change'));await frame();return location.hash",
        json!(id)
    ))?;
    ensure!(value == format!("#models/{id}"), "could not select {id}");
    Ok(())
}

pub fn figures(ids: &[&str], write: bool) -> Result<()> {
    let url = site::serve(0)?;
    let mut browser = Browser::launch()?;
    browser.resize(1320, 900, 1.)?;
    browser.open(&format!("{url}#models"))?;
    let all = gallery(&mut browser)?;
    for id in ids {
        ensure!(all.iter().any(|k| k == id), "unknown figure {id}");
    }
    fs::create_dir_all("target/figures")?;
    for id in all
        .iter()
        .filter(|id| ids.is_empty() || ids.contains(&id.as_str()))
    {
        ensure!(
            id.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-'),
            "invalid model ID"
        );
        select(&mut browser, id)?;
        let png = browser
            .download_png()
            .with_context(|| format!("exporting {id}"))?;
        let image = image::load_from_memory(&png)?;
        ensure!(
            (image.width(), image.height()) == (1440, 1244),
            "wrong PNG dimensions"
        );
        fs::write(format!("target/figures/{id}.png"), png)?;
        let poster =
            image
                .crop_imm(0, 128, 1440, 976)
                .resize_exact(1080, 732, FilterType::Lanczos3);
        let dest = format!("target/figures/{id}.webp");
        poster.to_rgb8().save(&dest)?;
        if write {
            fs::copy(&dest, format!("docs/figures/{id}.webp"))?;
        }
        println!("Exported {id} in target/figures");
    }
    Ok(())
}

pub fn cover(write: bool) -> Result<()> {
    let url = site::serve(0)?;
    let mut browser = Browser::launch()?;
    browser.resize(1280, 540, 1.5)?;
    browser.open(&url)?;
    browser.eval(r#"
        const style=document.createElement('style');
        style.textContent=`
            html,body {overflow:hidden}
            header,.actions .textlink,.strip,section,footer,aside,.model-tools,figcaption button {display:none}
            .hero {height:540px; padding:0; width:89%}
            .intro p {max-width:520px; font:16px Plex; margin:28px 0; color:#c1cbcf}
            .intro .button {background:var(--mint); color:#101417; font-size:18px}
            .eyebrow {margin-bottom:30px; font-size:14px; letter-spacing:2px}
            h1 {font-size:102px}
            figcaption {font-size:12px}
            body {background:radial-gradient(ellipse at 87% 45%,#1e2327,#101417 65%)}`;
        document.head.append(style);
        document.querySelector('.intro p').textContent='3D models  /  Rust notebooks  /  Hands-on labs';
        document.querySelector('.eyebrow').lastChild.textContent='Experimental machine learning playbook';
        const link=document.querySelector('.intro .button');
        link.firstChild.textContent='Start learning on GitHub Pages';
        link.querySelector('span').textContent='↗';
        await document.fonts.ready;await frame();await frame();
    "#)?;
    let png = browser.screenshot()?;
    let cover = image::load_from_memory(&png)?;
    ensure!(
        (cover.width(), cover.height()) == (1920, 810),
        "wrong banner dimensions"
    );
    fs::create_dir_all("target/figures")?;
    fs::write("target/figures/banner.png", &png)?;
    if write {
        fs::write("docs/banner.png", png)?;
    }
    println!("Rendered target/figures/banner.png");
    Ok(())
}

fn check_viewer(browser: &mut Browser, width: u32) -> Result<()> {
    browser.resize(width, 850, 1.)?;
    browser.eval("el('modelsLink').click(); await frame()")?;
    let models = gallery(browser)?;
    select(browser, "kde")?;
    let before = browser.screenshot()?;
    browser.eval(
        "el('mesh').dispatchEvent(new KeyboardEvent('keydown',{key:'ArrowRight'}));await frame()",
    )?;
    ensure!(
        before != browser.screenshot()?,
        "rotation did not change the mesh"
    );
    ensure!(
        browser
            .eval("el('resetView').click(); return el('modelResult').value.includes('2 modes')")?
            == true,
        "unexpected KDE peak count"
    );
    ensure!(browser.eval("el('modelValue').value=.36; el('modelValue').oninput();return el('modelResult').value.includes('1 mode ·')")?==true,
        "changing the bandwidth failed");
    if width > 820 {
        browser.download_png()?;
        let playback = browser.eval("
            const button=el('playModel'), slider=el('modelValue');
            button.click();
            const start=slider.value;
            const limit=performance.now()+4500;
            while(slider.value===start && performance.now()<limit) await frame();
            button.click();
            const paused=button.textContent==='Resume' && slider.valueAsNumber>Number(start);
            button.click();
            slider.value=.35; slider.dispatchEvent(new Event('input'));
            if (button.classList.contains('playing')) throw Error('scrub did not pause');
            button.click();
            while(button.classList.contains('playing') && performance.now()<limit) await frame();
            return [start,paused,slider.value,button.textContent,el('modelResult').value.includes('1 mode ·')];
        ")?;
        ensure!(
            playback == json!(["0.07", true, "0.36", "Replay", true]),
            "3D playback failed: {playback}"
        );
    }
    for id in &models {
        select(browser, id)?;
        ensure!(browser.eval("const d=el('modelLab');return d.scrollWidth<=d.clientWidth && !!el('modelResult').value")?==true,
            "missing readout or overflow for {id} at {width}px");
    }
    let selected = browser.eval(
        "el('modelLesson').click();await frame();
        const id=document.querySelector('.lessons [aria-pressed=true]').dataset.model;
        el('lessonModel').click();await frame();return [id,el('modelSelect').value]",
    )?;
    ensure!(
        selected == json!([models.last(), models.last()]),
        "round trip to lesson failed"
    );
    browser.call(
        "Input.dispatchKeyEvent",
        json!({"type":"keyDown","key":"Escape","windowsVirtualKeyCode":27}),
    )?;
    ensure!(
        browser.eval(
            "await frame();await frame();return !!document.querySelector('#modelHome #mesh')"
        )? == true,
        "Escape failed to close gallery"
    );
    Ok(())
}

fn check_motion(browser: &mut Browser) -> Result<()> {
    for width in [1280, 390] {
        browser.resize(width, 900, 1.)?;
        browser.eval("window.scrollTo(0,0);await frame();await frame()")?;
        let start = browser.eval(
            "
            el('playPreview').click();await frame();await frame();
            const playing=el('modelLab').open && el('playModel').textContent==='Pause';
            el('closeModels').click();await frame();await frame();
            return playing && !el('playModel').classList.contains('playing');
        ",
        )?;
        ensure!(start == true, "home playback failed at {width}px");
        let ridge = browser.eval(
            "
            el('lab').scrollIntoView();await frame();
            const button=document.querySelector('#lab .play');
            el('alpha').value=80;el('alpha').dispatchEvent(new Event('input'));
            button.click();
            const atZero=el('equation').value;
            const path=el('errors').getAttribute('d');
            el('alpha').value=60;el('alpha').dispatchEvent(new Event('input'));
            return atZero.endsWith('RMSE 1.13') && path!==el('errors').getAttribute('d')
                && !button.classList.contains('playing');
        ",
        )?;
        ensure!(ridge == true, "ridge residuals failed");
        for (id, _) in BOOKS {
            charts::ready(browser, id)?;
            let probe=format!("const id={}, firstLayout={};",json!(id), width==1280) + "
                const card=el('book-'+id), img=card.querySelector('img');
                await img.decode();
                const control=card.querySelector('.play'), input=card.querySelector('input');
                const {initial,frames}=await (await fetch('notebooks/'+id+'.json')).json();
                const link=card.querySelector('[data-result]');
                // Resizing the same document preserves the last scrubbed setting.
                const expected=firstLayout ? initial : frames.length-1;
                if(input.valueAsNumber!==expected ||
                    link.href!==new URL(`notebooks/${id}.html#result-${id}-${expected}`,document.baseURI).href)
                    throw Error(`wrong link for ${id} at ${innerWidth}px: ${link.href}`);
                control.click();
                if (input.value!=='0' || control.textContent!=='Pause') throw Error('play '+id);
                for (let i=0;i<frames.length;i++) {
                    input.value=i;input.dispatchEvent(new Event('input'));
                    await img.decode();
                    if(img.alt!==frames[i][0] || await (await fetch(img.src)).text()!==frames[i][1])
                        throw Error('wrong frame '+id+' '+i);
                    if(link.hash!==`#result-${id}-${i}`) throw Error('stale result link '+id+' '+i);
                }
                if(control.textContent!=='Replay') throw Error('missing Replay for '+id);
                if(card.scrollWidth>card.clientWidth)
                    throw Error(`${id} chart is ${card.scrollWidth}px wide in a ${card.clientWidth}px card`);
                if (id==='calibration-gap') {
                    if (card.querySelector('[data-lab]')) throw Error('unexpected 3D model');
                    return [id,card.querySelector('a').getAttribute('href')];
                }
                card.querySelector('[data-lab]').click();await frame();
                const selected=el('modelSelect').value;
                if(el('modelBook').hidden || el('modelBook').href!==card.querySelector('a').href)
                    throw Error('missing return link for '+id);
                el('closeModels').click();await frame();await frame();
                return [selected,card.querySelector('a').getAttribute('href')];
            ";
            let result = browser.eval(&probe)?;
            ensure!(
                result == json!([id, format!("notebooks/{id}.html")]),
                "wrong notebook links: {result}"
            );
        }
    }
    Ok(())
}

fn check_benchmarks(browser: &mut Browser, url: &str) -> Result<()> {
    let link = browser.eval(
        "const menu=el('workload');
         menu.value='digits';menu.dispatchEvent(new Event('change'));
         if (el('comparison').hidden || menu.length!==7 || el('pairedRows').rows.length!==4 ||
             !el('pairedInfo').textContent.includes('Accuracy')) throw Error('home comparison');
         return el('compareLink').href",
    )?;
    ensure!(
        link == format!("{url}benchmarks/experiments.html#digits"),
        "benchmark link: {link}"
    );
    browser.open(link.as_str().unwrap())?;
    for width in [1280, 390] {
        browser.resize(width, 900, 1.)?;
        let ok = browser.eval(
            "const end=performance.now()+5000;
             while(!el('pairs').children.length && performance.now()<end) await frame();
             const select=el('experiment'), menu=el('metrics');
             if (select.value!=='digits' || !el('agreement').textContent.startsWith('Label agreement') ||
                 menu.children.length!==7) throw Error('benchmark deep link');
             const {experiments}=await (await fetch('report.json')).json();
             for (const button of menu.children) {
                 button.click();
                 if (el('measure').textContent!==button.textContent ||
                     el('pairs').children.length!==experiments.length ||
                     document.querySelectorAll('.track i').length!==2*experiments.length)
                     throw Error('benchmark chart '+button.textContent);
             }
             el('spread').open=true;
             for (const [i,c] of experiments.entries()) {
                 el('pairs').children[i].click();
                 const rows=el('performance').rows;
                 if (select.value!==c.case || rows[0].cells[1].textContent!==c.rust.fit.median_ms.toFixed(4) ||
                     rows[6].cells[2].textContent!==c.python.inference.peak_mib.toFixed(2) ||
                     el('quality').rows.length!==c.scores.length || document.documentElement.scrollWidth>innerWidth)
                     throw Error('benchmark readout or overflow: '+c.case);
             }
             select.value='digits';select.dispatchEvent(new Event('change'));
             return el('quality').textContent.includes('Macro F1')",
        )?;
        ensure!(ok == true, "benchmark selector failed at {width}px");
    }
    for file in ["report.csv", "report.json"] {
        let bytes = browser.download(&format!(
            "document.querySelector('a[href=\"{file}\"]').click()"
        ))?;
        ensure!(
            bytes == fs::read(format!("docs/benchmarks/{file}"))?,
            "wrong benchmark download: {file}"
        );
    }
    check_benchatlas(browser, url)?;
    check_atlas_charts(browser, url)?;
    check_curves(browser, url)
}

fn check_atlas_charts(browser: &mut Browser, url: &str) -> Result<()> {
    browser.open(&format!("{url}benchmarks/"))?;
    ensure!(
        browser.eval(
            "const end=performance.now()+8000;
             while(el('dashboard').hidden && performance.now()<end) await frame();
             const last=el('versions').lastElementChild;
             return last?.hasAttribute('aria-current') &&
                 new URL(location.href).searchParams.get('run')===last.querySelector('b').textContent"
        )? == true,
        "Benchmarks should open the latest edition"
    );
    for width in [1280, 320] {
        browser.resize(width, 850, 1.)?;
        browser.open(&format!("{url}benchmarks/?run=v9&case=har-hist"))?;
        let ok = browser.eval(r#"
            const end=performance.now()+8000;
            while(el('dashboard').hidden && performance.now()<end) await frame();
            if(el('dashboard').hidden) throw Error(el('status').textContent);
            const click=selector=>document.querySelector(selector).click();
            const choose=(id,value)=>{
                el(id).value=value;
                el(id).dispatchEvent(new Event('change'));
            };
            const counts=()=>[...document.querySelectorAll('.wins b')].map(b=>b.textContent).join();
            const tiles=()=>[...document.querySelectorAll('.tiles')].map(t=>t.querySelectorAll('.win').length).join();
            const fits=[...document.querySelectorAll('#quartiles b')].map(b=>b.textContent);
            if(counts()!=='47,51,64,14' || fits.join()!=='0.811×,1.28×,4.46×' ||
               tiles()!==counts() || !el('intro').textContent.includes('58 of 71') ||
               !el('intro').textContent.includes('In 31 of those') || el('reportBody').childElementCount ||
               el('pick').value!=='har-hist' || el('variant').value!=='har-hist' || el('index').rows.length!==71 ||
               el('whiskers').querySelectorAll('.outlier').length!==14 ||
               document.documentElement.scrollWidth>innerWidth)
                throw Error('v9 training distribution or deep link');
            click('.tiles [data-case="energy-ridge-fold3"]');
            if(el('pick').value!=='energy-ridge-fold3' || el('variant').value!==el('pick').value ||
               el('counts').querySelectorAll('[data-active]').length!==4)
                throw Error('tile did not select the same fold in all panels');
            el('ranked').dispatchEvent(new KeyboardEvent('keydown',{key:'End'}));
            if(el('pick').value!=='taxi-ridge' || !el('timed').href.endsWith('case=taxi-ridge#spread'))
                throw Error('wrong highest ratio case');
            click('[data-clock=cpu]');
            click('[data-view=bars]');
            const reduced=matchMedia('(prefers-reduced-motion: reduce)').matches;
            if(!!el('ranked').querySelector('svg[data-moving]')===reduced)
                throw Error('chart ignored the motion preference');
            if(counts()!=='45,50,64,14' || tiles()!==counts() || el('clock').value!=='cpu' ||
               el('counts').querySelectorAll('.shared').length!==4 || el('ranked').querySelectorAll('rect').length!==69 ||
               el('leaders').firstElementChild.dataset.case!=='har-hist')
                throw Error('wrong CPU ranking or shared replay included');
            const bar=el('ranked').querySelector('rect');
            const start=bar.getAttribute('height');
            el('ranked').dispatchEvent(new KeyboardEvent('keydown',{key:'Home'}));
            if(el('ranked').querySelector('[data-moving]') || el('pick').value!=='ames-ridge' ||
               (!reduced && bar.getAttribute('height')===start))
                throw Error('keyboard navigation did not settle the chart');
            click('[data-metric=rss]');
            choose('memoryScope','queryRSS');
            if(el('leaders').firstElementChild.dataset.case!=='mnist-cluster-pixels')
                throw Error('wrong query increase leader');
            click('[data-metric=quality]');
            if(el('scores').children.length!==71 || el('scores').querySelectorAll('.loss').length!==13)
                throw Error('score directions');
            choose('reference','baseline');
            choose('filter','quality');
            if(el('index').rows.length!==1 || el('index').querySelector('a').dataset.case!=='energy-ridge-fold3')
                throw Error('wrong quality filter for historical Rust');
            choose('pick','electricity-online-history');
            if(counts()!=='60,59,39,0' || !el('curveTitle').textContent.includes('replay') ||
               el('batches').max!=='2' || document.documentElement.scrollWidth>innerWidth)
                throw Error('wrong v9 replay');

            const versions=[...el('versions').children];
            el('history').open=true;
            const until=performance.now()+15000;
            while(el('history').querySelector('table').hidden && performance.now()<until) await frame();
            if(versions.length<9 || el('historyRows').rows.length!==versions.length ||
               el('historyRows').textContent.includes('failed') || !el('permalink').href.endsWith('#history'))
                throw Error('missing verified case history');
            el('history').open=false;
            choose('filter','all');
            choose('reference','sklearn');
            click('[data-metric=fit]');
            click('[data-clock=elapsed]');
            for(const [i,a] of versions.entries()) {
                a.click();
                while(el('dashboard').hasAttribute('aria-busy') && performance.now()<until) await frame();
                const number=i+1, run='v'+number, n=number===1?70:71;
                const raw=new URL(el('timed').href).searchParams;
                if(!a.hasAttribute('aria-current') || el('pick').value!=='electricity-online-history' ||
                   raw.get('run')!==run || raw.get('case')!==el('pick').value ||
                   el('variant').value!==el('pick').value || tiles()!==counts() ||
                   (raw.get('vs')||'sklearn')!=='sklearn' || el('cpu').disabled!==(number<6) ||
                   el('issues').hidden!==(number!==9) || el('index').rows.length!==n ||
                   a.querySelector('span').textContent!==counts().split(',')[0]+'/'+n ||
                   el('ranked').querySelectorAll('rect').length!==n ||
                   el('batches').max!==(i?'2':'3') || document.documentElement.scrollWidth>innerWidth)
                    throw Error('wrong coverage, replay or trial link for '+run);
                if(number===1 && counts()!=='29,38,63,13') throw Error('wrong original screen');
                if(number===2 && counts()!=='39,35,62,14') throw Error('v2 charts must include Taxi');
                if(number===7) {
                    choose('reference','baseline');
                    click('[data-metric=rss]');
                    choose('memoryScope','queryRSS');
                    if(el('unscaled').children.length!==2 || el('ranked').querySelectorAll('rect').length!==67 ||
                       /NaN|Infinity/.test(el('ranked').innerHTML)) throw Error('zero RSS on a log scale');
                    choose('reference','sklearn');
                    click('[data-metric=fit]');
                }
            }
            return true;
        "#)?;
        ensure!(ok == true, "BenchAtlas charts failed at {width}px");
    }
    println!(
        "Verified every BenchAtlas edition, chart history, outcome tiles and motion at 1280 and 320 px"
    );
    Ok(())
}

#[test]
#[ignore = "requires Chrome; replays the BenchAtlas recordings without datasets"]
fn benchatlas_study() -> Result<()> {
    let url = site::preview(super::root()?.join("docs"), 0)?;
    let mut browser = Browser::launch()?;
    browser.open(&format!("{url}benchmarks/experiments.html"))?;
    check_benchatlas(&mut browser, &url)
}

fn check_benchatlas(browser: &mut Browser, url: &str) -> Result<()> {
    let link = browser.eval("return el('allTrials').href")?;
    ensure!(link == format!("{url}benchmarks/#results"));
    browser.open(link.as_str().unwrap())?;
    let mut verified = 0;
    for width in [1280, 320] {
        browser.resize(width, 850, 1.)?;
        let runs = browser.eval(r#"
             const end=performance.now()+5000;
             while(el('result').hidden && performance.now()<end) await frame();
             if(el('result').hidden) throw Error(el('status').textContent);
             const editions=[...el('run').options].map(o=>o.value).filter(k=>/^v\d+$/.test(k));
             if(editions.length<8) throw Error('missing benchmark editions');
             return [
                 ['screen',70],...editions.map(k=>[k,71]),
                 ['forest',9],['lanes',9],['paths',6],['housing',2],['terms',2],
                 ['gradients',10],['recheck',4],
                 ['binary',5],['softmax',2],['query',5],['blocks',5],['maximum',3],['wide',3],['widecheck',3],['ridge',6],
                 ['bins',7],['scans',7],['histogram',7],['products',5],['bounds',5],['lloyd',5],['quality',13],['paired',4],
             ];
        "#)?;
        // Keep the browser timeout per recording as editions accumulate.
        verified = 0;
        for spec in runs.as_array().context("missing BenchAtlas recordings")? {
            let check = r#"
                 const [run,expected]=RUN_AND_SIZE;
                 const choose=(id,value)=>{
                     el(id).value=value;
                     el(id).dispatchEvent(new Event('change'));
                 };
                 choose('run',run);
                 const deadline=performance.now()+5000;
                 while(el('reference').disabled && performance.now()<deadline) await frame();
                 if(el('reference').disabled || el('run').value!==run) throw Error(el('status').textContent);
                 const version=/^v\d+$/.test(run)?Number(run.slice(1)):run==='screen'?1:0;
                 choose('reference',version?'sklearn':'baseline');
                 const screen={
                     v9:['mnist-cluster-pixels','c0b779a6','47,51,64,14',31,52,35,'cancer-extra','v8',26,29,'ieee-linear',32],
                     v8:['arxiv-ridge_class','164035a9','45,53,65,14',29,46,29,'cover-linear','v7',27,33,'mnist-cluster-pixels',30],
                     v7:['fraud-hist','bb63a3ca','45,54,63,14',33,34,19,'cover-linear','v6',24,29,'cover-linear'],
                     v6:['bank-hist','bf95fd5e','44,50,65,14',29,45,29,'har-linear','v5',25,28,'fraud-hist'],
                     v5:['santander-linear','58fdd635','46,45,66,14',28,55,38,'har-linear','v4',21,24],
                     v4:['cover-linear','66cd9b51','39,45,64,14',24,47,32,'har-linear','v3',20,25],
                     v3:['mnist-cluster-pixels','0403547d','41,42,64,14',25,40,32,'concrete-hist'],
                 }[run];
                 const example=screen?.[0] ?? (version===2?'taxi-ridge':null);
                 if(example) {
                     choose('dataset',example.split('-')[0]);
                     choose('variant',example);
                 }
                 if(el('counts').querySelectorAll('button').length!==4*expected ||
                    el('report').hidden!==!version || el('markdown').hidden!==!version)
                     throw Error(`wrong case matrix or report controls for ${run}`);
                 if(version && window.d3) {
                     el('report').open=true;
                     const end=performance.now()+5000;
                     while(!el('report-case') && performance.now()<end) await frame();
                     const ids=[...el('pick').options].flatMap(o=>[o.value,o.value,o.value]);
                     const report=el('report-case');
                     if(!report || !el('reportStatus').textContent.includes(`Archived v${version} `) ||
                        [...report.querySelectorAll('[data-case]')].map(b=>b.dataset.case).join()!==ids.join() ||
                        report.querySelectorAll('[data-active]').length!==3 ||
                        el('markdown').href!==new URL('report.md',el('jsonl').href).href ||
                        !el('replayCommand').textContent.includes(`atlas-v${version}.md`) ||
                        document.documentElement.scrollWidth>innerWidth)
                         throw Error(`wrong ${run} written report: ${el('reportStatus').textContent}`);
                     if(version===9) {
                         report.querySelector('[data-case="energy-ridge-fold3"]').click();
                         if(el('variant').value!=='energy-ridge-fold3' || el('pick').value!==el('variant').value)
                             throw Error('written report lost the selected fold');
                         choose('pick',example);
                     }
                     el('report').open=false;
                 }
                 const priorRun=version>=7?'v'+(version-1):null;
                 if(el('clocks').hidden!==(version<6) || el('memory').hidden!==(version<9) ||
                    el('recurring').hidden!==!priorRun || el('reuse').hidden!==(version<8))
                     throw Error(`wrong CPU summary visibility for ${run}`);
                 if(!el('clocks').hidden) {
                     el('clocks').open=true;
                     const [, ...batch]=(await (await fetch(el('jsonl').href)).text()).trim().split('\n').map(JSON.parse);
                     const rows=batch.filter(r=>r.model!=='online');
                     const previous=priorRun ? (await (await fetch(`../research/benchatlas-${priorRun}/screen.jsonl`)).text())
                        .trim().split('\n').slice(1).map(JSON.parse) : null;
                     const key=r=>[r.name,r.model,r.tag,r.model==='isolation' && r.options.n_estimators].filter(Boolean).join('-');
                     if(previous) el('recurring').open=true;
                     for(const engine of ['baseline','sklearn']) {
                         choose('reference',engine);
                         const links=[];
                         const suffix=engine==='baseline'?'&vs=baseline':'';
                         for(const [i,phase] of ['fit','predict'].entries()) {
                             const wins=field=>new Set(rows.filter(r=>r.trials[0].rust[phase][field]<r.trials[0][engine][phase][field]));
                             const elapsed=wins('median_ms'),cpu=wins('cpu_median_ms');
                             const both=[...cpu].filter(r=>elapsed.has(r));
                             const cells=[...el('clockRows').rows[i].cells].slice(1).map(c=>+c.textContent);
                             if(cells.join()!==[elapsed.size,cpu.size,both.length].join())
                                 throw Error(`wrong ${engine} clock counts for ${phase}`);
                             for(const r of rows) if(cpu.has(r)!==elapsed.has(r))
                                 links.push(`?run=${run}&case=${key(r)}${suffix}`);
                             if(previous) {
                                 choose('gapPhase',phase);
                                 const end=performance.now()+5000;
                                 while(el('recurringNote').textContent.startsWith('Checking') && performance.now()<end) await frame();
                                 const delta=(r,field)=>r.trials[0].rust[phase][field]-r.trials[0][engine][phase][field];
                                 const slower=r=>r.model!=='online' && delta(r,'median_ms')>0 && delta(r,'cpu_median_ms')>0;
                                 const before=new Map(previous.filter(slower).map(r=>[key(r),r]));
                                 const repeated=rows.filter(r=>slower(r) && before.has(key(r)))
                                     .sort((a,b)=>delta(b,'cpu_median_ms')-delta(a,'cpu_median_ms'));
                                 const table=el('recurringTable');
                                 if(table.tBodies.length!==repeated.length || table.hidden!==!repeated.length ||
                                    !el('recurringNote').textContent.includes(`${repeated.length} did so in both.`))
                                     throw Error(`wrong repeated ${phase} gaps against ${engine}`);
                                 repeated.forEach((r,j)=>{
                                     for(const [k,v] of [run,priorRun].entries()) {
                                         const tr=table.tBodies[j].rows[k];
                                         const recorded=k?before.get(key(r)):r;
                                         const shown=['median_ms','cpu_median_ms'].map(field=>
                                             delta(recorded,field).toLocaleString('en-US',{maximumSignificantDigits:6}));
                                         if(tr.querySelector('a').search!==`?run=${v}&case=${key(r)}${suffix}` ||
                                            [...tr.cells].slice(-2).map(c=>c.textContent).join()!==shown.join())
                                             throw Error(`wrong ${v} ${engine} time gap for ${key(r)}`);
                                     }
                                 });
                             }
                         }
                         if(version>=9) {
                             el('memory').open=true;
                             if(el('memoryPrior').textContent!==priorRun || el('memoryCurrent').textContent!==run)
                                 throw Error(`wrong memory table headings for ${run}`);
                             const peak=w=>Math.max(w.fit.peak_mib,w.predict.peak_mib);
                             for(const phase of ['peak','fit','predict']) {
                                 choose('memoryPhase',phase);
                                 const end=performance.now()+5000;
                                 while(el('memoryNote').textContent.startsWith('Checking') && performance.now()<end) await frame();
                                 const amount=w=>phase==='peak'?peak(w):w[phase].peak_mib-w[phase].baseline_mib;
                                 const gap=(r,f=amount)=>f(r.trials[0].rust)-f(r.trials[0][engine]);
                                 const higher=r=>(phase==='peak'||r.model!=='online') && gap(r)>0;
                                 const before=new Map(previous.filter(higher).map(r=>[key(r),r]));
                                 const both=batch.filter(r=>higher(r)&&before.has(key(r))).sort((a,b)=>gap(b)-gap(a));
                                 const shown=el('memoryRows').rows;
                                 let lower=0;
                                 if(shown.length!==both.length || el('memoryTable').hidden!==!both.length)
                                     throw Error(`wrong ${engine} repeated memory count for ${phase}`);
                                 both.forEach((r,i)=>{
                                     const old=before.get(key(r));
                                     const peaks=[gap(old,peak),gap(r,peak)];
                                     const label=Math.max(...peaks)<0?'Lower':Math.min(...peaks)>0?'Higher':'Mixed or tied';
                                     if(label==='Lower') lower++;
                                     if(shown[i].cells[3].textContent!==label)
                                         throw Error(`wrong ${engine} peaks for ${key(r)}`);
                                     [old,r].forEach((item,j)=>{
                                         const link=shown[i].cells[j+1].querySelector('a');
                                         const value=gap(item).toLocaleString('en-US',{maximumSignificantDigits:6});
                                         if(link.search!==`?run=${j?run:priorRun}&case=${key(r)}${suffix}` || link.textContent!==value)
                                             throw Error(`wrong ${engine} ${phase} memory gap for ${key(r)}`);
                                     });
                                 });
                                 if(phase!=='peak' && !el('memoryNote').textContent.includes(`In ${lower} of those`))
                                     throw Error(`wrong lower peak count for ${phase} against ${engine}`);
                             }
                         }
                         if(run==='v8' || run==='v9') {
                             el('reuse').open=true;
                             const end=performance.now()+5000;
                             while(!el('reuseRows').rows.length && performance.now()<end) await frame();
                             const [first,old,python]=run==='v9'
                                 ? ['mnist-cluster-pixels','1,60,61,55,10,61,59,54,100,60,59,54','1,38,39,34,10,39,40,37,100,41,39,36']
                                 : ['arxiv-ridge_class','1,54,60,52,10,52,61,50,100,46,60,44','1,33,38,31,10,33,39,31,100,39,41,35'];
                             const shown=[...el('reuseRows').querySelectorAll('th,td')].map(c=>c.textContent).join();
                             if(shown!==(engine==='baseline'?old:python) ||
                                 el('reusePrior').textContent!==priorRun || el('reuseCurrent').textContent!==run ||
                                 el('reuseCase').options.length!==70 || el('reuseCase').value!==first)
                                 throw Error(`wrong ${engine} projections: ${shown} (${el('reuseNote').textContent}) `+
                                     `case ${el('reuseCase').value} of ${el('reuseCase').options.length} at ${innerWidth}px`);
                             if(run==='v8' && engine==='sklearn') {
                                 const outcomes=()=>[...el('projectionRows').rows].map(r=>r.cells[3].textContent).join();
                                 if(outcomes()!=='Yes,No,No') throw Error('wrong Arxiv projection');
                                 choose('reuseCase','fraud-hist');
                                 if(outcomes()!=='No,No,Yes' || el('variant').value!=='fraud-hist' ||
                                    !el('projectionLink').href.endsWith('?run=v8&case=fraud-hist#reuse'))
                                     throw Error(`wrong Fraud projection ${outcomes()} or link ${el('projectionLink').href}`);
                                 choose('reuseCase','arxiv-ridge_class');
                             }
                         }
                         if([...el('clockDifferences').querySelectorAll('a')].map(a=>a.search).join()!==links.join() ||
                            document.documentElement.scrollWidth>innerWidth)
                             throw Error(`wrong ${engine} single-clock links or overflow`);
                     }
                     el('clocks').open=false;
                     el('memory').open=false;
                     el('recurring').open=false;
                     el('reuse').open=false;
                 }
                 if(screen) {
                     const [first,revision,counts,joint,faster,lower,selected,prior,both,before,slowest='cover-linear',fast=joint]=screen;
                     if(el('reference').value!=='sklearn' || el('variant').value!==first ||
                        !el('measure').textContent.includes(revision) ||
                        !el('jsonl').href.endsWith(`/research/benchatlas-${run}/screen.jsonl`) ||
                        [...el('counts').querySelectorAll('b')].map(b=>parseInt(b.textContent)).join()!==counts)
                         throw Error(`wrong ${run} recording or scikit-learn overview`);
                     if(run==='v4' && el('numbers').rows[1].cells[2].textContent!=='0.631277')
                         throw Error('missing CoverType log loss');
                     el('joint').open=true;
                     const totals=()=>[...el('jointRows').rows[0].cells].map(c=>c.textContent).join();
                     if(el('joint').hidden || totals()!==`All,58/71,${fast},${joint}` ||
                        el('jointCase').options.length!==joint+1 || document.documentElement.scrollWidth>innerWidth)
                         throw Error('wrong joint comparison with scikit-learn');
                     if(prior) {
                         const end=performance.now()+5000;
                         const prefix=`${both} of the ${before} `;
                         while(!el('jointRepeat').textContent.startsWith(prefix) && performance.now()<end) await frame();
                         if(!el('jointRepeat').textContent.startsWith(prefix) ||
                            [...el('jointCase').options].filter(o=>o.text.endsWith(`also ${prior}`)).length!==both ||
                            !el('previousCase').href.endsWith(`?run=${prior}&case=${first}#results`))
                             throw Error(`${run} comparison with the previous screen is missing`);
                     }
                     el('gaps').open=true;
                     choose('gapMetric','fit');
                     if(el('gapRows').rows.length!==5 ||
                        !el('gapRows').rows[0].querySelector(`a[href*="case=${slowest}"]`))
                         throw Error(`wrong order of ${run} fit gaps`);
                     choose('gapMetric','quality');
                     if(el('gapRows').rows.length!==13 || document.documentElement.scrollWidth>innerWidth)
                         throw Error(`invalid ${run} quality gaps`);
                     choose('reference','baseline');
                     if(totals()!==`All,70/71,${faster},${lower}` || el('jointCase').options.length!==lower+1 ||
                        el('jointCase').querySelector('option[value="energy-ridge-fold3"]'))
                         throw Error('wrong joint comparison with historical Rust');
                     choose('jointCase',selected);
                     if(el('variant').value!==selected || !el('share').href.includes(`case=${selected}&vs=baseline`))
                         throw Error('joint case lost the selected comparator');
                     if(prior && !el('previousCase').href.endsWith(`?run=${prior}&case=${selected}&vs=baseline#results`))
                         throw Error('previous screen lost the selected case or comparator');
                     if(el('gapRows').rows.length!==1 ||
                        !el('gapRows').querySelector('a[href*="case=energy-ridge-fold3&vs=baseline"]'))
                         throw Error('wrong historical Rust quality comparison');
                 }
                 if(run==='v2' &&
                    (el('dataset').value!=='taxi' || !el('shape').textContent.includes('2,255,891') ||
                     !el('check').textContent.includes('7.4136 min') ||
                     !el('measure').textContent.includes('b872b275') ||
                     !el('counts').textContent.includes('Prediction quality') ||
                     !el('originalCounts').textContent.includes('38 / 35 / 62 / 14') ||
                     !el('jsonl').href.endsWith('/research/benchatlas-v2/screen.jsonl')))
                     throw Error('the v2 Taxi case or the 70-case comparison is missing');
                 if(run==='terms' && (el('variant').value!=='imdb-nb' ||
                    !el('jsonl').href.endsWith('/research/binary-counts.jsonl') ||
                    !el('check').textContent.includes('output hashes match') || el('calls').rows.length!==21))
                     throw Error('missing binary count comparison');
                 if(run==='forest' || run==='lanes') {
                     const file=run==='forest'?'extra-trees':'forest-lanes';
                     if(el('dataset').value!=='fraud' || !el('check').textContent.includes('output hashes match') ||
                        !el('jsonl').href.endsWith(`/research/${file}.jsonl`) ||
                        (run==='lanes' && (el('calls').rows.length!==21 || el('clockControl').hidden)))
                         throw Error('the Extra Trees recheck is missing');
                     el('gaps').open=true;
                     choose('gapMetric','quality');
                     if(!el('gapTable').hidden) throw Error('identical forest predictions counted as losses');
                     choose('reference','sklearn');
                     if(el('gapTable').hidden || el('gapRows').rows.length!==5 ||
                        !el('gapRows').querySelector('a[href*="case=fraud-extra&vs=sklearn"]') ||
                        document.documentElement.scrollWidth>innerWidth)
                         throw Error('wrong lower-quality forest cases');
                 }
                 if(run==='housing' &&
                    (el('variant').value!=='housing-extra-local' || !el('shape').textContent.includes('11 features') ||
                     !el('numbers').textContent.includes('Response CPU') ||
                     !el('check').textContent.includes('48,165')))
                     throw Error('the Housing recipe, coordinate check or CPU timing is missing');
                 if(run==='gradients' || run==='recheck') {
                     const [first,steps]=run==='gradients' ? ['ieee','108 / 108 / 100'] : ['har','123 / 123 / 111'];
                     if(el('variant').value!==`${first}-linear` || !el('check').textContent.includes(steps) ||
                        !el('check').textContent.includes('output hashes match') || el('calls').rows.length!==21 ||
                        !el('jsonl').href.endsWith(`/research/ordered-${run}.jsonl`))
                         throw Error(`missing logistic solver controls for ${run}`);
                 }
                 if(run==='binary' &&
                    (el('dataset').value!=='santander' || !el('check').textContent.includes('8 / 8 / 8') ||
                     !el('jsonl').href.endsWith('/research/binary-logistic.jsonl')))
                     throw Error('the binary logistic comparison or its solver counts are missing');
                 if(run==='softmax' &&
                    (el('variant').value!=='cover-linear' || !el('check').textContent.includes('188 / 188 / 227') ||
                     el('numbers').rows[1].cells[2].textContent!=='0.631277' || el('calls').rows.length!==21 ||
                     !el('jsonl').href.endsWith('/research/softmax-tiles.jsonl')))
                      throw Error('the CoverType steps, log loss or six-round study is missing');
                 if(run==='query' || run==='blocks') {
                     const control=run==='blocks';
                     const increase=el('numbers').rows[8];
                     if(el('variant').value!=='santander-linear' || !increase.cells[0].textContent.includes('Query increase') ||
                        increase.cells[2].textContent!==(control?'4.43':'4.77') ||
                        el('measure').textContent.includes('same native extension')!==control ||
                        !el('jsonl').href.endsWith(control?'logistic-query-wrappers.jsonl':'logistic-query.jsonl'))
                         throw Error('the logistic query memory or wrapper comparison is missing');
                 }
                 if(run==='maximum' &&
                    (el('variant').value!=='arxiv-ridge_class' || !el('check').textContent.includes('margin change: 0.00e+0') ||
                     !el('check').textContent.includes('output hashes match') || el('calls').rows.length!==21 ||
                     !el('jsonl').href.endsWith('/research/first-maximum.jsonl')))
                     throw Error('the first-maximum study or its margin check is missing');
                 if(run==='wide' || run==='widecheck') {
                     const repeat=run==='widecheck';
                     const increase=[...el('numbers').rows].find(r=>r.cells[0].textContent.startsWith('Query increase'));
                     if(el('variant').value!=='fashion-ridge_class' || !el('measure').textContent.includes('same native extension') ||
                        !el('check').textContent.includes('margin change: 0.00e+0') ||
                        increase.cells[2].textContent!==(repeat?'0.29':'0.32') ||
                        !el('jsonl').href.endsWith(`/research/ridge-query-wide${repeat?'-confirm':''}.jsonl`))
                         throw Error('the wide Ridge study, margin check or query memory is missing');
                 }
                 if(run==='ridge' &&
                    (el('variant').value!=='m5-ridge' || !el('shape').textContent.includes('28 targets') ||
                     !el('check').textContent.includes('Largest change between Rust predictions') ||
                     !el('numbers').textContent.includes('Max solve error') ||
                     !el('jsonl').href.endsWith('/research/ridge-products.jsonl')))
                      throw Error('the M5 forecast or the independent Ridge check is missing');
                 if(run==='paths' &&
                    (el('variant').value!=='shuttle-isolation-seed42-64' || el('calls').rows.length!==21 ||
                     !el('check').textContent.includes('output hashes match') ||
                     !el('check').textContent.includes('with replacement') ||
                     !el('jsonl').href.endsWith('/research/isolation-paths.jsonl')))
                     throw Error('the six-round Isolation Forest comparison is missing');
                 const hist={bins:['fraud-hist','bins'],scans:['bank-hist','scans'],histogram:['housing-hist','training']}[run];
                 if(hist) {
                     const [first,file]=hist;
                     if(el('variant').value!==first || !el('check').textContent.includes('output hashes match') ||
                        el('calls').rows.length!==21 ||
                        !el('jsonl').href.endsWith(`/research/histogram-${file}.jsonl`))
                         throw Error(`the six-round histogram ${file} study is missing`);
                 }
                 if(['lloyd','bounds','products'].includes(run)) {
                     const file={lloyd:'lloyd-tiles',bounds:'lloyd-bounds-confirm',products:'lloyd-products'}[run];
                     if(el('variant').value!=='mnist-cluster-pixels' || !el('check').textContent.includes('30 / 30 / 30') ||
                        !el('check').textContent.includes('identical labels') || el('calls').rows.length!==21 ||
                        !el('jsonl').href.endsWith(`/research/${file}.jsonl`))
                         throw Error(`the ${run} assignment study or its Lloyd steps are missing`);
                 }
                const cases=new Set();
                for(const dataset of el('dataset').options) {
                    choose('dataset',dataset.value);
                    for(const variant of el('variant').options) {
                        choose('variant',variant.value);
                        const key=new URL(el('share').href).searchParams.get('case');
                        const {host,row}=JSON.parse(el('raw').textContent);
                        const chart=new URL(el('chartCase').href||location.href).searchParams;
                        if(el('chartCase').hidden!==!(version && window.d3) || (version &&
                           (chart.get('run')!=='v'+version || chart.get('case')!==key ||
                            (chart.get('vs')||'sklearn')!==el('reference').value ||
                            (window.d3 && el('pick').value!==key))))
                            throw Error(`wrong chart return link for ${run} ${key}`);
                        if(el('clockControl').hidden===Boolean(host.cpu_timer) ||
                           el('csrNote').hidden===(run==='terms'))
                            throw Error(`wrong clock or sparse input controls for ${key}`);
                        if(host.cpu_timer) {
                            el('spread').open=true;
                            const online=row.model==='online';
                            for(const clock of ['cpu','elapsed']) {
                                choose('clock',clock);
                                const cpu=clock==='cpu';
                                const phases=cpu && online ? ['replay'] : ['fit','predict'];
                                const field=cpu?'cpu_trials_ms':'trials_ms';
                                const show=v=>v.toLocaleString('en-US',{maximumSignificantDigits:6});
                                const calls=row.trials.flatMap(t=>Object.entries(t).map(([engine,v])=>{
                                    const entries=phases.map(p=>v[p][field].map(show).join(' · '));
                                    if(run==='terms') for(const part of ['train','query'])
                                        entries.push(engine==='sklearn' ? '—' : v.csr_conversion[part][field].map(show).join(' · '));
                                    return entries;
                                }));
                                if(el('callColumns').cells.length!==calls[0].length+1 ||
                                   !calls.every((values,i)=>values.every((v,j)=>
                                      el('calls').rows[i].cells[j+1].textContent===v)) ||
                                   document.documentElement.scrollWidth>innerWidth)
                                    throw Error(`wrong ${clock} trials for ${key}`);
                            }
                            el('spread').open=false;
                        }
                        if(host.benchmark_version>=5) {
                            const online=row.model==='online';
                            const rows=[...el('numbers').rows];
                            const labels=['Fit peak','Before fit','Fit increase','Query peak','Before query','Query increase'];
                            const phases=rows.filter(tr=>labels.some(name=>tr.cells[0].textContent.startsWith(name)));
                            if(online) {
                                if(phases.length || !el('check').textContent.includes('share a replay peak'))
                                    throw Error('interleaved updates have one shared memory peak');
                            } else {
                                for(const [i,engine] of ['baseline','rust','sklearn'].entries()) {
                                    const values=['fit','predict'].flatMap(p=>{
                                        const series=field=>row.trials.map(t=>t[engine][p][field]).sort((a,b)=>a-b);
                                        const middle=xs=>(xs[(xs.length-1)>>1]+xs[xs.length>>1])/2;
                                        return [series('peak_mib').at(-1),middle(series('baseline_mib')),middle(series('extra_mib'))];
                                    });
                                    if(phases.length!==6 || phases.some((tr,j)=>!tr.cells[0].textContent.startsWith(labels[j]) ||
                                       tr.cells[i+1].textContent!==values[j].toFixed(2)))
                                        throw Error(`wrong memory breakdown: ${key} ${engine}`);
                                }
                            }
                        }
                        const score=Number(el('numbers').rows[0].cells[2].textContent.replaceAll(',',''));
                        const expectedScore=row.quality.rust.score;
                        if(key!==variant.value || row.name!==dataset.value ||
                           Math.abs(score-expectedScore)>Math.max(0.0000005,Math.abs(expectedScore)*5e-6) ||
                           [...el('numbers').querySelectorAll('td')].some(c=>c.scrollWidth>c.clientWidth+1) ||
                           /undefined|NaN/.test(el('result').textContent) ||
                           document.documentElement.scrollWidth>innerWidth)
                            throw Error(`invalid ${run} case ${key} at ${innerWidth}px`);
                        cases.add(key);
                    }
                }
                const csv=await (await fetch(el('csv').href)).text();
                if(cases.size!==expected || csv.trim().split('\n').length!==1+3*expected)
                    throw Error('missing BenchAtlas results: '+run);
                if(version>=5 && ((csv.match(/,shared_replay,,,,/g)||[]).length!==6 ||
                   (csv.match(/,per_phase,/g)||[]).length!==207))
                    throw Error(`wrong memory scope in the ${run} CSV`);
                if(version>=6) {
                    const [header,...rows]=csv.trim().split(/\r?\n/);
                    if(!header.endsWith(',fit_cpu_ms,response_cpu_ms,replay_cpu_ms') ||
                       rows.some(line=>{
                           const [fit,query,replay]=line.split(',').slice(-3);
                           return line.includes(',shared_replay,') ? fit || query || !(+replay>0)
                                                                   : !(+fit>0 && +query>0) || replay;
                        })) throw Error(`wrong CPU scope in the ${run} CSV`);
                }
                return cases.size;
            "#.replace("RUN_AND_SIZE", &spec.to_string());
            verified += browser
                .eval(&check)?
                .as_u64()
                .context("missing trial count")?;
        }
    }
    let share = browser.eval(
        "el('dataset').value='news';el('dataset').dispatchEvent(new Event('change'));
         el('reference').value='sklearn';el('reference').dispatchEvent(new Event('change'));
         return el('share').href",
    )?;
    browser.open(share.as_str().context("missing BenchAtlas link")?)?;
    ensure!(
        browser.eval(
            "const end=performance.now()+5000;
             while(el('result').hidden && performance.now()<end) await frame();
             return el('run').value==='paired' && el('dataset').value==='news' &&
                 el('reference').value==='sklearn' && el('comparison').textContent.includes('vs scikit-learn') &&
                 el('calls').rows.length===15 && el('share').href===location.href"
        )? == true,
        "the shared News link lost its paired trials"
    );
    // The legacy URL immediately replaces its document. Keep the test's
    // execution context alive across both navigations.
    ensure!(
        browser.eval(r#"
             for (const [query,run,key,other] of [
                 ['case=fraud-extra','screen','fraud-extra','baseline'],
                 ['run=v9','v9','mnist-cluster-pixels','sklearn']
             ]) {
                 const view=document.createElement('iframe');
                 view.src=`benchatlas.html?${query}#results`;
                 document.body.append(view);
                 const get=id=>view.contentDocument?.getElementById(id);
                 const end=performance.now()+5000;
                 while(get('result')?.hidden!==false && performance.now()<end) await frame();
                 const target=view.contentWindow.location;
                 if(target.pathname!==location.pathname || target.hash!=='#results' ||
                    get('run')?.value!==run || get('variant').value!==key || get('reference').value!==other)
                     throw Error(`legacy link lost its recording or case: ${query}`);
                 view.remove();
             }
             return true
        "#)? == true,
        "legacy BenchAtlas links must open the unified report"
    );
    println!("Verified {verified} BenchAtlas cases at 1280 and 320 px and paired and legacy links");
    Ok(())
}

#[test]
#[ignore = "requires Chrome; reads the two archived JSONL workload curves"]
fn workload_curves() -> Result<()> {
    let url = site::preview(super::root()?.join("docs"), 0)?;
    check_curves(&mut Browser::launch()?, &url)
}

fn check_curves(browser: &mut Browser, url: &str) -> Result<()> {
    browser.open(&format!("{url}benchmarks/experiments.html#digits"))?;
    let link = browser.eval(
        "const end=performance.now()+5000;
         while(el('curves').hidden && performance.now()<end) await frame();
         return el('curves').querySelector('a').href",
    )?;
    ensure!(
        link == format!("{url}benchmarks/curves.html?model=digits"),
        "missing link to the measured digits workloads"
    );
    browser.open(link.as_str().unwrap())?;
    let mut share = Value::Null;
    for width in [1280, 320] {
        browser.resize(width, 850, 1.)?;
        share = browser.eval(r#"
            const end=performance.now()+5000;
            while(el('lab').hidden && performance.now()<end) await frame();
            if(el('lab').hidden) throw Error(el('status').textContent);
            const choose=(id,value)=>{
                el(id).value=value;
                el(id).dispatchEvent(new Event(id==='count' ? 'input' : 'change'));
            };
            const answer=()=>el('projection').value;
            choose('model','digits');choose('engine','default');choose('count',1);
            const one=n=>el('curve').querySelector(`input[value="${n}"]`).click();
            one(1);
            if(!answer().endsWith(' less.')) throw Error('single query: '+answer());
            one(32);
            if(!answer().endsWith(' more.')) throw Error('query batch: '+answer());
            choose('count',0);
            if(!answer().endsWith(' less.')) throw Error('fit only: '+answer());
            document.querySelector('#lab details').open=true;
            const seen=new Set();
            for(const model of el('model').options) {
                choose('model',model.value);
                for(const matrix of el('matrix').options) {
                    choose('matrix',matrix.value);
                    for(const engine of el('engine').options) {
                        choose('engine',engine.value);
                        for(const batch of el('curve').querySelectorAll('input')) {
                            batch.click();
                            const params=new URL(el('share').href).searchParams;
                            if(params.get('fixture')!==el('digest').textContent ||
                               params.get('engine')!==engine.value || params.get('model')!==model.value ||
                               el('values').rows.length<7 || document.documentElement.scrollWidth>innerWidth ||
                               /undefined|NaN/.test(el('lab').textContent))
                                throw Error(`wrong comparison or overflow: ${model.value} ${matrix.value} ${batch.value} at ${innerWidth}`);
                            seen.add(params.get('fixture')+engine.value);
                        }
                    }
                }
            }
            if(seen.size!==62) throw Error('missing comparisons: '+seen.size);
            choose('model','logistic');choose('matrix','8,192 × 64');choose('engine','sklearn');
            one(4096);
            if(!el('crossing').textContent.includes('no break-even')) throw Error('unexpected crossover');
            one(32);choose('count',73);
            if(!answer().endsWith(' more.')) throw Error('early crossover');
            choose('count',1.5);
            if(el('share').hasAttribute('href')) throw Error('shared a fractional batch');
            choose('count',74);
            if(!answer().endsWith(' less.')) throw Error('missed crossover');
            return el('share').href;
        "#)?;
    }
    let link = share.as_str().context("missing workload permalink")?;
    browser.open(link)?;
    ensure!(
        browser.eval(
            "const end=performance.now()+5000;
             while(el('lab').hidden && performance.now()<end) await frame();
             return el('share').href===location.href && el('projection').value.endsWith(' less.')"
        )? == true,
        "workload permalink lost a parameter"
    );
    browser.open(&link.replace("aa2865e", "0000000"))?;
    ensure!(
        browser.eval(
            "const end=performance.now()+5000;
             while(el('status').textContent.startsWith('Checking') && performance.now()<end) await frame();
             return el('lab').hidden && el('status').textContent.includes('unavailable')"
        )? == true,
        "unknown revision was silently substituted"
    );
    println!(
        "Verified 62 paired workload settings and the 73/74 batch crossover at 1280 and 320 px"
    );
    Ok(())
}

#[test]
#[ignore = "requires Chrome; runs directly against docs without staging the full site"]
fn evidence_viewer() -> Result<()> {
    let url = site::preview(super::root()?.join("docs"), 0)?;
    check_evidence(&mut Browser::launch()?, &url)
}

fn check_operation_link(browser: &mut Browser, url: &str, expected: &str) -> Result<()> {
    browser.open(url)?;
    let response = browser.eval(
        "const end=performance.now()+5000;
         const response=()=>document.querySelector('details[open] .record')?.textContent;
         while((!response() || response().startsWith('Loading')) && performance.now()<end) await frame();
         return response()",
    )?;
    ensure!(
        response.as_str().is_some_and(|s| s.contains(expected)),
        "expected {expected:?} at {url}, got {:?}",
        response
            .as_str()
            .unwrap_or_default()
            .chars()
            .take(140)
            .collect::<String>()
    );
    Ok(())
}

fn check_report_recovery(browser: &mut Browser) -> Result<()> {
    browser.eval(r#"
        const until = async (check, where) => {
            const end=performance.now()+5000;
            while(!check() && performance.now()<end) await frame();
            if(!check()) throw Error(where);
        };
        const rows=[...el('cards').querySelectorAll('details[data-revision^="a818efc"]')];
        const [a,b]=rows.filter(d=>d.dataset.model==='linear_model.RidgeClassifier');
        const forest=rows.find(d=>d.querySelector('summary').textContent.includes('stochastic'));
        const original=window.fetch;
        let attempts=0, trees=0;
        window.fetch=async (path,...args) => {
            if(path==='runs/operations-a818efc.json') {
                if(++attempts===1) return new Response('',{status:503});
                if(attempts===2) return new Response('{}');
            }
            if(path==='../profiles/forest-votes.json' && ++trees===1) throw TypeError('offline');
            return original(path,...args);
        };
        const failed = node => node.querySelector('.record [role=status] button');
        const loaded = node => node.querySelector('.record tbody tr');
        try {
            a.open=true;
            await until(()=>a.textContent.includes('503'),'missing HTTP diagnostic');
            b.open=true;
            await until(()=>b.textContent.includes('SHA-256 differs') || b.textContent.includes('503'),
                        'missing archive diagnostic');
            if(attempts!==2 || !b.textContent.includes('SHA-256 differs') || loaded(a) || loaded(b))
                throw Error('a failed request poisoned another result or unverified output was shown');
            failed(a).click();
            failed(b).click();
            await until(()=>loaded(a) && loaded(b),'shared archive retry');
            forest.open=true;
            await until(()=>failed(forest),'tree replay failure');
            if(forest.querySelectorAll('.record tr.outside').length!==4 || forest.querySelector('.vote-controls'))
                throw Error('optional replay hid the original votes');
            failed(forest).click();
            await until(()=>forest.querySelector('.vote-controls'),'tree replay retry');
            if(attempts!==3 || trees!==2 || !forest.textContent.includes('Rust 1/7, Python 1/7'))
                throw Error('repeated a verified request or loaded the wrong tree replay');
        } finally {
            window.fetch=original;
        }
    "#)?;
    Ok(())
}

// A current index can still point at missing or superseded bytes. Exercise
// the same lazy, digest-checked reads as a reader, once per distinct report.
fn check_archived_outputs(browser: &mut Browser, url: &str) -> Result<()> {
    use std::collections::{BTreeMap, BTreeSet};
    type Panel = (String, String, String, String, bool);

    browser.open(&format!("{url}reliability/"))?;
    let results = browser.eval(r#"
        const end=performance.now()+15000;
        while(!el('cards').children.length && performance.now()<end) await frame();
        const rows=[...el('cards').querySelectorAll('details[data-fixture]')];
        if(!rows.length) throw Error('no operations: '+el('matches').textContent);
        for(const row of rows) row.open=true;
        const pending = row => {
            const record=row.querySelector('.record');
            return record.textContent.startsWith('Loading') ||
                record.querySelector('.votes')?.textContent.startsWith('Checking');
        };
        while(rows.some(pending) && performance.now()<end) await frame();
        return rows.map(row=>{
            const {model,revision,fixture}=row.dataset;
            const panel=row.querySelector('.record');
            const error=panel.querySelector('[role=status] button')?.parentNode;
            if(error || !panel.querySelector('table tbody tr') || pending(row))
                throw Error(`${model} ${revision} ${fixture}: ${(error||panel).textContent.slice(0,200)}`);
            const report=row.querySelector(':scope > a[href^="runs/"]').getAttribute('href');
            return [model,revision,fixture,report,!!panel.querySelector('.votes a[href*="trace="]')];
        });
    "#)?;
    let index = super::root()?.join("docs/reliability/evidence.json");
    let index: Value = serde_json::from_slice(
        &fs::read(&index).with_context(|| format!("reading {}", index.display()))?,
    )?;
    let panels: Vec<Panel> = serde_json::from_value(results)?;
    let mut expected = BTreeMap::new();
    for row in index["estimators"]
        .as_array()
        .context("missing inventory")?
    {
        let module = row["module"].as_str().context("missing module")?;
        let name = row["name"].as_str().context("missing estimator name")?;
        for op in row["operations"].as_array().into_iter().flatten() {
            let report = op["report"]
                .as_str()
                .and_then(|s| s.strip_prefix("docs/reliability/"))
                .context("unexpected report path")?;
            let key = (
                format!("{module}.{name}"),
                op["revision"].as_str().context("missing revision")?,
                op["fixture_sha256"].as_str().context("missing fixture")?,
            );
            let replay = !op["forest_replay"].is_null();
            ensure!(
                expected.insert(key, (report, replay)).is_none(),
                "ambiguous operation link"
            );
        }
    }
    let count = expected.len();
    let mut reports = BTreeSet::new();
    for (model, revision, fixture, report, replay) in &panels {
        let actual = expected.remove(&(model.clone(), revision, fixture));
        ensure!(
            actual == Some((report.as_str(), *replay)),
            "wrong archive or replay for {model} {revision} {fixture}"
        );
        reports.insert(report);
    }
    ensure!(
        expected.is_empty(),
        "missing operation panels: {:?}",
        expected.keys().next()
    );
    println!(
        "Opened {count} operation panels from {} reports and checked the linked tree replays",
        reports.len()
    );
    Ok(())
}

fn check_evidence(browser: &mut Browser, url: &str) -> Result<()> {
    browser.open(&format!("{url}reliability/"))?;
    let links = browser.eval(r#"
        const end = performance.now() + 5000;
        while(!el('cards').children.length && performance.now()<end) await frame();
        if(el('total').textContent !== '207' || el('cards').children.length !== 207)
            throw Error('missing evidence inventory: '+el('matches').textContent);
        const paths = new Set(Array.from(document.links, link => link.href));
        for (const path of paths) {
            const u = new URL(path);
            if (u.origin === location.origin) {
                if (!(await fetch(u, {method:'HEAD'})).ok) throw Error('missing '+path);
            } else if (!/^https:\/\/github\.com\/dmoliveira\/scikit-learn-in-rust\/blob\/(main\/|[a-f0-9]{40}\/benchmarks\/operations\.py$)/.test(path)) {
                throw Error('unexpected evidence link '+path);
            }
        }
        return paths.size;
    "#)?;
    check_report_recovery(browser)?;
    let mut coverage = Value::Null;
    for width in [1280, 390, 320] {
        browser.resize(width, 900, 1.)?;
        let counts = browser.eval(r#"
            const filter = (id, value) => {el(id).value=value; el(id).dispatchEvent(new Event('input'))};
            filter('module',''); filter('status',''); filter('search','MNIST');
            const cards=el('cards');
            if(cards.children.length!==3) throw Error('dataset filter');
            filter('status','passed'); filter('module','neural_network');
            if(cards.children.length!==1 || !cards.textContent.includes('MLPClassifier'))
                throw Error('combined filters');
            for(const detail of cards.querySelectorAll('details')) detail.open=true;
            await frame();
            const table = cards.querySelector('table.quality');
            if(!table?.caption || !table.querySelector('th[scope=row]') || !table.textContent.includes('Macro F1'))
                throw Error('missing quality table or score');
            if(!cards.textContent.includes('Peak MiB') || !cards.textContent.includes('Extra MiB'))
                throw Error('missing phase-specific memory');
            if(!cards.textContent.includes('cargo xtask benchmark mnist-mlp') ||
               !cards.querySelector('a[href="runs/mnist-mlp.json"]'))
                throw Error('missing benchmark command or raw report');
            if(document.documentElement.scrollWidth>innerWidth) {
                const outside = [...document.querySelectorAll('body *')].filter(node =>
                    !node.closest('.table-wrap') && node.getBoundingClientRect().right>innerWidth);
                throw Error(`evidence overflow at ${innerWidth}px: ${outside.slice(0,5).map(node=>node.outerHTML.slice(0,90))}`);
            }
            filter('module','');filter('status','');filter('search','higgs');
            if(cards.querySelectorAll('a[href^="runs/higgs"]').length!==6 || cards.textContent.includes('SUSY'))
                throw Error('scaling series filter');
            filter('scope','archived check');
            for(const [name,kind,rows,revision] of [
                ['Binarizer','Stateless transform',32771,'a9b1f6cb'],
                ['Normalizer','Stateless transform',32771,'a9b1f6cb'],
                ['MultiLabelBinarizer','Declared vocabulary',32769,'d226b46e'],
            ]) {
                filter('search',`preprocessing.${name}`);
                const detail=cards.querySelector('details');
                if(cards.children.length!==1 || !detail?.textContent.includes(kind) ||
                   !detail.textContent.includes(`Input rows: ${rows}`) || detail.textContent.includes('Training rows') ||
                   !detail.textContent.includes(`Source revision: ${revision}`))
                    throw Error(`incorrect row transform evidence: ${name}`);
                detail.open=true;
                await frame();
                if(document.documentElement.scrollWidth>innerWidth) throw Error('row check overflow');
            }
            filter('search','RidgeClassifier'); filter('scope','directly compared');
            const standalone=cards.querySelector('[data-model="linear_model.RidgeClassifier"]')?.closest('article');
            if(cards.children.length !== 2 || !['Pipeline','Direct · difficult','Fixture SHA-256',
                'decision_function','scikit-learn 1.10.0'].every(s=>standalone?.textContent.includes(s)))
                throw Error('missing standalone or composition evidence');
            for(const detail of cards.querySelectorAll('details')) detail.open=true;
            await frame();
            if(document.documentElement.scrollWidth>innerWidth) throw Error('operation evidence overflow');
            filter('scope','known difference'); filter('search','RandomForestClassifier');
            if(!cards.textContent.includes('bootstrap')) throw Error('missing seeded discrepancy');
            const stochastic=[...cards.querySelectorAll('details[data-fixture]')].find(
                node=>node.querySelector('summary').textContent.includes('stochastic'));
            stochastic.open=true;
            const end=performance.now()+5000;
            while(!stochastic.querySelector('.record table') && performance.now()<end) await frame();
            if(stochastic.querySelectorAll('tr.outside').length!==4 ||
               !stochastic.textContent.includes('Probability · query 2, class 3') ||
               !stochastic.textContent.includes('n_estimators') ||
               document.documentElement.scrollWidth>innerWidth) throw Error('incorrect forest detail');
            while(!stochastic.querySelector('.vote-controls') && performance.now()<end) await frame();
            const votes=stochastic.querySelector('.votes');
            if(!votes?.querySelector('details')) throw Error('missing recorded trees: '+votes?.textContent);
            votes.querySelector('details').open=true;
            const [query,counts]=votes.querySelectorAll('select');
            const controls=[
                ['own', [[1,1,2],[2,3,3],[7,6,1]]],
                ['sklearn', [[0,1,1],[3,3,2],[6,6,2]]],
                ['rust', [[1,2,1],[2,2,0],[7,7,0]]]
            ];
            for(const [source,results] of controls) {
                counts.value=source; counts.dispatchEvent(new Event('change'));
                for(const [q,[a,b,changed]] of results.entries()) {
                    query.value=String(q+1);query.dispatchEvent(new Event('change'));
                    const rows=[...votes.querySelectorAll('tbody tr')];
                    const positive=i=>rows.filter(tr=>tr.cells[i].textContent==='41').length;
                    if(rows.length!==7 || positive(1)!==a || positive(2)!==b ||
                       votes.querySelectorAll('tr.changed-vote').length!==changed ||
                       !votes.textContent.includes(`Rust ${a}/7, Python ${b}/7`) ||
                       document.documentElement.scrollWidth>innerWidth)
                        throw Error(`incorrect votes: ${source}, query ${q+1}`);
                }
            }
            filter('scope','');
            filter('search','decision_function');
            if(cards.children.length!==2 || !['RidgeClassifier','LinearSVC'].every(name=>cards.textContent.includes(name)))
                throw Error('operation filter');
            filter('search','TfidfVectorizer');
            const tfidf = [...cards.querySelectorAll('details[data-fixture]')].find(node=>
                node.textContent.includes('--fixture') && node.querySelector('summary').textContent.includes('difficult'));
            tfidf.open=true;
            const deadline=performance.now()+5000;
            while (!tfidf.querySelector('.record table') && performance.now()<deadline) await frame();
            if (!tfidf.textContent.includes('IDF · sky') || !tfidf.textContent.includes('CSR offset 3')
                || !tfidf.textContent.includes('Transform · query 3, rain') ||
                tfidf.querySelector('.outside') || document.documentElement.scrollWidth>innerWidth)
                throw Error('missing sparse output details');
            filter('search','reject ');
            const invalid=[...cards.querySelectorAll('details[data-fixture]')];
            for(const node of invalid) node.open=true;
            const limit=performance.now()+5000;
            while(!invalid.every(d=>d.querySelector('.record table')) && performance.now()<limit) await frame();
            const checks=invalid.filter(d=>d.textContent.includes('Checked call:'));
            const revisions=[...el('revision').options].slice(1).map(o=>o.value);
            const legacy=['f9bf942','e91f7e1','69aa35b','d5a4ec1'];
            const previous=[...legacy,'ab9c0a3','dc69065','ab7a597','d4599b3'];
            const sparse=rev=>!previous.some(id=>rev.startsWith(id));
            const text=rev=>sparse(rev) && !rev.startsWith('a818efc');
            const bayes=rev=>text(rev) && !rev.startsWith('327ad62');
            const mlp=rev=>bayes(rev) && !rev.startsWith('07f7910');
            const svm=rev=>mlp(rev) && !['5d5d67c','e246193'].some(id=>rev.startsWith(id));
            const searches=rev=>svm(rev) && !rev.startsWith('4b44bc8');
            const slopes=rev=>searches(rev) && !rev.startsWith('a8136a9');
            const supports=rev=>slopes(rev) && !['fc56490','f128103'].some(id=>rev.startsWith(id));
            const tube=rev=>supports(rev) && !rev.startsWith('6da7e9b');
            const learned=rev=>tube(rev) && !rev.startsWith('f5f2ec3');
            const direct=rev=>learned(rev)?27:tube(rev)?26:supports(rev)?25:slopes(rev)?24:searches(rev)?23:svm(rev)?21:mlp(rev)?19:bayes(rev)?17:text(rev)?13:sparse(rev)?11:10;
            if(![...previous,'a818efc','327ad62','07f7910','5d5d67c','e246193','4b44bc8','a8136a9','fc56490','f128103','6da7e9b','f5f2ec3','e9d996c']
                .every(id=>revisions.some(r=>r.startsWith(id))))
                throw Error('missing operation revisions');
            if(cards.children.length!==27 || invalid.length!==revisions.reduce((n,r)=>n+direct(r),0) ||
               !invalid.every(d=>checks.includes(d) || d.textContent.includes('stage and messages were not recorded')))
                throw Error('invalid fixtures lost their revision-specific scope');
            for(const row of checks) {
                const stage=row.querySelector('summary').textContent.split(' →')[0].split(' · ').at(-1);
                if(!row.textContent.includes(`Checked call: ${stage}`) ||
                   !row.textContent.includes(`ValueError at ${stage} (1 = yes)`) ||
                   !row.textContent.includes('Rust: ValueError:') || !row.textContent.includes('Python: ValueError:') ||
                   row.querySelector('.outside') || document.documentElement.scrollWidth>innerWidth)
                    throw Error('incorrect rejection stage: '+row.dataset.model);
            }
            const diagnostic=prefix=>checks.find(row=>row.dataset.model==='impute.SimpleImputer' &&
                row.dataset.revision.startsWith(prefix)).querySelector('.record pre').textContent;
            if(!diagnostic('ab7a597').includes('Rust: ValueError: feature count mismatch') ||
               !['dc69065','d4599b3'].every(id=>diagnostic(id).includes('Rust: ValueError: X has 1 features')))
                throw Error('reused the same diagnostics across revisions');
            filter('search','');
            for(const rev of revisions) {
                filter('scope',''); filter('revision',rev);
                const records=[...cards.querySelectorAll('details[data-fixture]')];
                const current=!legacy.some(id=>rev.startsWith(id));
                const rejected=invalid.filter(node=>node.dataset.revision===rev);
                const models=new Set(rejected.map(node=>node.dataset.model));
                if(models.size!==direct(rev) || models.has('impute.MissingIndicator')!==sparse(rev) ||
                   models.has('feature_extraction.CountVectorizer')!==text(rev) ||
                   models.has('neighbors.NearestCentroid')!==text(rev) ||
                    ['Bernoulli','Multinomial','Complement','Categorical'].some(name=>
                        models.has(`naive_bayes.${name}NB`)!==bayes(rev)) ||
                     ['Classifier','Regressor'].some(name=>models.has(`neural_network.MLP${name}`)!==mlp(rev)) ||
                      ['LinearSVC','LinearSVR'].some(name=>models.has(`svm.${name}`)!==svm(rev)) ||
                       ['Grid','Randomized'].some(name=>models.has(`model_selection.${name}SearchCV`)!==searches(rev)) ||
                    models.has('linear_model.RidgeClassifierCV')!==slopes(rev) ||
                     models.has('svm.OneClassSVM')!==supports(rev) ||
                      models.has('svm.SVR')!==tube(rev) ||
                      models.has('svm.NuSVR')!==learned(rev) ||
                   rejected.some(node=>checks.includes(node)!==current))
                    throw Error('wrong rejection coverage at '+rev);
                if(cards.children.length!==direct(rev)+Number(sparse(rev))+Number(supports(rev)) ||
                   records.some(node=>node.dataset.revision!==rev) ||
                   cards.querySelectorAll('details').length!==records.length ||
                   cards.textContent.includes('Not recorded in this log'))
                    throw Error('mixed historical results at '+rev);
                filter('scope','directly compared');
                if(cards.children.length!==models.size ||
                   cards.querySelector('[data-model="preprocessing.StandardScaler"], [data-model="pipeline.Pipeline"]'))
                    throw Error('pipeline-only path counted as direct evidence at '+rev);
                filter('scope','tested in a pipeline');
                const hasBoth=()=>['svm.OneClassSVM','pipeline.Pipeline'].every(
                    name=>!!cards.querySelector(`[data-model="${name}"]`)===supports(rev));
                const hasTube=()=>!!cards.querySelector('[data-model="svm.SVR"]')===tube(rev) &&
                    !!cards.querySelector('[data-model="svm.NuSVR"]')===learned(rev);
                if(cards.children.length!==(learned(rev)?16:tube(rev)?15:supports(rev)?13:svm(rev)?11:text(rev)?10:sparse(rev)?8:current?7:5) ||
                   !hasBoth() || !hasTube() || !!cards.querySelector('[data-model="model_selection.GridSearchCV"]')!==tube(rev) ||
                   cards.textContent.includes('LinearSVC')!==svm(rev) || cards.textContent.includes('LinearSVR'))
                    throw Error('wrong pipeline scope at '+rev);
                filter('scope','known difference');
                const gap=rev.startsWith('5d5d67c'), splitTie=rev.startsWith('fc56490');
                if(cards.children.length!==(learned(rev)?13:tube(rev)?12:supports(rev)?11:splitTie?10:searches(rev)?9:svm(rev)?7:gap?6:bayes(rev)?5:text(rev)?4:current?3:1) ||
                   !hasBoth() || !hasTube() || !cards.textContent.includes('RandomForestClassifier') ||
                   cards.textContent.includes('RidgeClassifierCV')!==splitTie ||
                   ['GridSearchCV','RandomizedSearchCV'].some(name=>cards.textContent.includes(name)!==searches(rev)) ||
                   ['LinearSVC','OneHotEncoder'].some(name=>cards.textContent.includes(name)!==svm(rev)) ||
                   cards.textContent.includes('MLPRegressor')!==gap ||
                   cards.textContent.includes('ComplementNB')!==bayes(rev) ||
                   cards.textContent.includes('NearestCentroid')!==text(rev))
                    throw Error('wrong known differences at '+rev);
            }
            filter('revision',''); filter('scope','');
            filter('search','KNeighborsClassifier');
            if(!cards.textContent.includes('panel_distance') ||
               !cards.querySelector('a[href^="https://github.com/"]').href.includes('/blob/main/'))
                throw Error('missing neighbor proof or source');
            return {revisions:revisions.length, staged:checks.length};
        "#)?;
        ensure!(
            coverage.is_null() || coverage == counts,
            "evidence coverage changed at {width}px"
        );
        coverage = counts;
    }
    let trace = browser.eval("return document.querySelector('a[href*=\"trace=\"]').href")?;
    let trace = trace.as_str().context("missing tree replay link")?;
    browser.open(trace)?;
    let shared = browser.eval(
        r#"
        const end=performance.now()+5000;
        while(!document.querySelector('.votes details[open]') && performance.now()<end) await frame();
        const votes=document.querySelector('.votes details[open]');
        if(!votes?.textContent.includes('differences cancel') ||
           !votes.querySelector('a[href*="/17c5f355b98d85678710a723c7c01be61be653fc/"]'))
            throw Error('missing independent replay revision or cancelled votes');
        const [query,counts]=votes.querySelectorAll('select');
        query.value='2';counts.value='sklearn';counts.dispatchEvent(new Event('change'));
        return votes.querySelector('a[href*="trace="]').href;
    "#,
    )?;
    browser.open(shared.as_str().context("missing changed vote link")?)?;
    ensure!(
        browser.eval(
            r#"
            const end=performance.now()+5000;
            while(!document.querySelector('.votes details[open]') && performance.now()<end) await frame();
            const votes=document.querySelector('.votes details[open]');
            if(!votes?.textContent.includes('Rust 3/7, Python 3/7')) return false;
            // A cached report is still bound to its digest. A different
            // index entry must not borrow the first entry's verification.
            try {
                await verifiedReport({report:'docs/profiles/forest-votes.json',report_sha256:'0'.repeat(64)});
                throw Error('reused a vote report despite a different digest');
            } catch(error) {
                if(!error.message.includes('SHA-256 differs')) throw error;
            }
            return true;
        "#,
        )? == true,
        "bootstrap intervention lost from permalink"
    );
    let revision = "17c5f355b98d85678710a723c7c01be61be653fc";
    for address in [
        trace.replace(revision, &"0".repeat(40)),
        trace.replace(&format!("&trace={revision}"), ""),
        format!("{trace}&counts=rust"),
        format!("{trace}&query=3"),
    ] {
        browser.open(&address)?;
        ensure!(
            browser.eval(
                r#"
                const end=performance.now()+5000;
                const replay=()=>document.querySelector('.votes');
                while((!replay() || replay().textContent.startsWith('Checking')) && performance.now()<end) await frame();
                return replay()?.textContent.includes('experiment is unavailable') &&
                    !document.querySelector('.vote-controls') &&
                    document.querySelectorAll('.record tr.outside').length===4;
            "#,
            )? == true,
            "invalid tree replay silently fell back or hid the original comparison: {address}"
        );
    }
    let permalink = browser.eval(
        r#"
        el('revision').value='';
        el('search').value='RidgeClassifier';el('search').dispatchEvent(new Event('input'));
        const rows=[...document.querySelectorAll('details[data-fixture]')].filter(
            node=>node.dataset.model==='linear_model.RidgeClassifier' &&
                node.querySelector('summary').textContent.includes('difficult'));
        if (new Set(rows.map(n=>n.dataset.revision)).size !== el('revision').options.length-1)
            throw Error('lost the earlier comparison');
        return rows.find(n=>n.textContent.includes('--fixture')).querySelector('a[href*="fixture="]').href;
    "#,
    )?;
    browser.open(permalink.as_str().context("missing fixture permalink")?)?;
    ensure!(browser.eval(r#"
        const end=performance.now()+5000;
        while(!document.querySelector('details[open] .record table') && performance.now()<end) await frame();
        const panel=document.querySelector('details[open]');
        return panel.querySelectorAll('.record tbody tr').length===19 &&
          panel.dataset.revision===new URLSearchParams(location.search).get('revision') &&
          el('revision').value===panel.dataset.revision &&
          [...document.querySelectorAll('details[data-fixture]')].every(n=>n.dataset.revision===panel.dataset.revision) &&
          panel.textContent.includes('Margin · query 4, class 97') &&
          !panel.querySelector('.outside') && el('cards').children.length===1;
    "#)? == true, "RidgeClassifier permalink did not preserve the result");
    let permalink = permalink.as_str().context("missing fixture permalink")?;
    check_operation_link(
        browser,
        &format!("{permalink}&query=3"),
        "setting is unavailable",
    )?;
    for address in [
        permalink.replace("linear_model.RidgeClassifier", "linear_model.Unavailable"),
        format!("{url}reliability/?model=linear_model.RidgeClassifier&weight=0&query=4"),
    ] {
        browser.open(&address)?;
        ensure!(
            browser.eval(
                "const end=performance.now()+5000;
                 while(!el('cards').children.length && performance.now()<end) await frame();
                 return !document.querySelector('details[open]') &&
                     el('matches').textContent.includes('exact archived result is unavailable')"
            )? == true,
            "incomplete result link fell back at {address}"
        );
    }
    let link = browser.eval("return el('weight-example').href")?;
    browser.open(link.as_str().context("missing weight example")?)?;
    let share = browser.eval(r#"
        const end=performance.now()+5000;
        while(!document.querySelector('.weights select') && performance.now()<end) await frame();
        const panel=document.querySelector('.weights');
        if(!panel) throw Error('missing recorded weight path');
        const [weight, query]=panel.querySelectorAll('select');
        if(weight.value!=='0.000010' || query.value!=='4') throw Error('wrong initial setting');
        const expected=[
            [3,97,41,41], [3,97,41,41], [3,97,41,41], [3,97,41,97],
            [3,97,41,97], [3,97,3,97], [3,97,3,3], [3,97,3,3]
        ];
        panel.querySelector('details').open=true;
        for(const [i, labels] of expected.entries()) {
            weight.selectedIndex=i;
            weight.dispatchEvent(new Event('change'));
            for(const [j, answer] of labels.entries()) {
                query.selectedIndex=j;
                query.dispatchEvent(new Event('change'));
                const rows=[...panel.querySelector('table').tBodies[0].rows];
                for(const [col, winner] of [[1,expected[0][j]],[2,answer],[3,answer]]) {
                    const best=rows.reduce((a,b)=>+a.cells[col].textContent>=+b.cells[col].textContent ? a : b);
                    if(best.cells[0].textContent!==`Class ${winner}`) throw Error('wrong margin order');
                }
                if(!panel.textContent.includes(`Rust ${answer}, Python ${answer}`) ||
                   panel.querySelector('details').querySelectorAll('tbody tr').length!==19 ||
                   document.documentElement.scrollWidth>innerWidth)
                    throw Error(`wrong weight ${weight.value}, query ${query.value}`);
            }
        }
        weight.value='0.000011';weight.dispatchEvent(new Event('change'));
        return panel.querySelector('a').href;
    "#)?;
    let share = share.as_str().context("missing weight path link")?;
    check_operation_link(browser, share, "Rust 97, Python 97")?;
    for address in [
        share.replace("0.000011", "0.000012"),
        format!("{share}&weight=0.000010"),
        format!("{share}&query=1"),
        format!("{share}&counts=own"),
    ] {
        check_operation_link(
            browser,
            &address,
            "requested weight or query is unavailable",
        )?;
    }
    let crossfit = browser.eval("return el('crossfit-example').href")?;
    browser.open(crossfit.as_str().context("missing cross-fit example")?)?;
    let selected = browser.eval(r#"
        const end=performance.now()+5000;
        while(!document.querySelector('.crossfit select') && performance.now()<end) await frame();
        const panel=document.querySelector('.crossfit');
        if(!panel?.textContent.includes('Rust 5.551115123125783e-17, Python 0.'))
            throw Error('lost the rounded ridge intercept');
        const [mode, alpha]=panel.querySelectorAll('select');
        const raw=panel.querySelector('details');
        raw.open=true;
        let link;
        for(const branch of ['Cross-fit','Full']) {
            mode.value=branch;
            for(const [i, expected] of [41,41,41,3,3,3,3].entries()) {
                alpha.selectedIndex=i;
                alpha.dispatchEvent(new Event('change'));
                const rows=panel.querySelector('table').tBodies[0].rows;
                const labels=j=>[...rows].map(row=>row.cells[j].textContent).join(',');
                const changed=branch==='Cross-fit' && [3,4].includes(i);
                const exact=branch==='Full'?'3,41,3,3':`${expected},3,${expected},3`;
                if(labels(1)!==exact || labels(2)!==(changed?'41,3,41,3':exact) || labels(3)!==exact ||
                   panel.querySelectorAll('.changed-vote').length!==(changed?2:0) ||
                   raw.querySelectorAll('.outside').length!==(changed?2:0) ||
                   raw.querySelectorAll('tbody tr').length!==20 ||
                   !panel.textContent.includes('0.33333333333333337') || document.documentElement.scrollWidth>innerWidth)
                    throw Error('wrong binary decision: '+branch+' '+alpha.value);
                if(branch==='Full' && i===4) link=panel.querySelector('a').href;
            }
        }
        return link;
    "#)?;
    let selected = selected.as_str().context("missing fit link")?;
    check_operation_link(browser, selected, "Training column: [0, 0, 1, 1, 0, 0]")?;
    for address in [
        selected.replace("1.0000000000000002", "1.0000000000000004"),
        format!("{selected}&alpha=1"),
        format!("{selected}&training=Cross-fit"),
        format!("{selected}&counts=rust"),
    ] {
        check_operation_link(browser, &address, "requested fit or penalty is unavailable")?;
    }
    check_sparse_readings(browser)?;
    check_centroids(browser)?;
    check_bayes(browser)?;
    check_restarts(browser)?;
    check_margins(browser)?;
    check_searches(browser)?;
    check_ridge_slopes(browser)?;
    check_support_columns(browser)?;
    check_tube(browser, false)?;
    check_tube(browser, true)?;
    check_archived_outputs(browser, url)?;
    println!(
        "Checked {links} evidence links, {} revisions, 32 weight, 14 cross-fit, 6 sparse, 16 centroid, 9 Bayes, 19 MLP, 14 margin, 8 search, 16 Ridge CV, 28 one-class, 78 SVR and 96 NuSVR settings, {} rejection stages, paired outputs and desktop/mobile filters",
        coverage["revisions"], coverage["staged"]
    );
    Ok(())
}

fn check_tube(browser: &mut Browser, learned: bool) -> Result<()> {
    let (example, expected) = if learned {
        ("learned-example", "CSR, ν 1. Half-width: Rust 0, Python 0.")
    } else {
        (
            "tube-example",
            "Selected ε: Rust 0.25, Python 0.25. Refit at 2: Rust 2.25, Python 3.25.",
        )
    };
    let link = browser.eval(&format!("return el('{example}').href"))?;
    let link = link.as_str().context("missing SVR example")?;
    for width in [1280, 320] {
        browser.resize(width, 900, 1.)?;
        check_operation_link(browser, link, expected)?;
        let links = browser.eval(r#"
            const revision=el('revision').value, cards=el('cards');
            const learned=revision.startsWith('e9d996c');
            const [ordinary,shifted,invalid,csr,kernel]=learned?
                ['7ff3f97','fda06b7','8cb710f','f76156e','5837068']:
                ['11a6e57','1859163','1c6d7b7','06d9939','f4deab3'];
            el('search').value='';
            el('search').dispatchEvent(new Event('input'));
            const details=[...cards.querySelectorAll('details[data-fixture]')].filter(
                d=>[ordinary,shifted,invalid,csr,kernel].includes(d.dataset.fixture.slice(0,7)));
            for(const d of details) d.open=true;
            const end=performance.now()+5000;
            while(details.some(d=>!d.querySelector('.record table')) && performance.now()<end) await frame();
            const panels=cards.querySelectorAll(learned?'.nu-svr-tube':'.svr-tube');
            if(details.length!==9 || panels.length!==8 ||
               !details.find(d=>d.dataset.fixture.startsWith(invalid))?.textContent.includes(
                   learned?'Checked call: fit':'Checked call: predict'))
                throw Error('missing SVR evidence');
            const links=new Map(), swaps=[];
            for(const panel of panels) {
                const {model,fixture}=panel.closest('details[data-fixture]').dataset;
                const [mode,setting]=panel.querySelectorAll('select'), raw=panel.querySelector('details');
                const line=fixture.startsWith(ordinary), moved=fixture.startsWith(shifted);
                const grid=!line && !moved, gram=fixture.startsWith(kernel);
                const choices=moved?[null]:learned?(grid?['0.125','0.25','0.5','0.75','1']:['0.5','1']):
                    grid?['2','1','0.25','0']:['0.1','3'];
                const modes=line?['dense','CSR']:grid?['first','fourth','last']:['first','last'];
                const n=learned?(grid?147:line?52:26):(grid?78:line?32:20);
                raw.open=true;
                if(!mode.labels.length || mode.length!==modes.length ||
                   (moved?!!setting:!setting?.labels.length || setting.length!==choices.length) ||
                   raw.querySelectorAll('tbody tr').length!==n ||
                   raw.querySelectorAll('tr.outside').length!==(gram?(learned?23:17):moved?5:0) ||
                   learned && !panel.textContent.includes('reference width is derived'))
                    throw Error('missing SVR controls or outputs');
                for(const value of modes) for(const e of choices) {
                    mode.value=value; mode.dispatchEvent(new Event('change'));
                    if(setting) {setting.value=e; setting.dispatchEvent(new Event('change'))}
                    const expected=i=>{
                        const first=value==='first', python=i===2;
                        const wrong=gram && python && first, late=gram && python && value==='fourth';
                        if(learned) {
                            const nu=Number(e??.5), mass=7*nu/8, full=nu===1;
                            if(!grid) {
                                const id=first && !python?1:0;
                                if(full) return [3,1,0,mass,1/8,0,-.25,1,-.5,2,.75,-1,3];
                                return [3,21/32,21/32,mass,0,id,-.25,id+1,-3/16,id+2,7/16,
                                    ...(first && python?[41/32,1/32]:[-23/32,65/32])];
                            }
                            const trial=nu<.5?[2,0,2-2*mass,mass,0,...(wrong?[4*mass,-4*mass]:[-4*mass,4*mass])]:
                                nu===.5?[3,21/32,21/32,mass,0,...(wrong?[41/32,1/32]:[-23/32,65/32])]:
                                nu===.75?[3,35/64,35/64,mass,0,...(wrong?[47/64,23/64]:[-81/64,151/64])]:
                                [3,1,0,mass,1/8,...(wrong?[1,1]:[-1,3])];
                            const scores=wrong?[-497/1024,-273/256,-3401/4096,-4441/16384,-.25,1,-.25]:
                                [399/1024,175/256,3255/4096,15015/16384,.75,.75,15015/16384];
                            const refit=wrong?19/8:57/32, prediction=wrong?1/8:late?3:2;
                            return trial.concat(scores,[4,0,0,refit,refit-1,-prediction,prediction]);
                        }
                        if(line) return e==='3'?[0,1,1,1,1,1]:[2,1/30,0,-29/45,3,29/45,-1.9,1/30,59/30,3.9];
                        if(moved) {
                            const id=first && !python?1:0;
                            return [3,.75,id,-.25,id+1,-.5,id+2,.75,...(first && python?[.75,.75]:[-1.25,2.75])];
                        }
                        const trial=e==='2'?[0,0,0,0]:e==='1'?[2,.5,...(wrong?[1.5,-.5]:[-.5,1.5])]:
                            e==='0.25'?[3,.75,...(wrong?[.75,.75]:[-1.25,2.75])]:[3,1,...(wrong?[1,1]:[-1,3])];
                        return trial.concat(wrong?[0,-21/16,-9/64,-.25,2,0,0,0,0,0]:
                            [0,11/16,55/64,.75,.25,55/64,5,.25,...(late?[-2.75,3.25]:[-1.75,2.25])]);
                    };
                    for(const i of [1,2]) {
                        const column=[...panel.querySelector('tbody').rows].map(r=>Number(r.cells[i].textContent));
                        const target=expected(i);
                        if(column.length!==target.length || column.some((v,k)=>!(Math.abs(v-target[k])<=(line?1e-14:0))) ||
                           document.documentElement.scrollWidth>innerWidth) throw Error(`wrong SVR ${value} ${e}: ${column}`);
                    }
                    const url=fixture=>new URL('?'+new URLSearchParams({model,revision,fixture,
                        [line?'layout':'zero']:value,...(setting?{[learned?'nu':'epsilon']:e}:{})}),location).href;
                    const [share,swap]=panel.querySelectorAll('a');
                    if(share.href!==url(fixture)) throw Error('wrong SVR share link');
                    if(grid) {
                        const other=new URL(swap.href).searchParams.get('fixture');
                        if(other===fixture || swap.href!==url(other)) throw Error('SVR layout swap lost a setting');
                        swaps.push(swap.href);
                    }
                    links.set(share.href,panel.querySelector('[role=status]').textContent);
                }
            }
            if(links.size!==(learned?96:78) || swaps.length!==(learned?90:72) || swaps.some(url=>!links.has(url)))
                throw Error('unpaired SVR controls');
            return [...links];
        "#)?;
        for (href, status) in serde_json::from_value::<Vec<(String, String)>>(links)? {
            check_operation_link(browser, &href, &status)?;
        }
        let bad_links = if learned {
            [
                link.replace("layout=CSR", "layout=COO"),
                link.replace("&nu=1", ""),
                link.replace("nu=1", "nu=1.0"),
                format!("{link}&zero=first"),
                format!("{link}&nu=0.5"),
                format!("{link}&layout=dense"),
                format!("{link}&epsilon=1"),
            ]
        } else {
            [
                link.replace("zero=fourth", "zero=second"),
                link.replace("&epsilon=0.25", ""),
                link.replace("epsilon=0.25", "epsilon=0.250"),
                format!("{link}&zero=first"),
                format!("{link}&epsilon=1"),
                format!("{link}&layout=CSR"),
                format!("{link}&nu=0.5"),
            ]
        };
        for bad in bad_links {
            check_operation_link(
                browser,
                &bad,
                if learned {
                    "requested NuSVR layout, row position or ν is unavailable"
                } else {
                    "requested SVR layout, row position or ε is unavailable"
                },
            )?;
        }
    }
    Ok(())
}

fn check_support_columns(browser: &mut Browser) -> Result<()> {
    let link = browser.eval("return el('support-example').href")?;
    let link = link.as_str().context("missing one-class example")?;
    for width in [1280, 320] {
        browser.resize(width, 900, 1.)?;
        check_operation_link(browser, link, "Selected ν: Rust 0.5, Python 0.75.")?;
        let links = browser.eval(r#"
            const revision=el('revision').value, cards=el('cards');
            el('search').value='';
            el('search').dispatchEvent(new Event('input'));
            const details=[...cards.querySelectorAll('details[data-model="svm.OneClassSVM"],details[data-model="pipeline.Pipeline"]')];
            for(const card of details) card.open=true;
            const end=performance.now()+5000;
            while(details.some(d=>!d.querySelector('.record table')) && performance.now()<end) await frame();
            const panels=cards.querySelectorAll('.support-columns');
            if(details.length!==7 || panels.length!==6 ||
               !details.some(d=>d.querySelector('.record pre')?.textContent.includes('Checked call: predict')))
                throw Error('incomplete one-class evidence');
            const links=new Map(), swaps=[];
            for(const panel of panels) {
                const {model,fixture}=panel.closest('details[data-fixture]').dataset;
                const [mode,nu]=panel.querySelectorAll('select'), raw=panel.querySelector('details');
                const capped=fixture.startsWith('71c0e25'), gram=fixture.startsWith('1070f96');
                raw.open=true;
                if(!mode.labels.length || (nu && !nu.labels.length) || mode.length!==2 ||
                   raw.querySelectorAll('tbody tr').length!==(nu?50:capped?28:22) ||
                   raw.querySelectorAll('tr.outside').length!==(nu?(gram?14:0):capped?0:7))
                    throw Error('missing support, score or label');
                for(const value of (capped?['dense','CSR']:['first','last'])) {
                    mode.value=value; mode.dispatchEvent(new Event('change'));
                    for(const choice of (nu?['0.75','0.5','0.125']:[null])) {
                        if(nu) {nu.value=choice; nu.dispatchEvent(new Event('change'))}
                        const first=value==='first', lost=gram && first;
                        const column=i=>[...panel.querySelector('tbody').rows].map(r=>+r.cells[i].textContent);
                        const expected=i=>{
                            if(capped) return [1,1,3,1,1.5,1.5,0,-1];
                            if(!nu) return first && i===2 ? [1,.5,2,1,5,6,1,1]
                                : [first?2:1,.5,first?3:2,1,5,5,0,-1];
                            const wrong=lost && i===2;
                            const fit=choice==='0.75'?[18,wrong?-11:-9,-1,-1]:
                                choice==='0.5'?[5,wrong?1:0,wrong?1:-1,1]:[.375,wrong?2.625:.375,1,1];
                            return fit.concat(wrong?[.5,.5,.5,.75,.5,30,-1,-1]:[.5,1,.5,.5,1,13.75,-1,1]);
                        };
                        if([1,2].some(i=>column(i).join()!==expected(i).join()) ||
                           document.documentElement.scrollWidth>innerWidth) throw Error(`wrong one-class ${value} ${choice}`);
                        const url=fixture=>new URL('?'+new URLSearchParams({model,revision,fixture,
                            ...(capped?{layout:value}:{zero:value}),...(nu?{nu:choice}:{})}),location).href;
                        const [share,swap]=panel.querySelectorAll('a');
                        if(share.href!==url(fixture)) throw Error('wrong one-class share link');
                        if(nu) {
                            const other=new URL(swap.href).searchParams.get('fixture');
                            if(other===fixture || swap.href!==url(other)) throw Error('kernel link changed another setting');
                            swaps.push(swap.href);
                        }
                        links.set(share.href,panel.querySelector('[role=status]').textContent);
                    }
                }
            }
            if(links.size!==28 || swaps.length!==24 || swaps.some(url=>!links.has(url)))
                throw Error('unpaired kernel controls');
            return [...links];
        "#)?;
        for (href, status) in serde_json::from_value::<Vec<(String, String)>>(links)? {
            check_operation_link(browser, &href, &status)?;
        }
        for bad in [
            link.replace("zero=first", "zero=middle"),
            link.replace("&nu=0.5", ""),
            link.replace("nu=0.5", "nu=0.50"),
            format!("{link}&nu=0.75"),
            format!("{link}&layout=CSR"),
        ] {
            check_operation_link(
                browser,
                &bad,
                "requested one-class layout, row position or ν is unavailable",
            )?;
        }
    }
    Ok(())
}

fn check_ridge_slopes(browser: &mut Browser) -> Result<()> {
    let link = browser.eval("return el('slope-example').href")?;
    let link = link.as_str().context("missing Ridge fold example")?;
    for width in [1280, 320] {
        browser.resize(width, 900, 1.)?;
        check_operation_link(
            browser,
            link,
            "CSR, α 1 at +1: Rust 41, Python 3. Selected α: Rust 2, Python 1.",
        )?;
        let links = browser.eval(r#"
            el('revision').value='';
            el('revision').dispatchEvent(new Event('input'));
            const cards=[...el('cards').querySelectorAll('details[data-fixture]')].filter(
                d=>/^(fc56490|f128103)/.test(d.dataset.revision));
            for(const card of cards) card.open=true;
            const panels=()=>cards.flatMap(d=>[...d.querySelectorAll('.ridge-slopes')]);
            const end=performance.now()+5000;
            while(panels().length<4 && performance.now()<end) await frame();
            if(cards.length!==6 || panels().length!==4) throw Error('missing Ridge fixtures');
            const links=new Map(), related=[];
            for(const panel of panels()) {
                const card=panel.closest('details[data-fixture]');
                const {model,revision,fixture}=card.dataset;
                const older=revision.startsWith('fc56490'), tied=fixture.startsWith('61e1f0a');
                const [layout,alpha]=panel.querySelectorAll('select'), raw=panel.querySelector('details');
                raw.open=true;
                if(!layout.labels.length || !alpha.labels.length || raw.querySelectorAll('tbody tr').length!==38 ||
                   raw.querySelectorAll('tr.outside').length!==(older && tied ? 11 : 0))
                    throw Error('missing Ridge scores or changed labels');
                for(const mode of ['dense','CSR']) for(const penalty of ['1','2']) {
                    layout.value=mode; alpha.value=penalty;
                    alpha.dispatchEvent(new Event('change'));
                    const rows=[...panel.querySelector('tbody').rows];
                    const [share,weight,version]=[...panel.querySelectorAll('a')].map(a=>a.href);
                    const lost=older && tied && (mode==='dense' || penalty==='1');
                    const winner=older && tied && mode==='CSR' ? 2 : 1;
                    const expected=`${mode}, α ${penalty} at +1: Rust ${lost?41:3}, Python 3. Selected α: Rust ${winner}, Python 1.`;
                    const column=i=>rows.map(r=>+r.cells[i].textContent);
                    const rust=column(1), python=column(2);
                    const accuracies=older && tied ? [.5, mode==='dense' ? .5 : 1] : [1,1];
                    if(rows.length!==9 || (rust[1]>rust[0])!==lost || (python[1]===python[0])!==tied ||
                       rust.slice(2).join()!==[lost?41:3,97,...accuracies,winner,3,97].join() ||
                       python.slice(2).join()!=='3,97,1,1,1,3,97' || panel.querySelector('[role=status]').textContent!==expected ||
                       document.documentElement.scrollWidth>innerWidth) throw Error(`wrong Ridge trace: ${expected}`);
                    const url=(rev,hash)=>new URL('?'+new URLSearchParams({model,revision:rev,fixture:hash,layout:mode,alpha:penalty}),location).href;
                    const other=key=>cards.find(c=>c.dataset[key]!==card.dataset[key] &&
                        c.querySelector('.ridge-slopes')).dataset[key];
                    if(share!==url(revision,fixture) || weight!==url(revision,other('fixture')) ||
                       version!==url(other('revision'),fixture)) throw Error('Ridge link changed two settings');
                    links.set(share,expected);
                    related.push(weight,version);
                }
            }
            if(links.size!==16 || related.some(url=>!links.has(url))) throw Error('incomplete Ridge replay links');
            return [...links];
        "#)?;
        for (href, status) in serde_json::from_value::<Vec<(String, String)>>(links)? {
            check_operation_link(browser, &href, &status)?;
        }
        for bad in [
            link.replace("layout=CSR", "layout=COO"),
            link.replace("&alpha=1", ""),
            format!("{link}&alpha=2"),
            format!("{link}&weight=2"),
        ] {
            check_operation_link(
                browser,
                &bad,
                "requested Ridge layout or penalty is unavailable",
            )?;
        }
    }
    Ok(())
}

fn check_searches(browser: &mut Browser) -> Result<()> {
    let link = browser.eval("return el('search-example').href")?;
    let link = link.as_str().context("missing sparse search example")?;
    for width in [1280, 320] {
        browser.resize(width, 900, 1.)?;
        check_operation_link(browser, link, "Selected α: Rust 1000000, Python 10000.")?;
        let links = browser.eval(r#"
            el('search').value='SearchCV';
            el('search').dispatchEvent(new Event('input'));
            const cards=[...el('cards').querySelectorAll('details[data-fixture]')];
            for(const card of cards) card.open=true;
            const end=performance.now()+5000;
            while(el('cards').querySelectorAll('.search-replay').length<4 && performance.now()<end) await frame();
            if(cards.length!==6) throw Error('wrong search revision scope');
            const links=[];
            for(const name of ['GridSearchCV','RandomizedSearchCV']) {
                for(const [kind,key,choices] of [
                    ['ordinary','route',['sample_weight','guess__sample_weight']],
                    ['difficult','storage',['uint8','float64']],
                ]) {
                    const card=cards.find(c=>c.dataset.model===`model_selection.${name}` &&
                        c.querySelector('summary').textContent.includes(kind));
                    const panel=card.querySelector('.search-replay'), raw=panel.querySelector('details');
                    const mode=panel.querySelector('select'), sparse=key==='storage';
                    raw.open=true;
                    if(!mode.labels.length || mode.length!==2 || raw.querySelectorAll('tbody tr').length!==(sparse?40:26) ||
                        raw.querySelectorAll('.outside').length!==(sparse?16:0)) throw Error('missing search evidence');
                    for(const choice of choices) {
                        mode.value=choice;
                        mode.dispatchEvent(new Event('change'));
                        const rows=[...panel.querySelector('tbody').rows], first=rows[0].cells[0].textContent;
                        const random=name==='RandomizedSearchCV', byte=choice==='uint8', step=choice==='guess__sample_weight';
                        const href=panel.querySelector('a').href, params=new URL(href).searchParams;
                        const answers=i=>rows.slice(-3).map(r=>+r.cells[i].textContent).join(',');
                        if(!mode.value || params.get(key)!==choice || params.get('model')!==card.dataset.model ||
                            params.get('fixture')!==card.dataset.fixture || params.get('revision')!==card.dataset.revision ||
                            first!==(sparse?`α ${random?10000:1} · Mean`:`Constant ${random?1:0} · Mean`) ||
                            rows.length!==(sparse?8:7) || rows.filter(r=>r.classList.contains('outside')).length!==(byte?7:0) ||
                            document.documentElement.scrollWidth>innerWidth) throw Error(`wrong ${name} ${choice} layout`);
                        for(const i of [1,2]) {
                            const wrapped=byte && i===2;
                            const winner=sparse ? (wrapped ? 10000 : 1000000) : Number(!step);
                            const score=sparse ? (wrapped ? .75 : .333333) : (step ? .666667 : .714286);
                            const query=sparse ? (wrapped ? '1,0,0' : '0,1,1') : `0.285714,0.714286,${step ? .666667 : .333333}`;
                            if(+rows.at(-5).cells[i].textContent!==winner ||
                                +rows.at(-4).cells[i].textContent!==score || answers(i)!==query)
                                throw Error(`wrong ${name} ${choice} winner`);
                        }
                        links.push([href,panel.querySelector('[role=status]').textContent]);
                    }
                }
            }
            return links;
        "#)?;
        let links: Vec<(String, String)> = serde_json::from_value(links)?;
        ensure!(links.len() == 8);
        for (href, status) in links {
            check_operation_link(browser, &href, &status)?;
        }
        for bad in [
            link.replace("uint8", "uint16"),
            link.replace("storage=uint8", "route=sample_weight"),
            format!("{link}&storage=float64"),
            format!("{link}&route=guess__sample_weight"),
        ] {
            check_operation_link(browser, &bad, "requested search setting is unavailable")?;
        }
    }
    Ok(())
}

fn check_margins(browser: &mut Browser) -> Result<()> {
    let link = browser.eval("return el('margin-example').href")?;
    let link = link.as_str().context("missing one-hot margin example")?;
    for width in [1280, 320] {
        browser.resize(width, 900, 1.)?;
        check_operation_link(browser, link, "Exact optimum: ash. Rust: ash. Python: sky.")?;
        let share = browser.eval(r#"
            const panel=document.querySelector('.margins'), raw=panel.querySelector('details');
            const [tol,query]=panel.querySelectorAll('select');
            if(!tol.labels.length || !query.labels.length || tol.value!=='1e-9' || query.value!=='5' ||
               query.length!==7 || tol.length!==2) throw Error('wrong initial margin query');
            raw.open=true;
            let share;
            for(const [key,python,differences] of [['1e-4','1001101',3],['1e-9','1101101',2]]) {
                tol.value=key;
                tol.dispatchEvent(new Event('change'));
                for(const [j,rust] of [...'1101000'].entries()) {
                    query.selectedIndex=j;
                    query.dispatchEvent(new Event('change'));
                    const rows=[...panel.querySelector('tbody').rows];
                    const label=bit=>bit==='1'?'sky':'ash';
                    const expected=['1000000'[j],rust,python[j]].map(label);
                    const href=panel.querySelector('a').href, params=new URL(href).searchParams;
                    if(expected.some((v,i)=>rows.at(-1).cells[i+1].textContent!==v) ||
                       rows.length!==[5,5,5,3,4,5,5][j] ||
                       !!panel.querySelector('.changed-vote')!==(rust!==python[j]) ||
                       raw.querySelectorAll('tbody tr').length!==32 ||
                       raw.querySelectorAll('.outside').length!==differences ||
                       params.get('tol')!==key || params.get('query')!==String(j+1) ||
                       document.documentElement.scrollWidth>innerWidth)
                        throw Error(`wrong margin: ${key} query ${j+1}`);
                    if(j===4 && key==='1e-9' && (rows[1].cells[0].textContent!=='tone_dark' ||
                       +rows[2].cells[2].textContent!==-3.80547e-13 || +rows[2].cells[3].textContent!==6.72249e-13))
                        throw Error('lost the sign of the unseen hue margin');
                    if(j===1 && key==='1e-4') share=href;
                }
            }
            return share;
        "#)?;
        let share = share.as_str().context("missing tolerance link")?;
        check_operation_link(
            browser,
            share,
            "Exact optimum: ash. Rust: sky. Python: ash.",
        )?;
        check_operation_link(
            browser,
            &share.replace("svm.LinearSVC", "preprocessing.OneHotEncoder"),
            "hue_missing",
        )?;
        for bad in [
            link.replace("1e-9", "1e-7"),
            link.replace("&tol=1e-9", ""),
            link.replace("query=5", "query=05"),
            format!("{link}&tol=1e-4"),
            format!("{link}&step=fit"),
        ] {
            check_operation_link(browser, &bad, "requested tolerance or query is unavailable")?;
        }
    }
    Ok(())
}

fn check_restarts(browser: &mut Browser) -> Result<()> {
    let link = browser.eval("return el('restart-example').href")?;
    let link = link.as_str().context("missing MLP example")?;
    for width in [1280, 320] {
        browser.resize(width, 900, 1.)?;
        check_operation_link(browser, link, "Label: Rust 41 → 7, Python 41 → 7.")?;
        let links = browser.eval(r#"
            el('search').value='neural_network.MLP';
            el('search').dispatchEvent(new Event('input'));
            const cards=[...el('cards').querySelectorAll('details[data-fixture]')];
            for(const card of cards) card.open=true;
            const end=performance.now()+5000;
            while(el('cards').querySelectorAll('.restart').length<4 && performance.now()<end) await frame();
            if(cards.length!==6) throw Error('wrong MLP revision scope');
            const links=[];
            // Each column is a query; each row is a step from the same checkpoint.
            for(const [kind,which,size,steps,answers] of [
                ['Classifier','ordinary',36,['saved','partial_fit','fit'],[[41,41],[7,41],[41,41]]],
                ['Classifier','difficult',30,['saved','partial_fit'],[[41,41,7],[41,41,41]]],
                ['Regressor','ordinary',15,['saved','partial_fit','fit'],[[2],[2.21934],[2]]],
                ['Regressor','difficult',14,['saved','fit'],[[0.78066],[2.39033]]],
            ]) {
                const card=cards.find(c=>c.dataset.model.endsWith(kind) && c.querySelector('summary').textContent.includes(which));
                const panel=card.querySelector('.restart'), raw=panel.querySelector('details');
                const [step,q]=panel.querySelectorAll('select');
                const holdout=size===14;
                raw.open=true;
                if(!step.labels.length || step.length!==steps.length || (q?.length??1)!==answers[0].length ||
                   (q && !q.labels.length) || raw.querySelectorAll('tbody tr').length!==size ||
                   raw.querySelectorAll('.outside').length!==(holdout?2:0)) throw Error('incomplete MLP state');
                for(const [i,call] of steps.entries()) {
                    step.value=call;
                    for(const [j,expected] of answers[i].entries()) {
                        if(q) q.selectedIndex=j;
                        (q||step).dispatchEvent(new Event('change'));
                        const rows=[...panel.querySelector('tbody').rows];
                        const cell=key=>rows.find(r=>r.cells[0].textContent===key).cells;
                        const out=cell(q?'Label':'Prediction');
                        const params=new URL(panel.querySelector('a').href).searchParams;
                        if(+out[1].textContent!==expected || +out[2].textContent!==(holdout && i?3.19517:expected) ||
                           +cell('Samples')[1].textContent!==(holdout?4:2)*(i?2:1) ||
                           (q && (+cell('P(41)')[1].textContent>0.5)!==(expected===41)) ||
                           (holdout && i && +cell('Validation 1')[1].textContent!==-5.71368) ||
                           params.get('step')!==call || params.get('query')!==(q?String(j+1):null) ||
                           document.documentElement.scrollWidth>innerWidth)
                            throw Error(`wrong ${kind} ${which}: ${call} query ${j+1}`);
                    }
                }
                links.push(panel.querySelector('a').href);
            }
            return links;
        "#)?;
        let [warm, adam, zero, validation]: [String; 4] = serde_json::from_value(links)?;
        check_operation_link(browser, &warm, "Label: Rust 41 → 41, Python 41 → 41.")?;
        check_operation_link(browser, &adam, "Label: Rust 7 → 41, Python 7 → 41.")?;
        check_operation_link(browser, &zero, "Prediction: Rust 2 → 2, Python 2 → 2.")?;
        check_operation_link(
            browser,
            &validation,
            "Rust 0.78066 → 2.39033, Python 0.78066 → 3.19517.",
        )?;
        let fixed = browser.eval(
            r#"
            const panel=document.querySelector('.restart');
            if(!panel.textContent.includes('Rust restores the first new epoch'))
                throw Error('lost historical selection');
            return panel.querySelector('.compare-refit').href;
        "#,
        )?;
        let fixed = fixed
            .as_str()
            .context("missing matched validation replay")?;
        check_operation_link(
            browser,
            fixed,
            "Rust 0.78066 → 3.19517, Python 0.78066 → 3.19517.",
        )?;
        let back = browser.eval(r#"
            const panel=document.querySelector('.restart');
            const change=panel.querySelector('.compare-refit');
            const url=new URL(location.href), prior=new URL(change.href);
            const sameStep=()=>new URL(change.href).searchParams.get('step');
            if(!url.searchParams.get('revision').startsWith('e2461938') ||
               !panel.textContent.includes('Both engines keep the last update') ||
               panel.querySelector('.outside') || !panel.textContent.includes('-10.2091') ||
               document.documentElement.scrollWidth>innerWidth)
                throw Error('incorrect validation replay');
            const step=panel.querySelector('select');
            step.value='saved';
            step.dispatchEvent(new Event('change'));
            if(sameStep()!=='saved' || !panel.textContent.includes('Prediction: Rust 0.78066, Python 0.78066.'))
                throw Error('lost the saved state across revisions');
            return prior.href;
        "#)?;
        ensure!(back == validation, "validation link lost the original run");
        for bad in [
            warm.replace("&query=2", ""),
            warm.replace("query=2", "query=02"),
            warm.replace("&step=fit", ""),
            adam.replace("step=partial_fit", "step=fit"),
            validation.replace("step=fit", "step=partial_fit"),
            format!("{zero}&query=1"),
            format!("{warm}&step=fit"),
            format!("{warm}&batch=update"),
        ] {
            check_operation_link(browser, &bad, "requested MLP step or query is unavailable")?;
        }
    }
    Ok(())
}

fn check_bayes(browser: &mut Browser) -> Result<()> {
    for example in ["category-example", "tie-example"] {
        let link = browser.eval(&format!("return el('{example}').href"))?;
        let link = link.as_str().context("missing Bayes link")?;
        for width in [1280, 320] {
            browser.resize(width, 900, 1.)?;
            browser.open(link)?;
            let shared = browser.eval(r#"
                const end=performance.now()+5000;
                while(!document.querySelector('.bayes select') && performance.now()<end) await frame();
                const panel=document.querySelector('.bayes');
                const select=panel?.querySelector('select');
                const codes=new URLSearchParams(location.search).has('batch');
                if(!select?.labels.length || select.selectedIndex!==(codes?0:1))
                    throw Error('lost Bayes setting or accessible label');
                const raw=panel.querySelector('details');
                raw.open=true;
                if(raw.querySelectorAll('tbody tr').length!==(codes?27:23) ||
                   raw.querySelectorAll('.outside').length!==(codes?0:3))
                    throw Error('incomplete Bayes comparison');
                const p=1/(1+Math.exp(Math.log(2)/(2*Math.log(4.5))));
                const expected=codes?[10/19,14/29,35/57,7/18]:[0.5,0.5,p,1-p,0.5];
                if(select.length!==expected.length) throw Error('missing Bayes settings');
                for(const [i,chance] of expected.entries()) {
                    select.selectedIndex=i;
                    select.dispatchEvent(new Event('change'));
                    const rows=[...panel.querySelector('tbody').rows];
                    const [label,first,second]=rows.slice(-3);
                    const share=new URL(panel.querySelector('a').href).searchParams;
                    const status=panel.querySelector('[role=status]').textContent;
                    const rust=chance>=0.5?7:41, python=!codes && i===1?41:rust;
                    const extreme=!codes && i===4;
                    const near=(cell,x)=>Math.abs(Number(cell.textContent)-x)<1e-14;
                    if(!near(rows[0].cells[1],codes && i>=2?1.5:1) || !near(rows[1].cells[1],codes?3:0.5) ||
                       !near(label.cells[1],rust) || !near(label.cells[2],python) ||
                       !near(first.cells[1],chance) || !near(first.cells[2],extreme?1:chance) ||
                       !near(second.cells[1],1-chance) || !near(second.cells[2],extreme?1:1-chance) ||
                       !status.includes(`Rust ${rust}, Python ${python}.`) ||
                       !status.includes(codes?`Batch width ${[2,4,1,1][i]}. Retained width ${i?4:2}.`:
                           `Probability sum: Rust 1, Python ${extreme?2:1}.`) ||
                       share.get('batch')!==(codes?['omit','include','update','update'][i]:null) ||
                       share.get('query')!==String(codes?(i===3?2:1):i+1) ||
                       document.documentElement.scrollWidth>innerWidth)
                        throw Error(`wrong Bayes result: ${select.selectedOptions[0].text}`);
                }
                return panel.querySelector('a').href;
            "#)?;
            let shared = shared.as_str().context("missing Bayes setting")?;
            let codes = example == "category-example";
            let query = if codes { "query=2" } else { "query=5" };
            let expected = if codes {
                "Update · code 3: Rust 41, Python 41. Batch width 1. Retained width 4."
            } else {
                "Probability sum: Rust 1, Python 2."
            };
            check_operation_link(browser, shared, expected)?;
            for bad in [
                shared.replace(query, "query=01"),
                format!("{shared}&query=1"),
                format!("{shared}&batch=omit"),
                format!("{shared}&weight=0"),
                if codes {
                    shared.replace("batch=update", "batch=omit")
                } else {
                    shared.replace(query, "query=6")
                },
                if codes {
                    shared.replace("&batch=update", "")
                } else {
                    shared.replace(query, "batch=include")
                },
            ] {
                check_operation_link(browser, &bad, "requested Bayes comparison is unavailable")?;
            }
        }
    }
    Ok(())
}

fn check_centroids(browser: &mut Browser) -> Result<()> {
    for example in ["blank-example", "centroid-example"] {
        let link = browser.eval(&format!("return el('{example}').href"))?;
        let link = link.as_str().context("missing centroid intervention")?;
        for width in [1280, 320] {
            browser.resize(width, 900, 1.)?;
            browser.open(link)?;
            let shared = browser.eval(r#"
                const end=performance.now()+5000;
                while(!document.querySelector('.centroids select') && performance.now()<end) await frame();
                const panel=document.querySelector('.centroids');
                if(!panel) throw Error('missing centroid controls');
                const [fit,query]=panel.querySelectorAll('select');
                const docs=new URLSearchParams(location.search).has('blank');
                const key=docs?'blank':'layout';
                if(fit.value!==(docs?'omit':'CSR') || query.value!==(docs?'1':'3'))
                    throw Error('lost initial centroid setting');
                const raw=panel.querySelector('details');
                raw.open=true;
                if(raw.querySelectorAll('tbody tr').length!==(docs?20:16) ||
                   raw.querySelectorAll('.outside').length!==(docs?0:2))
                    throw Error('incomplete paired centroid outputs');
                for(const mode of (docs?['omit','include']:['CSR','dense'])) {
                    fit.value=mode;
                    fit.dispatchEvent(new Event('change'));
                    for(let i=0;i<4;i++) {
                        query.value=String(i+1);
                        query.dispatchEvent(new Event('change'));
                        const expected=docs?(mode==='omit'?[7,99,7,7]:[99,99,7,99]):[7,7,7,99];
                        const python=mode==='CSR' && i===2?99:expected[i];
                        const rows=[...panel.querySelector('tbody').rows];
                        const mean=rows.at(-2), label=rows.at(-1);
                        const rustMean=docs?(mode==='omit'?2:1):1/3;
                        const share=new URL(panel.querySelector('a').href).searchParams;
                        const status=panel.querySelector('[role=status]').textContent;
                        if(rows.length!==(docs?5:3) || !mean.cells[0].textContent.startsWith('Mean 99') ||
                           +mean.cells[1].textContent!==rustMean || +mean.cells[2].textContent!==(mode==='CSR'?5/16:rustMean) ||
                           +label.cells[1].textContent!==expected[i] || +label.cells[2].textContent!==python ||
                           label.classList.contains('outside')!==(expected[i]!==python) ||
                           !status.includes(`Rust ${expected[i]}, Python ${python}.`) ||
                           !status.includes(docs?`[${Number(i===2)}, ${Number(i===1)}]`:
                               `Query ${[0.125,0.15625,0.16,0.17][i]}.`) ||
                           share.get(key)!==mode || share.get('query')!==query.value ||
                           document.documentElement.scrollWidth>innerWidth)
                            throw Error(`wrong centroid result: ${mode}, query ${i+1}`);
                    }
                }
                return panel.querySelector('a').href;
            "#)?;
            let shared = shared.as_str().context("missing centroid permalink")?;
            let docs = example == "blank-example";
            let setting = if docs {
                "blank=include"
            } else {
                "layout=dense"
            };
            let expected = if docs {
                "Mean red count in class 99: 1. Predicted label: Rust 99, Python 99."
            } else {
                "Query 0.17. Midpoint from recorded means: Rust 0.16666666666666666, Python 0.16666666666666666."
            };
            check_operation_link(browser, shared, expected)?;
            if docs {
                check_operation_link(
                    browser,
                    &shared.replace(
                        "feature_extraction.CountVectorizer",
                        "neighbors.NearestCentroid",
                    ),
                    expected,
                )?;
            }
            for address in [
                shared.replace(setting, &format!("{setting}x")),
                shared.replace(&format!("&{setting}"), ""),
                shared.replace("&query=4", ""),
                shared.replace("query=4", "query=04"),
                format!("{shared}&{setting}"),
                format!("{shared}&query=1"),
                format!(
                    "{shared}&{}",
                    if docs { "layout=dense" } else { "blank=omit" }
                ),
            ] {
                check_operation_link(
                    browser,
                    &address,
                    "requested centroid comparison is unavailable",
                )?;
            }
        }
    }
    Ok(())
}

fn check_sparse_readings(browser: &mut Browser) -> Result<()> {
    let link = browser.eval("return el('reading-example').href")?;
    let link = link.as_str().context("missing sparse projection link")?;
    for width in [1280, 320] {
        browser.resize(width, 900, 1.)?;
        browser.open(link)?;
        let shared = browser.eval(r#"
            const end=performance.now()+5000;
            while(!document.querySelector('.readings select') && performance.now()<end) await frame();
            const panel=document.querySelector('.readings');
            if(!panel) throw Error('missing sparse results');
            const [flags,reading]=panel.querySelectorAll('select');
            if(flags.value!=='on' || reading.value!=='zero') throw Error('lost stored-zero setting');
            const raw=panel.querySelector('details');
            raw.open=true;
            if(raw.querySelectorAll('tbody tr').length!==27 || panel.querySelector('.outside'))
                throw Error('incomplete sparse results');
            for(const fit of ['off','on']) {
                flags.value=fit;
                flags.dispatchEvent(new Event('change'));
                for(const [i,key] of ['absent','zero','missing'].entries()) {
                    reading.value=key;
                    reading.dispatchEvent(new Event('change'));
                    const expected=fit==='off'?-0.0494463413555:i===2?-0.133169933947:0.00846373364353;
                    const label=expected>0?99:7;
                    const rows=[...panel.querySelector('tbody').rows];
                    const cells=new Map(rows.map(r=>[r.cells[0].textContent,r.cells]));
                    for(const j of [1,2]) {
                        if(+cells.get('Input slots')[j].textContent!==(i===0?2:3) ||
                           +cells.get('Filled x3')[j].textContent!==0 ||
                           (fit==='on'?+cells.get('Flag x3')[j].textContent!==Number(i===2):cells.has('Flag x3')) ||
                           +cells.get('Label')[j].textContent!==label ||
                           +cells.get('Margin')[j].textContent!==Number(expected.toPrecision(6)))
                            throw Error(`wrong sparse result ${fit} ${key}`);
                    }
                    if(!panel.querySelector('[role=status]').textContent.includes(`Rust ${label}, Python ${label}`) ||
                       document.documentElement.scrollWidth>innerWidth)
                        throw Error('wrong sparse announcement or overflow');
                }
            }
            return panel.querySelector('a').href;
        "#)?;
        let shared = shared.as_str().context("missing sparse permalink")?;
        let invalid = "requested reading or flag setting is unavailable";
        for (url, expected) in [
            (
                shared.to_owned(),
                "Last flag: 1. Predicted label: Rust 7, Python 7.",
            ),
            (shared.replace("reading=missing", "reading=other"), invalid),
            (shared.replace("&flags=on", ""), invalid),
            (format!("{shared}&flags=off"), invalid),
            (format!("{shared}&query=1"), invalid),
        ] {
            check_operation_link(browser, &url, expected)?;
        }
    }
    Ok(())
}

/// Check the requests made by the lesson before the independent checks below
/// fetch their own copies. Fail one optional request, then retry with another
/// feed selected while the response is deliberately held back.
fn open_studies(browser: &mut Browser, url: &str, width: u32, manifest: &str) -> Result<()> {
    browser.resize(width, 900, 1.)?;
    browser.open(&format!("{url}streams/?viewport={width}"))?;
    let sizes = browser.eval(r#"
        const requests = new Map();
        const until = async (check, label, required=[]) => {
            const end = performance.now() + 10000;
            while(!check() && performance.now() < end) {
                if(required.some(p=>p.dataset.study==='error')) break;
                await frame();
            }
            if(check()) return;
            const missing = required.filter(p=>p.dataset.study!=='ready').map(p=>{
                const status = p.querySelector(':scope > .study-status');
                return `${p.id} [${p.dataset.study}] ${status?.textContent ?? ''}`;
            });
            const failures = Array.from(requests, ([path,state])=>`${path}: ${state}`);
            throw Error([`${label} at ${innerWidth}px`, ...missing, ...failures].join('; '));
        };
        await until(()=>document.body.dataset.ready==='true','core replay');
        const status = el('status').textContent;
        if(!status.includes('restarted after minute 583') || !status.includes('19 scheduled polls skipped'))
            throw Error('missing field recording interruption: '+status);
        const fetched = () => performance.getEntriesByType('resource').filter(r=>r.initiatorType==='fetch');
        const initial = fetched();
        const core = ['capture/manifest.json','capture/report.json','timeline.json'];
        if(initial.length !== core.length || !core.every(file=>initial.some(r=>r.name.endsWith('/streams/'+file))) ||
           el('target').disabled || el('scores').rows.length !== 3 || !el('trace').querySelector('path'))
            throw Error('unexpected first replay requests: '+initial.map(r=>r.name));
        el('try-forecast').click();
        el('practice-repeat').click();
        await frame();
        if(!el('practice').open || el('practice-scores').rows.length!==3 || fetched().length!==3)
            throw Error('practice should use the three core files');
        el('practice-close').click();
        // Track only real requests, outside the two simulated failures below.
        // A rejected fetch has no HTTP status and often omits the path.
        const fetchPage = window.fetch;
        const reads = new Map(), retries = new Map();
        const original = async (path,...args) => {
            const count = reads.get(path) ?? 0;
            if(count) {
                const failure = requests.get(path);
                if(count !== 1 || !/^HTTP 50[234]$/.test(failure) || args[0]?.cache !== 'reload')
                    throw Error(`unexpected repeat of ${path} after ${failure ?? 'success'}`);
                retries.set(path, failure);
            }
            reads.set(path, count+1);
            requests.set(path, 'pending');
            try {
                const response = await fetchPage(path,...args);
                if(response.ok) requests.delete(path);
                else requests.set(path, `HTTP ${response.status}` +
                    (response.headers.has('Retry-After') ? ' with Retry-After' : ''));
                return response;
            } catch(error) {
                requests.set(path, String(error));
                throw error;
            }
        };
        let attempts = 0, resume, recent;
        window.fetch = async (path, ...args) => {
            if(path === 'recent.json') {
                if(++attempts === 1) return new Response('',{status:503,headers:{'Retry-After':'0'}});
                if(attempts === 2) await new Promise(resolve=>{ resume = resolve; });
                const response = await original(path, ...args);
                if(response.ok) recent = response.clone().json();
                return response;
            }
            return original(path, ...args);
        };
        const panel = el('recent-panel');
        location.hash = panel.id;
        await until(()=>panel.dataset.study==='error','deep link and local error');
        const retry = panel.querySelector('[role=status] button');
        el('target').value=2;
        el('target').dispatchEvent(new Event('input'));
        if(!retry || !panel.open || !el('position').textContent.startsWith('2 /') ||
           document.body.dataset.ready !== 'true') throw Error('optional failure stopped playback');
        retry.click();
        await until(()=>resume,'retry started');
        const selectFeed = f => {
            el('feed').value=f;
            el('feed').dispatchEvent(new Event('change'));
        };
        selectFeed('weather');
        if(!panel.hidden) throw Error('exposed transport history for weather');
        selectFeed('bikes');
        resume();
        const ready = node => node.dataset.study === 'ready';
        await until(()=>ready(panel),'pending feed change',[panel]);
        const bikes = (await recent).feeds.bikes;
        if(panel.hidden || +el('recent-index').max !== bikes.forecasts.length ||
           !el('recent-scope').textContent.includes(`${bikes.later.scored} of ${bikes.later.issued}`))
            throw Error('stale answer after retry');
        panel.open=false;
        await frame();
        panel.open=true;
        await frame();
        selectFeed('traffic');
        if(attempts !== (retries.has('recent.json') ? 3 : 2))
            throw Error('successful study fetched again');
        const pilot=el('replication-panel');
        window.fetch = async (path,...args) => path==='capture/replay-72d8c14.json'
            ? new Response('{"mode":"pilot"}') : original(path,...args);
        pilot.open=true;
        await until(()=>pilot.dataset.study==='error','mismatched replay digest');
        if(!pilot.querySelector('[role=status]').textContent.includes('different SHA-256'))
            throw Error('unexpected error for a replaced replay');
        // Keep the exact manifest used to render this layout. A second
        // request could be served a different version during a deployment.
        let timingBytes;
        window.fetch = async (path,...args) => {
            const response = await original(path,...args);
            if(path==='timings.json' && response.ok) timingBytes = response.clone().arrayBuffer();
            return response;
        };
        pilot.querySelector('[role=status] button').click();
        await until(()=>ready(pilot),'verified replay retry',[pilot]);
        location.hash = 'match-panel';
        await until(()=>el('match-panel').open && ready(el('load-pairs')), 'nested link to paired windows',[el('load-pairs')]);
        const panels = [...document.querySelectorAll('[data-study]')];
        for(const node of panels.filter(p=>p.tagName==='DETAILS')) node.open=true;
        for(const node of panels.filter(p=>p.tagName!=='DETAILS')) {
            node.scrollIntoView({behavior:'instant'});
            await until(()=>ready(node),node.id,[node]);
        }
        await until(()=>panels.every(ready),'load all studies',panels);
        window.fetch = fetchPage;
        const once = file=>reads.get(file) === (retries.has(file) ? 2 : 1) &&
            fetched().filter(r=>r.name.endsWith('/streams/'+file) && r.responseStatus < 400).length===1;
        if(!['timings.json','holdout.json','paced/windows.jsonl','optimized/windows.jsonl','replication.json',
             'capture/replay-72d8c14.json','pilot-2026-12-16/replay.json','pilot-2026-12-16-long/replay.json'].every(once))
            throw Error('repeated shared study fetch');
        const bytes = await timingBytes;
        const hash = await crypto.subtle.digest('SHA-256', bytes);
        window.checkedTimings = JSON.parse(new TextDecoder().decode(bytes));
        window.scrollTo({top:0,behavior:'instant'});
        return [initial.length, initial.reduce((total,r)=>total+r.decodedBodySize,0), panels.length,
                Array.from(new Uint8Array(hash),b=>b.toString(16).padStart(2,'0')).join(''),
                Array.from(retries, ([path, failure])=>`${path}: ${failure}`).join('; ')];
    "#)?;
    if let Some(recovered) = sizes[4].as_str().filter(|s| !s.is_empty()) {
        eprintln!("Recovered optional studies at {width}px: {recovered}");
    }
    ensure!(
        sizes[3] == manifest,
        "timings.json differs at {width}px: SHA-256 {}, expected {manifest}",
        sizes[3]
    );
    println!(
        "First replay at {width}px: {} data requests · {} decoded bytes · {} optional studies checked",
        sizes[0], sizes[1], sizes[2]
    );
    Ok(())
}

#[test]
fn stale_stream_test_stops_before_opening_the_browser() -> Result<()> {
    // Run the actual test harness against an unrelated checkout. The
    // launcher is not involved, and no Chrome installation is required.
    let scratch = tempfile::tempdir()?;
    let tools = scratch.path().join("tools");
    fs::create_dir_all(tools.join("src"))?;
    fs::write(scratch.path().join("Cargo.toml"), "[workspace]\n")?;
    fs::write(tools.join("Cargo.toml"), "[package]\nname = 'xtask'\n")?;
    let run = std::process::Command::new(std::env::current_exe()?)
        .env("CARGO_MANIFEST_DIR", &tools)
        .args([
            "--ignored",
            "--exact",
            "--nocapture",
            "playbook::stream_studies",
        ])
        .output()?;
    let message = String::from_utf8_lossy(&run.stderr);
    ensure!(
        !run.status.success() && message.contains("CARGO_BUILD_BUILD_DIR"),
        "expected a stale test binary diagnostic, got {message}"
    );
    Ok(())
}

#[test]
#[ignore = "requires Chrome; exercises the replay's per-file recovery policy"]
fn stream_study_recovery() -> Result<()> {
    let url = site::preview(super::root()?.join("docs"), 0)?;
    let mut browser = Browser::launch()?;
    browser.resize(1280, 900, 1.)?;
    browser.open(&format!("{url}streams/"))?;
    browser.eval(r#"
        const until = async (check, label) => {
            const end = performance.now() + 10000;
            while(!check() && performance.now() < end) await frame();
            if(!check()) throw Error(label);
        };
        await until(()=>document.body.dataset.ready==='true', 'core replay');
        const original = window.fetch, calls = new Map();
        window.fetch = async (path, options) => {
            const times = calls.get(path) ?? [];
            calls.set(path, times);
            times.push(performance.now());
            if(times.length === 1) {
                if(path === 'waits.json') return new Response('',{status:503});
                if(path === 'holdout.json') return new Response('',{status:502});
                if(path === 'blend.json') return new Response('',{status:504});
                if(path === 'changes.json') return new Response('',{status:503,headers:{'Retry-After':'30'}});
                if(path === 'gaussian.json') return new Response('invalid body');
                if(path === 'drift-seeds.json') return new Response('',{status:404});
                if(path === 'drift-alarms.json') throw TypeError('network offline');
            } else {
                if(times.length !== 2 || options?.cache !== 'reload' || times[1]-times[0] < 950)
                    throw Error('unexpected retry '+path);
                if(path === 'blend.json') return new Response('',{status:502});
            }
            return original(path, options);
        };
        const success = ['wait','split','change','warning'];
        const failed = ['blend','probability','gaussian','seed','alarm'];
        const panel = key=>el(key+'-panel');
        for(const key of [...success,...failed]) panel(key).open = true;
        await until(()=>[...success,...failed].every(key=>
            ['ready','error'].includes(panel(key).dataset.study)), 'panels not settled');
        const status = key=>panel(key).querySelector(':scope > .study-status');
        for(const key of success) {
            const code = key === 'wait' ? '503' : '502';
            if(panel(key).dataset.study !== 'ready' || status(key).hidden ||
               !status(key).textContent.includes(`loaded on retry after HTTP ${code}`))
                throw Error(`${key}: ${status(key).textContent}`);
        }
        for(const key of failed)
            if(panel(key).dataset.study !== 'error' || !status(key).querySelector('button'))
                throw Error('missing local retry: '+key);
        if(!status('blend').textContent.includes('502')) throw Error('lost second response');
        const twice = ['waits.json','holdout.json','blend.json'];
        const once = ['waits-long.json','waits-burst.json','bursts.json','changes.json',
                      'gaussian.json','drift-seeds.json','drift-alarms.json'];
        for(const path of [...twice,...once])
            if(calls.get(path)?.length !== (twice.includes(path) ? 2 : 1))
                throw Error(`unexpected requests for ${path}: ${calls.get(path)}`);
        window.fetch = original;
        status('blend').querySelector('button').click();
        await until(()=>panel('blend').dataset.study==='ready','manual retry after two HTTP errors');
        if(!status('blend').hidden) throw Error('stale recovery note');
        return true;
    "#)?;
    Ok(())
}

#[test]
#[ignore = "requires Chrome; injects failures into a shared optional study"]
fn stream_study_failures() -> Result<()> {
    let root = super::root()?.join("docs");
    let manifest = sha256(&fs::read(root.join("streams/timings.json"))?);
    let url = site::preview(root, 0)?;
    let mut browser = Browser::launch()?;
    browser.call(
        "Page.addScriptToEvaluateOnNewDocument",
        json!({"source":r#"
            const realFetch = window.fetch;
            window.fetch = async (path, ...args) => {
                if(innerWidth === 390) {
                    if(['recent.json','timings.json'].includes(path) && !args[0]?.cache)
                        return new Response('', {status:503});
                    return realFetch(path,...args);
                }
                if(path !== 'holdout.json') return realFetch(path,...args);
                if(innerWidth === 320) throw TypeError('network offline');
                return new Response('', {status:504});
            };
        "#}),
    )?;
    // Fail the first real read after the manual retry, and the chart's
    // manifest read. Check the exact recovered bytes, not the error body.
    open_studies(&mut browser, &url, 390, &manifest)?;
    ensure!(
        browser
            .eval("return ['recent.json','timings.json'].every(path=>recovered.get(path)===503)")?
            == true
    );
    for (width, failure) in [(1280, "HTTP 504"), (320, "TypeError: network offline")] {
        let error = open_studies(&mut browser, &url, width, "").unwrap_err();
        let message = format!("{error:#}");
        ensure!(
            message.contains(&format!("load all studies at {width}px")),
            "{message}"
        );
        ensure!(
            message.contains(&format!("holdout.json: {failure}")),
            "{message}"
        );
        for panel in ["split", "change", "warning"] {
            ensure!(
                message.contains(&format!("{panel}-panel [error]")),
                "{message}"
            );
        }
        ensure!(!message.contains("HTTP 503") && !message.contains("different SHA-256"));
    }
    Ok(())
}

#[test]
#[ignore = "requires Chrome; uses the archived streams directly from docs"]
fn stream_studies() -> Result<()> {
    let root = super::root()?.join("docs");
    let url = site::preview(root.clone(), 0)?;
    let mut browser = Browser::launch()?;
    // Count requests across page navigations, including checks of the
    // downloadable files after the three layouts have been exercised.
    browser.call(
        "Page.addScriptToEvaluateOnNewDocument",
        json!({"source":r#"
        const fetchOriginal = window.fetch;
        window.fetch = (url,...args) => {
            const file = new URL(url, location.href).pathname.split('/').at(-1);
            if(/^timing-.*\.txt$/.test(file) || file === 'timings.json') {
                const requests = JSON.parse(sessionStorage.requests || '[]');
                requests.push(file);
                sessionStorage.requests = JSON.stringify(requests);
            }
            return fetchOriginal(url,...args);
        };
    "#}),
    )?;
    check_streams(
        &mut browser,
        &url,
        root.to_str().context("non-UTF-8 docs path")?,
    )?;
    let requests: Vec<String> =
        serde_json::from_value(browser.eval("return JSON.parse(sessionStorage.requests)")?)?;
    let mut counts = std::collections::BTreeMap::new();
    for file in requests {
        *counts.entry(file).or_insert(0usize) += 1;
    }
    let manifests = counts.remove("timings.json").unwrap_or(0);
    println!(
        "{} manifest reads and {} raw reads for {} files",
        manifests,
        counts.values().sum::<usize>(),
        counts.len()
    );
    // The reader opens one manifest per layout; the last download checks
    // the separate "All checked pairs" link.
    ensure!(
        manifests == 4 && !counts.is_empty() && counts.values().all(|&n| n == 1),
        "unexpected timing reads: {manifests}, {counts:?}"
    );
    Ok(())
}

fn check_streams(browser: &mut Browser, url: &str, files: &str) -> Result<()> {
    browser.open(&format!("{url}streaming-lesson.html"))?;
    ensure!(
        browser.eval("return document.querySelector('a[href=\"streams/\"]').href")?
            == format!("{url}streams/"),
        "missing link from offline exercise to replay"
    );
    let manifest = timings::check(browser, &super::root()?.join(files).join("streams"))?;
    for width in [1280, 390, 320] {
        open_studies(browser, url, width, &manifest)?;
        let ok = browser.eval(r#"
            if(!document.querySelector('a[href="../streaming-lesson.html"]'))
                throw Error('missing exercise link');
            const select = (id, value) => {
                el(id).value = value;
                el(id).dispatchEvent(new Event('change'));
            };
            const move = (id, n) => {
                el(id).value = n;
                el(id).dispatchEvent(new Event('input'));
            };
            const checkPlot = (id, count, single = false) => {
                const paths = el(id).querySelectorAll('path');
                if(paths.length !== count || [...paths].some(p =>
                    (!single && !p.getTotalLength()) || /NaN|Infinity/.test(p.getAttribute('d'))) ||
                    (single && el(id).querySelectorAll('circle').length < count))
                    throw Error('invalid plot '+id);
            };
            const json = async path => (await fetch(path)).json();
            const data = await json('timeline.json');
            const sensitivity = await json('sensitivity.json');
            const holdout = await json('holdout.json');
            const traffic = await json('traffic.json');
            const horizon = await json('horizon.json');
            const bands = await json('intervals.json');
            const endpoints = await json('endpoints.json');
            const changes = await json('changes.json');
            const recent = await json('recent.json');
            const gaussian = await json('gaussian.json');
            const blend = await json('blend.json');
            const pilots = [await json('capture/replay-72d8c14.json'),await json('pilot-2026-12-16/replay.json'),
                            await json('pilot-2026-12-16-long/replay.json')];
            const checkPilot = (pilot, feed) => {
                const capture = pilot.captures[0];
                select('pilot-recording', capture.sha256);
                const run = pilot.feeds[feed];
                for(const [h, scores] of Object.entries(run.horizons)) {
                    select('pilot-horizon', h);
                    if(el('pilot-group').length!==3+Object.keys(scores.daily).length)
                        throw Error('stale UTC dates after switching pilot');
                    for(const key of ['descriptive','steady','transitions', ...Object.keys(scores.daily)]) {
                        select('pilot-group',key);
                        const expected = scores.daily[key] ?? scores[key];
                        const rows = el('pilot-scores').rows;
                        const link = new URL(el('pilot-link').href).searchParams;
                         const others = pilots.filter(p=>p!==pilot && p.feeds[feed].horizons[h][key]);
                         const comparisons = el('pilot-other').children;
                         if(link.get('pilot')!==capture.sha256 || link.get('revision')!==pilot.revision ||
                            link.get('feed')!==feed || link.get('horizon')!==h || link.get('group')!==key ||
                            comparisons.length!==others.length)
                             throw Error('incorrect pilot link or comparison');
                         for(const [i, other] of others.entries()) {
                             const target = other.captures[0], cell = other.feeds[feed].horizons[h][key];
                             const entry = comparisons[i], comparison = entry.textContent;
                             const href = new URL(entry.querySelector('a').href).searchParams;
                             if(href.get('pilot')!==target.sha256 || href.get('revision')!==other.revision ||
                                href.get('feed')!==feed || href.get('horizon')!==h || href.get('group')!==key ||
                                comparison.includes('overlapping recording')!==(other!==pilots[0] && pilot!==pilots[0]) ||
                                !comparison.includes(cell.n ? `${cell.n} targets` : 'no shared targets'))
                                 throw Error('wrong cross-recording comparison');
                         }
                        if(!el('pilot-caption').textContent.includes(`${expected.n} shared targets · ${run.unit}`) ||
                           !el('pilot-coverage').textContent.includes(`${scores.descriptive.n} were scored`) ||
                           rows.length!==(expected.n ? 4 : 0) ||
                           (!expected.n && !el('pilot-answer').textContent.includes('No shared targets')) ||
                           document.documentElement.scrollWidth>innerWidth)
                            throw Error(`wrong pilot cohort ${feed} ${h} ${key}`);
                        if(!expected.n) continue;
                        for(const [i, method] of ['last','ewma','level','residual'].entries()) {
                            const cells=rows[i].cells;
                            const matches=(cell, number)=>Math.abs(Number(cell.textContent.replaceAll(',',''))-number)<.000051;
                            if(!matches(cells[1],expected.mae[method]) ||
                               (i && !matches(cells[2],expected.mae[method]-expected.mae.last)))
                                throw Error(`wrong ${method} pilot loss ${feed} ${h} ${key}`);
                        }
                        if(expected.scored_received_later_day &&
                           !el('pilot-answer').textContent.includes(`${expected.scored_received_later_day} answers arrived`))
                            throw Error('lost issues across midnight');
                    }
                }
            };
            for (const feed of ['weather','traffic','bikes']) {
                select('feed', feed);
                for(const pilot of pilots) checkPilot(pilot, feed);
                el('sensitivity-panel').open = true;
                const omissions = sensitivity.feeds[feed];
                if (+el('sensitivity-index').max !== omissions.blocks.length)
                    throw Error('missing half hours '+feed);
                for (const key of ['online','frozen']) {
                    select('sensitivity-method',key);
                    let best = -1, max = -1;
                    for(const [index,block] of omissions.blocks.entries()) {
                        move('sensitivity-index',index+1);
                        const table = el('sensitivity-scores').rows;
                        const keep = data[feed].filter(p=>p.issue_minute<block.from_minute || p.issue_minute>=block.until_minute);
                        const read = table[2].cells[key==='online'?2:3].textContent;
                        const omitted = data[feed].length-keep.length;
                        if(+table[1].cells[1].textContent!==omitted || +table[2].cells[1].textContent!==keep.length ||
                           el('sensitivity-position').value!==`Min ${block.from_minute}–${block.until_minute-1}` ||
                           document.documentElement.scrollWidth>innerWidth)
                            throw Error('wrong omission, count or layout '+feed+' '+index);
                        if(!keep.length) {
                            if(read!=='—') throw Error('empty remainder received a score');
                            continue;
                        }
                        const score = keep.reduce((sum,p)=>sum+Math.abs(p[key]-p.observed)-Math.abs(p.persistence-p.observed),0)/keep.length;
                        if(!(Math.abs(+read-score)<=0.000000501))
                            throw Error('wrong retained MAE difference '+feed+' '+index);
                        const change = Math.abs(block.without[key]-omissions.all[key]);
                        if(omitted && change>max) {max=change;best=index;}
                    }
                    if (best>=0) {
                        el('sensitivity-jump').click();
                        if (+el('sensitivity-index').value!==best+1 ||
                            !el('sensitivity-answer').textContent.includes(`${omissions[key].reversals} of ${omissions[key].omissions}`))
                            throw Error('wrong largest half-hour change '+feed+' '+key);
                        checkPlot('sensitivity-plot',3);
                    }
                }
                el('band-panel').open = true;
                el('endpoint-panel').open = true;
                const q = bands.feeds[feed];
                const n = q.forecasts.length;
                if(el('band-panel').hidden || +el('band-index').max !== Math.max(1,n) ||
                   !el('band-scope').textContent.includes(`${n} of ${q.shared}`))
                    throw Error('wrong interval coverage '+feed);
                for (const method of ['online', 'persistence']) {
                    select('band-model', method);
                    for (const [i, mode] of ['fixed','rolling'].entries()) {
                        const cells = el('band-scores').rows[i].cells;
                        const m = q[method]?.[mode];
                        if(cells[1].textContent !== (m ? `${m.covered}/${n}` : '—') ||
                           (m && Math.abs(Number(cells[3].textContent.replaceAll(',','')) - m.mean_score) > .000501))
                            throw Error('wrong band score '+feed+' '+method);
                        const v = el('endpoint-costs').rows[i].cells;
                        const parts = endpoints.feeds[feed][method]?.[mode];
                        const cost = j => Number(v[j].textContent.replaceAll(',',''));
                        if (!m ? (parts || v[1].textContent !== '—') :
                            (v[1].textContent !== `${parts.below}/${parts.above}` ||
                             parts.below + parts.above + m.covered !== n ||
                             Math.abs(cost(2) - 20*parts.lower_pinball) > .000501 ||
                             Math.abs(cost(3) - 20*parts.upper_pinball) > .000501 ||
                             Math.abs(cost(2)+cost(3) - m.mean_score) > .001001))
                            throw Error('wrong endpoint contributions '+feed+' '+method+' '+mode);
                    }
                    for (const i of [0, n-1]) {
                        const p = q.forecasts[i];
                        if(!p) continue;
                        move('band-index',i+1);
                        const bars = el('bands').children;
                        if(!el('band-example').textContent.includes(`Minute ${p.issue_minute} · ${p.available} answers`) ||
                            bars.length !== 2 || [...bars].some((bar,j) => {
                                const hit = p[method].error <= p[method][j ? 'rolling' : 'fixed'];
                                return !bar.querySelector('span').clientWidth ||
                                       !bar.textContent.endsWith(hit ? 'inside' : 'outside');
                            })) throw Error('wrong ranges '+feed+' '+method+' '+i);
                    }
                }
                if(el('horizon-panel').hidden !== (feed === 'weather') ||
                    el('recent-panel').hidden !== (feed === 'weather') ||
                     el('gaussian-panel').hidden !== (feed === 'weather') ||
                     el('blend-panel').hidden !== (feed === 'weather') ||
                   el('probability-panel').hidden !== (feed === 'weather'))
                    throw Error('wrong transport experiment visibility');
                if(feed !== 'weather') {
                    el('probability-panel').open = true;
                    const {forecasts, later, scores} = changes.feeds[feed];
                    if(+el('probability-index').max !== Math.max(1,forecasts.length) ||
                       !el('probability-scope').textContent.includes(`${later.scored} of ${forecasts.length}`))
                        throw Error('wrong change coverage '+feed);
                    for(const i of [0, ...[false,true].map(v => forecasts.findIndex(p => p.changed === v)),
                                      forecasts.length-1]) {
                        const p = forecasts[i];
                        if(!p) continue;
                        move('probability-index',i+1);
                        if(!el('answer').hidden ||
                           !el('probability-question').textContent.includes(`Minute ${p.issue_minute} ·`))
                            throw Error('change question or hidden answer '+feed);
                        el('reveal').click();
                        const message = el('answer').textContent;
                        if(el('answer').hidden || !message ||
                           (p.status === 'answered' && (!message.startsWith(p.changed ? 'Changed:' : 'No change:') ||
                              !message.includes('online '+p.online_loss.toFixed(4)))) ||
                           (p.status === 'pending' && !message.includes('capture ended')))
                            throw Error('wrong change answer '+feed+' '+i);
                    }
                    el('brier-panel').open = true;
                    for (const [i, loss] of ['0.2025','0.3025','0.2025'].entries()) {
                        if(i) el('brier-swap').click();
                        if(!el('brier-pair').textContent.endsWith(loss) ||
                           el('brier-swap').getAttribute('aria-pressed') !== String(i === 1))
                            throw Error('swapped Brier forecast');
                    }
                    for(const [i, key] of ['online','frequency','no_change'].entries()) {
                        select('probability-model', key);
                        const m = scores?.[key];
                        const cells = el('probability-scores').rows[i].cells;
                        const bars = el('reliability-bins').children;
                        if(cells[1].textContent !== (m ? m.brier.toFixed(4) : '—') ||
                           cells[3].textContent !== (m ? m.f1.toFixed(3) : '—') ||
                           bars.length !== (m ? 5 : 0) || [...bars].some((group, j) => {
                               const bin = m.bins[j], bar = group.querySelector('span');
                               if(!bin.count) return bar.className || !group.textContent.includes('No answers');
                               return !bar.clientWidth || !group.textContent.endsWith('n='+bin.count) ||
                                  ['predicted','observed'].some(name =>
                                      bar.style.getPropertyValue('--'+name) !== bin[name]*100+'%');
                            })) throw Error('wrong Brier, F1 or reliability diagram '+feed+' '+key);
                        const d = m?.decomposition, parts = el('brier-parts').rows;
                        if(parts.length !== 6 || [d?.uncertainty,d?.resolution,d?.reliability,d?.grouped_brier,
                            d?.within_bin,m?.brier].some((x,j) => {
                              const cell = parts[j].cells[1].textContent;
                              return x == null ? cell !== '—' : !(Math.abs(Number(cell)-x) <= 0.000000501);
                            }) || document.documentElement.scrollWidth > innerWidth)
                            throw Error('wrong grouped Brier '+feed+' '+key);
                    }
                }
                if(feed !== 'weather') {
                    el('recent-panel').open = true;
                    const {forecasts,blocks,scores} = recent.feeds[feed];
                    const format = x => x == null ? '—' : x.toFixed(5);
                    if(+el('recent-index').max !== Math.max(1, forecasts.length) ||
                       el('recent-blocks').rows.length !== blocks.length)
                        throw Error('wrong recent history or block count '+feed);
                    const eligible = forecasts.filter(p=>p.scored);
                    for (let cut=0; cut<=100; cut++) {
                        if (cut===25 || cut===50) el(cut===25?'alert-quarter':'alert-half').click();
                        else move('alert-cut',cut);
                        const counts = [0,0,0,0];
                        for (const p of eligible) counts[2*Number(p.changed)+Number(p.recent>cut/100)]++;
                        const ties = eligible.filter(p=>p.recent===cut/100).length;
                        const cells = [...el('alert-matrix').querySelectorAll('td')];
                        if (el('alert-position').value!==cut+'%' || cells.length!==4 ||
                            counts.some((n,i)=>+cells[i].textContent!==n) ||
                            !el('alert-caption').textContent.includes(`· ${ties} at exactly ${cut}%`) ||
                            (eligible.length && !el('alert-answer').textContent.includes(`= ${counts[1]+3*counts[2]} points`)) ||
                            document.documentElement.scrollWidth>innerWidth)
                            throw Error('wrong decision table '+feed+' '+cut);
                    }
                    el('alert-half').click();
                    for(const [i,key] of ['recent','frequency','online'].entries()) {
                        const m = scores?.[key];
                        const cells = el('recent-scores').rows[i].cells;
                        if(['brier','log_loss','average_precision'].some((k,j) => cells[j+1].textContent !== format(m?.[k])))
                            throw Error('wrong recent scores '+feed+' '+key);
                    }
                    for(const i of [0, ...blocks.map(b => forecasts.findIndex(p => p.issue_minute >= b.from_minute)), forecasts.length-1]) {
                        const p = forecasts[i];
                        if(!p) continue;
                        move('recent-index',i+1);
                        const ticks = [...el('recent-history').children];
                        const b = blocks.find(b => b.from_minute <= p.issue_minute && p.issue_minute < b.until_minute);
                        const selected = el('recent-blocks').querySelectorAll('.selected');
                        if(ticks.length !== 32 || ticks.some((t,j) => !t.clientWidth || !t.clientHeight ||
                            t.classList.contains('change') !== !!((p.recent_bits >>> (31-j)) & 1)) ||
                            !el('recent-question').textContent.startsWith(`Minute ${p.issue_minute} ·`) ||
                            selected.length !== 1 || selected[0].cells[2].textContent !== format(b.mean_brier_delta) ||
                            (p.scored && !el('recent-answer').textContent.includes('recent '+format(p.recent_loss))) ||
                            (p.status === 'pending' && !el('recent-answer').textContent.includes('waiting')) ||
                            document.documentElement.scrollWidth > innerWidth)
                            throw Error('wrong recent strip, score or layout '+feed+' '+i);
                    }
                }
                if(feed !== 'weather') {
                    el('gaussian-panel').open = true;
                    for(const r of [1,10,4]) {
                        move('likelihood',r);
                        const bars = [...el('clues').children];
                        if (bars.length !== 2 || bars.some((bar,i) => {
                            const odds = r ** (i + 1);
                            return !bar.querySelector('span').clientWidth ||
                                bar.querySelector('output').value !== (100*odds/(1+odds)).toFixed(1)+'%';
                        })) throw Error('duplicate clue odds '+r);
                    }
                    const {forecasts,blocks,scores} = gaussian.feeds[feed];
                    const format = x => x == null ? '—' : x.toFixed(5);
                    if (+el('gaussian-index').max !== Math.max(1,forecasts.length) ||
                        el('gaussian-blocks').rows.length !== blocks.length ||
                        el('gaussian-worst').disabled !== !scores ||
                        !el('clue-cost').textContent.includes('0.6400 and 0.8858'))
                        throw Error('Gaussian question count or cost '+feed);
                    for(const [i,key] of ['gaussian','frequency','online'].entries()) {
                        const m = scores?.[key], cells = el('gaussian-scores').rows[i].cells;
                        if(cells[1].textContent !== format(m?.brier) || cells[2].textContent !== format(m?.log_loss) ||
                           cells[3].textContent !== String(m?.confident_errors ?? '—'))
                            throw Error('wrong Gaussian comparison '+feed+' '+key);
                    }
                    const maxError = Math.max(...forecasts.filter(p => p.scored).map(p => p.gaussian_loss));
                    const worst = forecasts.findIndex(p => p.scored && p.gaussian_loss === maxError);
                    for(const i of [forecasts.length - 1, 0, worst]) {
                        const p = forecasts[i];
                        if (!p) continue;
                        if(i === worst) el('gaussian-worst').click();
                        else move('gaussian-index',i+1);
                        const b = blocks.find(b => b.from_minute <= p.issue_minute && p.issue_minute < b.until_minute);
                        const selected = el('gaussian-blocks').querySelectorAll('.selected');
                        const ans = el('gaussian-answer').textContent;
                        if(+el('gaussian-index').value !== i+1 ||
                           !el('gaussian-question').textContent.startsWith(`Minute ${p.issue_minute} ·`) ||
                           !el('gaussian-input').textContent.includes(`scaled level ${format(p.features[0])}`) ||
                           selected.length !== 1 || selected[0].cells[2].textContent !== format(b.mean_brier_delta) ||
                           (p.scored && !ans.includes('Gaussian '+format(p.gaussian_loss))) ||
                           (p.status === 'pending' && !ans.includes('waiting')) ||
                           document.documentElement.scrollWidth > innerWidth)
                            throw Error('Gaussian answer, selection or layout '+feed+' '+i);
                    }
                }
                if(feed !== 'weather') {
                    const {forecasts, scores} = blend.feeds[feed];
                    el('blend-panel').open = true;
                    const cells = el('blend-scores').rows;
                    const matches = (cell,v) => v == null ? cell.textContent==='—' :
                        Math.abs(+cell.textContent-v) <= 0.000000501;
                    const chance = (cell,v) => Math.abs(parseFloat(cell.textContent)-100*v) <= 0.050001;
                    if (+el('blend-index').max !== Math.max(1,forecasts.length))
                        throw Error('wrong blend issue count '+feed);
                    for(const i of [0, Math.floor(forecasts.length/2), forecasts.length-1]) {
                        const p = forecasts[i];
                        if(!p) continue;
                        move('blend-index', i+1);
                        checkPlot('blend-plot', 2, forecasts.length===1);
                        if(cells.length!==5 || !el('blend-question').textContent.includes(`${p.prior_updates} earlier answers`))
                            throw Error('wrong Ridge training history '+feed);
                        const loss = v => p.scored ? (Number(p.changed)-v)**2 : null;
                        for(const [j,key] of ['recent','gaussian','equal','adaptive'].entries()) {
                            const row = cells[j].cells;
                            if(!chance(row[1],p[key]) || !matches(row[2],loss(p[key])) || !matches(row[3],scores?.[key]))
                                throw Error('wrong blend table '+feed+' '+key);
                        }
                        for(const weight of [0, 50, 100, 37]) {
                            move('blend-weight',weight);
                            const trial = p.gaussian + weight/100*(p.recent-p.gaussian);
                            const row = cells[4].cells;
                            if (!chance(row[1],trial) || !matches(row[2],loss(trial)) || row[3].textContent!=='—' ||
                                !matches(cells[3].cells[3], scores?.adaptive) ||
                                document.documentElement.scrollWidth > innerWidth)
                                throw Error('blend slider or layout '+feed+' '+i+' '+weight);
                        }
                    }
                }
                if(feed !== 'weather') {
                    el('horizon-panel').open = true;
                    const q = horizon.feeds[feed];
                    const rows = q.forecasts;
                    if(+el('horizon-index').max !== Math.max(1,rows.length) ||
                       !el('horizon-counts').textContent.includes(`${q.later.comparable} of ${rows.length}`))
                        throw Error('wrong five-minute coverage '+feed);
                    for(const i of [0,rows.findIndex(p => p.status === 'answered'),rows.length-1]) {
                        const p = rows[i];
                        if(!p) continue;
                        move('horizon-index', i+1);
                        const message = el('horizon-example').textContent;
                        const score = el('horizon-scores').rows[0].cells;
                        if(!message.includes(`Minute ${p.issue_minute} ·`) ||
                           (p.status === 'answered' && !message.includes((p.lead_ms/1000).toFixed(3)+' s')) ||
                           Math.abs(Number(score[1].textContent.replaceAll(',','')) - p.online) > .000501 ||
                           (q.scores && Math.abs(Number(score[2].textContent.replaceAll(',','')) - q.scores.online.mae) > .000501))
                            throw Error('wrong five-minute issue '+feed+' '+i);
                    }
                }
                if(el('traffic-panel').hidden !== (feed !== 'traffic'))
                    throw Error('wrong traffic panel visibility');
                if(feed === 'traffic') {
                    el('traffic-panel').open = true;
                    for(const index of [0,traffic.blocks.length-1,'']) {
                        select('lag-block', index);
                        const block = index === '' ? traffic.total : traffic.blocks[index];
                        const score = el('lag-scores').querySelector('tr.selected').cells[1];
                        const expected = block.scores?.lookback.mae.toFixed(3) ?? '—';
                        if(score.textContent.replaceAll(',','') !== expected ||
                           !el('lag-scope').textContent.startsWith(block.targets+' targets') ||
                           document.documentElement.scrollWidth > innerWidth)
                            throw Error('wrong traffic block '+index);
                    }
                }
                const rows = data[feed];
                const dialog = el('practice'), entry = el('practice-input');
                const guesses = el('practice-scores');
                el('try-forecast').click();
                if(!dialog.open || document.activeElement !== entry || guesses.rows.length)
                    throw Error('practice did not start fresh for '+feed);
                for(const invalid of ['', '100001']) {
                    entry.value = invalid;
                    el('practice-form').requestSubmit();
                    if(entry.validity.valid || !el('practice-result').hidden || guesses.rows.length)
                        throw Error('invalid forecast scored');
                }
                entry.value='';
                const totals = [0,0,0];
                let i = Math.floor(rows.length/2);
                for(let turn=1;turn<=3;turn++) {
                    const p = rows[i];
                    if(!el('practice-question').textContent.includes(stamp(p.issued_ms)) ||
                       !el('practice-result').hidden || el('practice-answer').textContent ||
                       guesses.rows.length || entry.value) throw Error('wrong question or answer already shown');
                    const history = el('practice-history').textContent.split(' → ').map(v=>Number(v.replaceAll(',','')));
                    if(history.length!==5 || history.some((v,j)=>Math.abs(v-rows[i-4+j].persistence)>.0001))
                        throw Error('unexpected clues '+feed);
                    const guess = turn===1 ? p.persistence : p.persistence + .25;
                    if(turn===1) el('practice-repeat').click();
                    else {
                        entry.value=guess;
                        el('practice-form').requestSubmit();
                    }
                    el('practice-repeat').click();
                    if(guesses.rows.length!==3 || el('practice-result').hidden ||
                       !el('practice-count').textContent.startsWith(turn+' answered') ||
                       !el('practice-answer').textContent.includes(clock(p.received_ms)) ||
                       !el('practice-answer').textContent.includes(seconds(p.event_s*1000 - p.issued_ms)) ||
                       dialog.scrollWidth>dialog.clientWidth || dialog.getBoundingClientRect().right>innerWidth)
                        throw Error('wrong practice reveal or overflow '+feed);
                    for(const [j, y] of [guess, p.online, p.persistence].entries()) {
                        const miss=Math.abs(y-p.observed);
                        totals[j]+=miss;
                        const cells=guesses.rows[j].cells;
                        if([y,miss,totals[j]/turn].some((v,k)=>
                            Math.abs(v-Number(cells[k+1].textContent.replaceAll(',','')))>.005001))
                            throw Error('practice score '+feed);
                    }
                    i=rows.findIndex(q=>q.issued_ms>=p.received_ms);
                    if(i<0) throw Error('need more archive questions '+feed);
                    el('practice-next').click();
                }
                el('practice-reset').click();
                if(!el('practice-question').textContent.startsWith('Question 1 ') || entry.value || guesses.rows.length)
                    throw Error('practice reset');
                el('practice-close').click();
                const split = holdout.feeds[feed];
                const picked = el('holdout').querySelector('tr.selected');
                const rate = split.rates.indexOf(split.selected_eta);
                if(split.prefix_targets + split.crossing_targets + split.later_targets !== rows.length ||
                   parseFloat(picked.cells[0].textContent) !== split.selected_eta ||
                   Math.abs(parseFloat(picked.cells[2].textContent.replaceAll(',','')) -
                     split.later.online[rate].mae) > .000051)
                    throw Error('chronological check '+feed);
                const later = rows.filter(p => p.issued_ms > holdout.cutoff_ms);
                if(el('warning-panel').hidden || el('warning').rows.length !== 3)
                    throw Error('missing warning-time comparison '+feed);
                for(const [i, w] of split.later.warning.entries()) {
                    const cells = el('warning').rows[i].cells;
                    const kept = later.filter(p => p.event_s*1000 - p.issued_ms >= w.minimum_s*1000);
                    const receipt = later.filter(p => p.received_ms - p.issued_ms >= w.minimum_s*1000);
                    if(+cells[1].textContent !== kept.length || +cells[2].textContent !== receipt.length ||
                       [w.online_mae,w.frozen_mae,w.persistence_mae].some((v,j) =>
                           cells[j+3].textContent !== (v == null ? '—' : v.toFixed(3))))
                        throw Error('wrong warning counts or errors '+feed+' '+i);
                }
                for(const mode of ['mae','contribution']) {
                    select('cost', mode);
                    const parts = [split.later.unchanged,split.later.changed];
                    for(const [i, g] of parts.entries()) {
                        const cells = el('groups').rows[i].cells;
                        const display = v => v == null ? '—' : v.toLocaleString('en-US',
                            {minimumFractionDigits:4,maximumFractionDigits:4});
                        if(el('change-panel').hidden || Number(cells[1].textContent) !== g.targets ||
                           ['online','frozen','persistence'].some((key,j) =>
                             cells[j+2].textContent !== display(g[key][mode])))
                            throw Error('wrong error group '+feed+' '+mode);
                    }
                }
                if(+el('target').max !== rows.length || el('calls').rows.length !== 3 ||
                   el('scores').rows.length !== 3 || !el('scope').textContent.includes(rows.length))
                    throw Error('missing forecasts or clocks '+feed);
                for(const method of ['online','frozen','persistence']) {
                    select('method', method);
                    move('target', rows.length);
                    const p = rows.at(-1);
                    const chosen = el('scores').querySelector('tr.selected td');
                    const num = s => Number(s.replaceAll(',',''));
                    if(Math.abs(num(chosen.textContent)-p[method]) > .005001 ||
                        el('issued').textContent !== new Date(p.issued_ms).toISOString().slice(11,23) ||
                        el('measured').textContent !== new Date(p.event_s*1000).toISOString().slice(11,23))
                        throw Error('displayed forecast differs from archive '+feed);
                    checkPlot('trace', 2, rows.length === 1);
                }
            }
            el('play').click();
            const limit = performance.now() + 3000;
            while(+el('target').value === 1 && performance.now() < limit) await frame();
            el('play').click();
            if(+el('target').value <= 1 || el('play').textContent !== 'Play') throw Error('replay controls');
            move('block', 1);
            const before = el('errors').textContent;
            el('flip').click();
            const shift = await json('drift.json');
            if(before === el('errors').textContent || !el('rows').textContent.startsWith(shift.shift_after+1) ||
                !el('recovery').textContent.includes(shift.recovered_after)) throw Error('drift window');
            checkPlot('shift',3);
            for(const detail of document.querySelectorAll('details')) detail.open = true;
            const seeds = await json('drift-seeds.json');
            if(el('seed-panel').hidden || el('seed').options.length !== seeds.draws.length + 1)
                throw Error('missing paired seeds');
            for(const pair of [seeds.draws[0], seeds.draws.at(-1), seeds.medians]) {
                select('seed', pair[0].seed ?? '');
                for(const [i, draw] of pair.entries()) {
                    const cells = el('draws').rows[i].cells;
                    if(cells[2].textContent !== (draw.shock?.online_rmse ?? draw.shock_rmse).toFixed(5) ||
                       cells[4].textContent !== String(draw.recovered_after ?? '—'))
                        throw Error('wrong paired drift results');
                }
            }
            const batches = await json('drift-batches.json');
            const shock = (batches.shift_after - batches.warmup) / batches.window;
            for (const [i, s] of batches.schedules.entries()) {
                if (i === 0) continue;
                select('batch-size', i);
                for (const draw of [s.draws[0],s.draws.at(-1),null]) {
                    select('batch-seed', draw?.seed ?? '');
                    const cells = el('batch-scores').rows[0].cells;
                    const rmse = (draw?.rmse ?? s.median_rmse)[shock];
                    const recovery = draw ? draw.recovered_after : s.median_recovery;
                    if(cells[2].textContent !== rmse.toFixed(4) ||
                       cells[4].textContent !== String(recovery ?? '—') ||
                       !el('batch-missing').textContent.startsWith(s.deliveries+' deliveries'))
                        throw Error('wrong batch delivery result '+i);
                    checkPlot('batch-plot',2);
                }
            }
            const alarms = await json('drift-alarms.json');
            for (const s of alarms.scenarios) {
                select('alarm-case', s.regime);
                for (const d of [s.draws[0], s.draws.at(-1)]) {
                    select('alarm-seed', d.seed);
                    const cells = el('alarm-scores').rows[0].cells;
                    if (cells[1].textContent !== d.after[1].toFixed(5) ||
                        cells[2].textContent !== d.end[1].toFixed(5) ||
                        el('alarm-jump').disabled !== (d.alarm == null) ||
                        !el('alarm-total').textContent.includes('False alarms: '+s.false_alarms) ||
                        el('alarm-outcome').textContent.startsWith('False alarm') !== d.false_alarm)
                        throw Error('wrong reset comparison '+s.regime);
                    move('alarm-block',1);
                    checkPlot('alarm-plot',3);
                    if (d.alarm != null) {
                        el('alarm-jump').click();
                        const k = (d.alarm-alarms.warmup)/alarms.window;
                        if (+el('alarm-block').value !== k ||
                            !el('alarm-current').textContent.includes('takes effect next row'))
                            throw Error('wrong reset time');
                        move('alarm-block', k+1);
                        if (!el('alarm-current').textContent.includes(d.windows[k][1].toFixed(4)))
                            throw Error('wrong post-reset prediction error');
                    }
                }
            }
            const paired = await json('load-comparison.json');
            if(el('paired').rows.length !== 2 ||
                !el('shared').textContent.includes(paired.matched.pairs+' pairs'))
                throw Error('missing matched load windows');
            el('match-panel').open = true;
            await frame();
            const {rows: matches, deltas} = paired.matched;
            const formatDelta = v => (v>0 ? '+' : '') + v.toLocaleString('en-US');
            const logs = await Promise.all(['paced','optimized'].map(async name =>
                (await (await fetch(name+'/windows.jsonl')).text()).trim().split('\n').map(s => JSON.parse(s))));
            const gap = Math.max(...matches.map(r => Math.abs(r.delta.misses)));
            const totalChange = matches.reduce((n, r) => n + r.delta.misses, 0);
            if (!el('matched-misses').textContent.includes(`Total change: ${formatDelta(totalChange)} rows`))
                throw Error('wrong total across matched windows');
            if (+el('match-index').max !== matches.length || el('match-jump').disabled !== (gap===0))
                throw Error('wrong match count or largest gap');
            for (const [metric, stats] of Object.entries(deltas)) {
                select('match-metric',metric);
                const result = el('match-summary').textContent;
                if (!result.includes(`Median change: ${formatDelta(stats.median_x2 / 2)} `) ||
                    !result.includes(`${stats.lower} lower, ${stats.tied} tied, ${stats.higher} higher`) ||
                    (metric !== 'misses' && !el('match-bounds').textContent.includes(
                        `${formatDelta(stats.lo_x2 / 2)} to ${formatDelta(stats.hi_x2 / 2)} ns`)))
                    throw Error('wrong median or bounds: '+metric);
                checkPlot('match-plot',2);
                for (const k of [1,matches.length,'jump']) {
                    if (k === 'jump' && !gap) continue;
                    if (k === 'jump') el('match-jump').click();
                    else move('match-index',k);
                    const i = +el('match-index').value-1;
                    const {baseline:a,candidate:b,delta:d} = matches[i];
                    const answer = el('match-answer').textContent;
                    if ((k === 'jump' ? Math.abs(d.misses) !== gap : i+1 !== k) ||
                        !el('match-caption').textContent.includes(`#${a.window} and optimized #${b.window}`) ||
                        !answer.includes(`deadlines: ${formatDelta(d.misses)} rows`) ||
                        (metric !== 'misses' && d[metric] && !answer.includes(`change: ${formatDelta(d[metric].ns)} ns`)))
                        throw Error('bad matched selection '+i+' '+metric);
                    for (const [j,side] of [a,b].entries()) {
                        const w = logs[j][side.window - 1];
                        const fields = [new Date(side.start_ms).toISOString().slice(11,23),
                            ...[w.late,w.dropped,w.predict_ns?.p99,w.update_ns?.p99,w.response_ns?.p99]
                                .map(x => x?.toLocaleString('en-US') ?? '—')];
                        if (fields.some((v,l) => el('match-values').rows[l].cells[j+1].textContent !== v))
                            throw Error('matched window differs from log '+side.window);
                    }
                    if (document.documentElement.scrollWidth > innerWidth)
                        throw Error('match panel overflow at '+innerWidth);
                }
            }
            const trio = await json('together/comparison.json');
            el('together-panel').open = true;
            await frame();
            const workers = await Promise.all(['a','b','c'].map(async name =>
                (await (await fetch('together/'+name+'/windows.jsonl')).text()).trim().split('\n').map(s => JSON.parse(s))));
            const totalMissed = workers.map(ws => ws.slice(1,23).reduce((n,w) => n+w.late+w.dropped,0));
            if (!el('together-result').textContent.includes(
                `B − A ${formatDelta(totalMissed[1]-totalMissed[0])}, C − B ${formatDelta(totalMissed[2]-totalMissed[1])}`))
                throw Error('wrong missed-offer totals');
            for(const metric of ['misses','predict','update','response']) {
                select('together-metric',metric);
                checkPlot('together-plot',2);
                for(const k of [2,11,23]) {
                    move('together-index',k);
                    const xs = workers.map(ws => ws[k-1]);
                    const read = w => metric==='misses' ? w.late+w.dropped : w[metric+'_ns']?.p99;
                    const [a,b,c] = xs.map(read);
                    const answer = el('together-answer').textContent;
                    const diff = (x,y) => x==null || y==null ? 'no paired samples' : formatDelta(x-y);
                    if (!answer.includes(`Window ${k}: B − A ${diff(b,a)}`) ||
                        !answer.includes(`C − B ${diff(c,b)}`) ||
                        xs.some((w,i) => [w.late,w.dropped,w.late+w.dropped].some((v,j) =>
                            el('together-values').rows[j].cells[i+1].textContent!==v.toLocaleString('en-US'))) ||
                        document.documentElement.scrollWidth > innerWidth)
                        throw Error('simultaneous workers '+metric+' '+k+' at '+innerWidth);
                }
            }
            const widest = trio.widest_control_gap;
            if(el('together-jump').disabled !== (widest.misses_c_minus_b===0))
                throw Error('wrong control gap state');
            if (widest.misses_c_minus_b) {
                el('together-jump').click();
                if(+el('together-index').value !== widest.window || el('together-metric').value !== 'misses')
                    throw Error('wrong largest control gap');
            }
            el('csv-panel').open = true;
            for(const reader of ['original','selected']) {
              const csvStudy = await json(reader==='original' ? 'csv-scale.json' : 'csv-selected.json');
              select('csv-reader',reader);
              for(const mode of ['forecast','changes']) {
                select('csv-mode', mode);
                const costs = el('csv-costs').rows;
                if(costs.length !== 3) throw Error('missing CSV scaling trial');
                for(const [i,t] of csvStudy.trials.entries()) {
                    const run = t[mode];
                    const speed = run.wall_ns.map(ns=>Math.round(1e9*t.rows/ns)).sort((a,b)=>a-b)[1];
                    const cells = [...costs[i].cells].map(c=>c.textContent.replaceAll(',',''));
                    if(+cells[0]!==t.rows || +cells[1]!==speed || +cells[3]!==run.checkpoint_bytes ||
                       (run.peak_bytes==null ? cells[2]!=='—' : Math.abs(+cells[2]-run.peak_bytes/2**20)>.005001))
                        throw Error('CSV scaling table '+mode+' '+t.rows);
                }
                if(!el('csv-pause').textContent.includes(csvStudy.trials.at(-1).pause.toLocaleString('en-US')) ||
                   document.documentElement.scrollWidth > innerWidth)
                    throw Error('CSV scaling panel at '+innerWidth);
              }
            }
            const timings = window.checkedTimings;
            delete window.checkedTimings;
            el('timing-panel').open = true;
            await frame();
            let groupIndex = 0;
            for(const {file, groups} of timings) {
                if(!groups.length) throw Error('no timing experiments in '+file);
                for(const group of groups) {
                    select('timing-group', groupIndex++);
                    const choice = el('timing-group').selectedOptions[0].text;
                    if (!choice || choice.includes('undefined')) throw Error('missing experiment name '+file);
                    for(const key of ['comparison','control']) {
                        select('timing-kind',key);
                        const s = group[key];
                        const ratio = x => x.toLocaleString('en-US',{minimumFractionDigits:3, maximumFractionDigits:3})+'×';
                        const number = node => +node.textContent.replaceAll(',','');
                        const rows = el('timing-rows').rows;
                        const unit = file === 'timing-reproduce.txt' ? 'per poll' : 'per row';
                        if(rows.length !== 8 || !el('timing-source').hasAttribute('download') ||
                           !el('timing-caption').textContent.includes(unit) ||
                           !el('timing-pair').textContent.includes(unit) ||
                           el('timing-source').getAttribute('href') !== file ||
                           !el('timing-result').textContent.includes('ratio: '+ratio(s.median)) ||
                           !el('timing-result').textContent.includes(ratio(s.ratio_of_medians)) ||
                           ![s.left_first,s.right_first].every(v => el('timing-order').textContent.includes(ratio(v))))
                            throw Error('incorrect timing summary '+file+' '+key);
                        for(const [i,r] of group.rounds.entries()) {
                            const p = r[key], cells = rows[i].cells;
                            const side = key === 'comparison' ? ['A','B'] : ['B₁','B₂'];
                            if(cells[1].textContent !== side[+r.right_first] ||
                               Math.abs(number(cells[2])-p.left_ns) > .00501 ||
                               Math.abs(number(cells[3])-p.right_ns) > .00501 ||
                               cells[4].textContent !== ratio(p.left_ns/p.right_ns))
                                throw Error('incorrect timing row '+file+' '+key+' '+i);
                        }
                        move('timing-index',2);
                        if(!el('timing-pair').textContent.includes(ratio(group.rounds[1][key].ratio)) ||
                           el('timing-rows').querySelector('.selected') !== el('timing-rows').rows[1] ||
                           document.documentElement.scrollWidth > innerWidth)
                            throw Error('timing selection or layout '+file+' '+key);
                        checkPlot('timing-plot',2);
                    }
                }
            }
            if(groupIndex !== el('timing-group').options.length) throw Error('missing timing experiment');
            for (const [length, file] of [['short','waits.json'], ['long','waits-long.json'], ['heavy','waits-burst.json'], ['burst','bursts.json']]) {
                const waits = await json(file);
                select('wait-length', length);
                const sample = t => t.window ?? t.report.total;
                for (const mode of ['control','trial']) {
                    select('wait-pair', mode);
                    const pairs = waits.pairs.filter(p => p.control === (mode === 'control'));
                    if (el('waits').rows.length !== pairs.length) throw Error('missing wait trials');
                    const bars = el('rounding').children;
                    if(bars.length !== pairs.length ||
                        [...bars].some(bar => !bar.querySelector('span').clientWidth || /NaN/.test(bar.title)))
                        throw Error('missing bin ranges');
                    if (length === 'short' && !el('rounding-result').textContent.includes(
                        mode === 'control' ? '3 lower, 0 higher, 5 unresolved' : '8 lower, 0 higher, 0 unresolved'))
                        throw Error('rounding check disagrees with the Rust replay');
                    if (el('long-note').hidden !== (length !== 'long' || mode === 'control') ||
                        (length === 'long' && (waits.trial_seconds !== 300 ||
                         !el('rounding-result').textContent.includes(mode === 'control'
                           ? '3 lower, 1 higher, 4 unresolved' : '-2,490,367 to -2,293,761 ns'))))
                        throw Error('five-minute wait results disagree with the Rust replay');
                    if (el('burst-note').hidden !== (length !== 'burst' || mode === 'control') ||
                        (length === 'burst' && !el('rounding-result').textContent.includes(
                        mode === 'control' ? '1 lower, 3 higher, 4 unresolved' : '-262,143 to -1 ns')))
                        throw Error('burst results disagree with the Rust replay');
                    if (el('heavy-note').hidden !== (length !== 'heavy' || mode === 'control') ||
                        (length === 'heavy' && !el('rounding-result').textContent.includes(
                        mode === 'control' ? '3 lower, 2 higher, 3 unresolved' : '-2,424,831 to -2,228,225 ns')))
                        throw Error('burst wait results disagree with the Rust replay');
                    for (const [i, pair] of pairs.entries()) {
                        const cells = el('waits').rows[i].cells;
                        const p99 = t => sample(t).response_ns.p99;
                        const change = (p99(pair.candidate) - p99(pair.baseline)) / 1e6;
                        if(cells[1].textContent !== (pair.baseline_first ? 'A' : 'B') ||
                           Math.abs(Number(cells[4].textContent) - change) > .000501)
                             throw Error('wrong wait pair '+length+' '+mode+' '+i);
                    }
                    for (const [col, side] of [[1,'baseline'],[2,'candidate']]) {
                        const total = get => pairs.reduce((n,p) => n + get(p[side]),0);
                        const count = i => +el('wait-cost').rows[i].cells[col].textContent.replaceAll(',','');
                        const offer = total(t => sample(t).completed + sample(t).dropped);
                        if(count(4) !== total(t => sample(t).late) ||
                           count(5) !== total(t => sample(t).dropped) ||
                           (length === 'burst' ? el('wait-cost').rows.length !== 6 : count(6) !== total(t => t.sleeps)) ||
                           !el('wait-result').textContent.includes(offer.toLocaleString('en-US')))
                           throw Error('wrong wait totals '+length+' '+mode+' '+side);
                    }
                }
            }
            for(const name of ['paced','optimized','unpaced']) {
                select('run', name);
                const report = await json(name+'/report.json');
                const windows = logs[['paced','optimized'].indexOf(name)];
                const quarters = el('memory-quarters').textContent;
                if (windows) {
                    const misses = windows.reduce((n,w) => n+w.late+w.dropped, 0);
                    if (!el('deadlines').textContent.startsWith(misses.toLocaleString('en-US')+' of '))
                        throw Error('missed offer count '+name);
                    const q = Math.floor(windows.length/4);
                    for(const group of [windows.slice(0,q),windows.slice(-q)]) {
                        const rss = group.map(w=>w.end_bytes).sort((a,b)=>a-b);
                        const middle = (rss[(q-1)>>1]+rss[q>>1])/2097152;
                        if (q && !quarters.includes(middle.toFixed(3)+' MiB'))
                            throw Error('wrong median quarter memory '+name);
                    }
                } else if (quarters) throw Error('stale paced memory on unpaced run');
                if(el('windows').rows.length !== Math.ceil(report.total.until_s/report.window_seconds) ||
                    el('latencies').rows.length !== (name === 'unpaced' ? 2 : 3) ||
                    !el('load-error').textContent.includes(report.total.online_rmse.toFixed(5)) ||
                    !el('throughput').textContent.includes(report.total.completed.toLocaleString('en-US')))
                    throw Error('load summary '+name);
                for(const option of el('metric').options) {
                    if(!option.disabled) {
                        select('metric',option.value);
                        checkPlot('history',1);
                    }
                }
                await frame();
                if(document.documentElement.scrollWidth > innerWidth)
                    throw Error('streaming lesson overflow at '+innerWidth);
            }
            return true;
        "#)?;
        ensure!(ok == true, "streaming lesson failed at {width}px");
    }
    browser.eval(
        "el('feed').value='traffic'; el('feed').dispatchEvent(new Event('change')); return true",
    )?;
    let downloads = stream_downloads();
    let archive = super::root()?.join(files).join("streams");
    for &path in downloads {
        let expected = fs::read(archive.join(path)).with_context(|| format!("reading {path}"))?;
        check_stream_download(browser, path, &expected)?;
    }
    check_pilot_links(browser)?;
    println!(
        "Verified three replays, three pilots, half-hour omissions, holdout, traffic lookback, warning times, forecast bands, change probabilities, recent histories, Gaussian likelihoods, Ridge blend, drift, deliveries, alarms, load, window pairs, simultaneous control, trial charts, paired timings and {} downloads at 1280, 390 and 320 px",
        downloads.len()
    );
    Ok(())
}

fn stream_downloads() -> &'static [&'static str] {
    &[
        "SCORES.md",
        "replication.json",
        "capture/replay-72d8c14.json",
        "capture/calendar.json",
        "pilot-2026-12-16/replay.json",
        "pilot-2026-12-16/calendar.json",
        "pilot-2026-12-16/manifest.json",
        "pilot-2026-12-16/report.json",
        "pilot-2026-12-16/events.jsonl",
        "pilot-2026-12-16-long/replay.json",
        "pilot-2026-12-16-long/calendar.json",
        "pilot-2026-12-16-long/manifest.json",
        "pilot-2026-12-16-long/report.json",
        "pilot-2026-12-16-long/events.jsonl",
        "sensitivity.json",
        "traffic.json",
        "horizon.json",
        "intervals.json",
        "endpoints.json",
        "changes.json",
        "recent.json",
        "gaussian.json",
        "blend.json",
        "load-comparison.json",
        "together/comparison.json",
        "together/a/windows.jsonl",
        "together/b/windows.jsonl",
        "together/c/windows.jsonl",
        "timings.json",
        "csv-scale.json",
        "csv-selected.json",
        "drift-batches.json",
        "drift-alarms.json",
        "waits.json",
        "waits-long.json",
        "waits-burst.json",
        "bursts.json",
        "capture/events.jsonl",
        "series/weather.csv",
        "series/traffic.csv",
        "series/bikes.csv",
        "series/sources.json",
        "checkpoints/weather.json",
        "checkpoints/weather-bands.json",
        "checkpoints/traffic.json",
        "checkpoints/bikes.json",
        "checkpoints/traffic-changes.json",
        "checkpoints/bikes-changes.json",
        "checkpoints/traffic-recent.json",
        "checkpoints/bikes-recent.json",
        "checkpoints/traffic-gaussian.json",
        "checkpoints/bikes-gaussian.json",
        "checkpoints/traffic-blend.json",
        "checkpoints/bikes-blend.json",
        "paced/windows.jsonl",
        "optimized/windows.jsonl",
        "unpaced/windows.jsonl",
    ]
}

fn check_pilot_links(browser: &mut Browser) -> Result<()> {
    let link = browser.eval(
        "el('pilot-horizon').value='5';
         el('pilot-group').value='transitions';
         el('pilot-group').dispatchEvent(new Event('change'));
         return el('pilot-link').href",
    )?;
    let link = link.as_str().context("missing pilot link")?;
    for (address, expected) in [
        (link.to_string(), "ready"),
        (
            link.replace("group=transitions", "group=2026-12-14"),
            "error",
        ),
    ] {
        browser.open(&address)?;
        let state = browser.eval(
            "const panel=el('replication-panel'),end=performance.now()+6000;
             while(!['ready','error'].includes(panel.dataset.study) && performance.now()<end) await frame();
             if(!panel.open) throw Error('missing pilot link target');
             if(panel.dataset.study==='ready' && (!el('pilot-caption').textContent.includes('184 shared targets') ||
                !el('pilot-answer').textContent.includes('0.4980 vehicles/h higher') ||
                !el('pilot-other').textContent.includes('26 targets') ||
                !el('pilot-other').textContent.includes('67 targets'))) throw Error('stale pilot selection');
             if(panel.dataset.study==='error' && (!panel.textContent.includes('cohort is unavailable') ||
                el('pilot-scores').rows.length)) throw Error('unexpected pilot fallback');
             return panel.dataset.study",
        )?;
        ensure!(state == expected, "pilot permalink did not preserve cohort");
    }
    Ok(())
}

fn press(browser: &mut Browser, key: &str, code: u8) -> Result<()> {
    for action in ["keyDown", "keyUp"] {
        let text = if key == "Enter" && action == "keyDown" {
            "\r"
        } else {
            ""
        };
        browser.call(
            "Input.dispatchKeyEvent",
            json!({"type":action,"key":key,"code":key,"windowsVirtualKeyCode":code,"text":text}),
        )?;
    }
    Ok(())
}

fn check_stream_download(browser: &mut Browser, path: &str, expected: &[u8]) -> Result<()> {
    let selector = json!(format!(r#"a[download][href="{path}"]"#));
    let link = format!("document.querySelector({selector})");
    // Chrome throttles bursts of clicks. Exercise a real download per
    // format, then hash the other linked bytes inside the browser.
    if matches!(
        path,
        "horizon.json" | "series/traffic.csv" | "capture/events.jsonl"
    ) {
        let bytes = browser
            .download(&format!("{link}.click()"))
            .with_context(|| format!("downloading {path}"))?;
        ensure!(bytes == expected, "wrong stream download: {path}");
        return Ok(());
    }
    let href = browser.eval(&format!(
        "const link={link};
         if (link?.href===new URL({},location.href).href) return link.href;",
        json!(path)
    ))?;
    let url = href
        .as_str()
        .with_context(|| format!("missing or misdirected stream download: {path}"))?;
    check_published_digest(browser, url, &sha256(expected))
        .map_err(|e| anyhow::anyhow!("streams/{path}: {e:#}"))
}

#[test]
#[ignore = "requires Chrome; exercises linked downloads on loopback"]
fn stream_download_recovery() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = "pilot/events.jsonl";
    let bytes = b"\xff\n";
    fs::create_dir(dir.path().join("pilot"))?;
    fs::write(dir.path().join(path), bytes)?;
    fs::write(
        dir.path().join("index.html"),
        format!(r#"<a download href="{path}">Events</a>"#),
    )?;
    let url = site::preview(dir.path().canonicalize()?, 0)?;
    let mut browser = Browser::launch()?;
    browser.open(&url)?;
    browser.eval(
        "const original=window.fetch;
         window.reads=[];
         window.fetch=(url,options)=>{
            if (url!==document.querySelector('a').href || options.cache!=='no-store')
                throw Error('unexpected download');
            if (reads.push(url)===1) return Promise.resolve(new Response('',{status:503}));
            return original(url,options);
         }",
    )?;
    check_stream_download(&mut browser, path, bytes)?;
    ensure!(browser.eval("return reads.length")? == 2);
    // These would be indistinguishable after Response.text() decoding.
    let err = check_stream_download(&mut browser, path, b"\xfe\n").unwrap_err();
    ensure!(err.to_string().contains("SHA-256") && err.to_string().contains(path));
    for change in [
        "document.head.insertAdjacentHTML('beforeend','<base href=\"/elsewhere/\">')",
        "document.querySelector('base').remove(); document.querySelector('a').remove()",
    ] {
        browser.eval(change)?;
        let err = check_stream_download(&mut browser, path, bytes).unwrap_err();
        ensure!(
            err.to_string().contains("missing or misdirected") && err.to_string().contains(path)
        );
    }
    ensure!(browser.eval("return reads.length")? == 3);
    Ok(())
}

fn check_calibration_reader(browser: &mut Browser) -> Result<()> {
    browser.resize(320, 850, 1.)?;
    browser.eval(
        "const chart=el('chart');
         const slider=chart.querySelector('input');
         if (!matchMedia('(prefers-reduced-motion: reduce)').matches ||
             chart.querySelector('.playing') || document.querySelector('.solution').open ||
             !slider.getAttribute('aria-valuetext').includes('1 bin, ECE 0.00, Brier loss 0.81'))
             throw Error('calibration should start paused with the calculation hidden');
         slider.focus()",
    )?;
    press(browser, "ArrowRight", 39)?;
    press(browser, "Tab", 9)?;
    ensure!(
        browser.eval("return document.activeElement.hash")? == "#result-calibration-gap-1",
        "Tab did not reach the two-bin comparison"
    );
    press(browser, "Tab", 9)?;
    ensure!(
        browser.eval("return document.activeElement.matches('.solution summary')")? == true,
        "Tab did not reach the calibration solution"
    );
    press(browser, "Enter", 13)?;
    browser.eval(
        "await frame();
         const slider=el('chart').querySelector('input');
         const label=slider.getAttribute('aria-valuetext');
         const answer=document.querySelector('.solution');
         if (!label.includes('2 bins, ECE 0.90, Brier loss 0.81') ||
             el('chart').querySelector('img').alt!==label || !answer.open ||
             !answer.innerText.includes('Bins: 2   ECE: 0.90   Brier: 0.81') ||
             document.documentElement.scrollWidth>innerWidth)
             throw Error('keyboard calibration check failed: '+label+' '+answer.open)",
    )?;
    Ok(())
}

fn check_anchor(browser: &mut Browser, id: &str) -> Result<()> {
    let direction = browser.eval(
        "const chart=el('chart'), slider=chart.querySelector('input');
         if (!matchMedia('(prefers-reduced-motion: reduce)').matches || chart.querySelector('.playing'))
             throw Error('unexpected motion');
         if (document.querySelectorAll('.anchors tbody tr').length!==Number(slider.max)+1)
             throw Error('missing result rows');
         chart.querySelector('button').focus();
         return slider.valueAsNumber===Number(slider.max) ? -1 : 1",
    )?;
    press(browser, "Tab", 9)?;
    let before = browser.eval("return document.activeElement.valueAsNumber")?;
    let step = direction.as_i64().context("missing direction")?;
    if step > 0 {
        press(browser, "ArrowRight", 39)?;
    } else {
        press(browser, "ArrowLeft", 37)?;
    }
    press(browser, "Tab", 9)?;
    press(browser, "Enter", 13)?;
    let row = browser.eval(
        "await frame();
         const row=document.querySelector(':target'), slider=el('chart').querySelector('input');
         if (!row || row!==document.activeElement ||
             ![...row.cells].every(c=>slider.getAttribute('aria-valuetext').includes(c.textContent)))
             throw Error('keyboard link did not focus the displayed result');
         return row.id",
    )?;
    let selected = before.as_i64().context("missing initial setting")? + step;
    ensure!(
        row == format!("result-{id}-{selected}"),
        "wrong result target: {row}"
    );
    Ok(())
}

fn check_books(
    browser: &mut Browser,
    url: &str,
    generated: Option<&std::path::Path>,
) -> Result<()> {
    let root = super::root()?;
    browser.resize(320, 850, 1.)?;
    for (id, _) in BOOKS {
        browser.open(&format!("{url}notebooks/{id}.html"))?;
        charts::ready(browser, id)?;
        if id == "calibration-gap" {
            check_calibration_reader(browser)?;
        }
        let downloaded = browser.download("document.querySelector('a[download]').click()")?;
        ensure!(
            downloaded == fs::read(root.join(format!("notebooks/{id}.ipynb")))?,
            "wrong {id} download"
        );
        let cells: Value = serde_json::from_slice(&downloaded)?;
        let expected: Vec<_> = cells["cells"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|cell| cell["cell_type"] == "code")
            .map(|cell| {
                serde_json::from_value::<Vec<String>>(cell["source"].clone()).map(|s| s.concat())
            })
            .collect::<Result<_, _>>()?;
        let visible = browser.eval(
            "
            const chart=document.querySelector('[data-chart]');
            const code=[...document.querySelectorAll('code.language-rust')];
            el('showCode').click();
            if (code.some(c=>c.getClientRects().length) || !chart.clientHeight)
                throw Error('reading mode should hide only code cells');
            el('showCode').click();
            if (code.some(c=>!c.getClientRects().length)) throw Error('hidden Rust cell');
            const width=document.documentElement.scrollWidth;
            if (width>innerWidth)
                throw Error(`${chart.dataset.chart} notebook is ${width}px wide at ${innerWidth}px`);
            await Promise.all([...document.querySelectorAll('.reader img')].map(el=>el.decode()));
            return code.map(el=>el.textContent.trimEnd())
        ",
        )?;
        ensure!(
            visible == json!(expected),
            "reader changed the code in {id}"
        );
        check_anchor(browser, id).with_context(|| format!("checking {id} keyboard input"))?;
        if let Some(dir) = generated {
            let replay =
                browser.download("document.querySelector('.reader a[download]').click()")?;
            ensure!(
                replay == fs::read(dir.join(format!("{id}-motion.svg")))?,
                "wrong SVG replay"
            );
        }
    }
    // Load a link from a fresh document, below the chart's lazy-load threshold.
    for (id, frame) in [("variance-layout", 6), ("ridge-cv", 14)] {
        browser.open(&format!("{url}notebooks/{id}.html#result-{id}-{frame}"))?;
        charts::ready(browser, id)?;
        let target = browser.eval(
            "const chart=el('chart');
             const slider=chart.querySelector('input');
             if (chart.querySelector('img').alt!==slider.getAttribute('aria-valuetext') ||
                 chart.nextElementSibling.querySelector('a').hash!==location.hash)
                 throw Error('chart and link disagree');
             return slider.valueAsNumber",
        )?;
        ensure!(target == frame, "wrong reopened setting for {id}: {target}");
    }
    if generated.is_some() {
        charts::reader_recovery(browser, url)?;
    }
    browser.open(&format!("{url}notebooks/kmeans-motion.svg"))?;
    ensure!(
        browser
            .eval("return getComputedStyle(document.querySelector('.step')).display==='none'")?
            == true,
        "replay ignored reduced motion"
    );
    browser.call(
        "Emulation.setEmulatedMedia",
        json!({"features":[{"name":"prefers-reduced-motion","value":"no-preference"}]}),
    )?;
    let replay=browser.eval("
        const svg=document.documentElement;
        svg.pauseAnimations();
        return [.1,1.2,2.3,3.4,4.5].map(t=>{
            svg.setCurrentTime(t);
            return [...document.querySelectorAll('.step')].findIndex(g=>getComputedStyle(g).visibility==='visible');
        });
    ")?;
    ensure!(
        replay == json!([0, 1, 2, 3, -1]),
        "unexpected animated SVG sequence: {replay}"
    );
    Ok(())
}

// Rustdoc embeds docs/svm.md at a different depth than the source guide.
// Resolve the rendered links in Chrome. Check repository paths locally so
// that a new proof or example can be verified before it reaches main.
fn check_svm_guide(browser: &mut Browser, docs: &str) -> Result<()> {
    browser.open(&format!("{docs}sklearn_rust/svm/index.html"))?;
    let sources: Vec<String> = serde_json::from_value(browser.eval(
        r#"
        const repo = new URL('https://github.com/dmoliveira/scikit-learn-in-rust/blob/main/');
        const files = new Set();
        for (const a of document.querySelectorAll('.docblock a[href]')) {
            const u = new URL(a.href);
            if (u.href.startsWith(repo.href)) {
                files.add(decodeURIComponent(u.pathname.slice(repo.pathname.length)));
            } else if (u.origin === location.origin) {
                if (u.pathname === location.pathname) {
                    if (u.hash && !el(decodeURIComponent(u.hash.slice(1))))
                        throw Error('missing SVM section '+u.hash);
                } else if (!(await fetch(u, {method:'HEAD'})).ok) {
                    throw Error('missing SVM link '+u.href);
                }
            }
        }
        return [...files];
    "#,
    )?)?;
    ensure!(!sources.is_empty(), "missing SVM guide source links");
    let root = super::root()?;
    for path in sources {
        ensure!(root.join(&path).is_file(), "missing SVM source: {path}");
    }
    Ok(())
}

#[test]
#[ignore = "requires Chrome and cargo doc --no-deps"]
fn svm_guide_links() -> Result<()> {
    let url = site::preview(super::root()?.join("target/doc").canonicalize()?, 0)?;
    check_svm_guide(&mut Browser::launch()?, &url)
}

#[test]
#[ignore = "requires Chrome and cargo xtask notebooks"]
fn notebook_readers() -> Result<()> {
    let root = super::root()?;
    let temp = tempfile::tempdir_in(root.join("target"))?;
    for name in [
        "motion.js",
        "highlight.js",
        "style.css",
        "notebooks.css",
        "space.woff2",
        "plex.woff2",
        "mark.svg",
    ] {
        fs::copy(root.join("docs").join(name), temp.path().join(name))?;
    }
    let books = temp.path().join("notebooks");
    site::copy_tree(&root.join("target/notebooks"), &books)?;
    let url = site::preview(temp.path().to_owned(), 0)?;
    check_books(&mut Browser::launch()?, &url, Some(&books))
}

#[test]
#[ignore = "requires Chrome and the public Pages deployment"]
fn published_notebook_controls() -> Result<()> {
    check_books(
        &mut Browser::launch()?,
        "https://dmoliveira.github.io/scikit-learn-in-rust/",
        None,
    )
}

pub fn lessons() -> Result<()> {
    let url = site::serve(0)?;
    let mut browser = Browser::launch()?;
    browser.resize(1280, 850, 1.)?;
    browser.open(&format!("{url}#python-api"))?;
    let bound = super::catalog::entries()?
        .iter()
        .filter(|e| e.python)
        .count();
    let matches = browser.eval(
        "const start=performance.now();
        while(el('boundCount').textContent==='…' && performance.now()-start<5000)await frame();
        return el('matches').textContent",
    )?;
    ensure!(
        matches
            .as_str()
            .is_some_and(|s| s.ends_with(&format!("of {bound} estimators"))),
        "incorrect catalog filter: {matches}"
    );
    let mut snippets = vec![];
    let error = browser.eval(
        "
        const {models} = await import('./models.js');
        const {diffusion} = await import('./kernel-data.js');
        const spread = models.find(m=>m.id==='label-spreading');
        return Math.max(...diffusion.map(([, , reference],i) =>
            Math.abs(spread.build(5*(i+1)).height(.61,.42)-reference)));
    ",
    )?;
    ensure!(
        error.as_f64().is_some_and(|e| e < 1e-11),
        "label spreading disagrees with Rust at the held-out point: {error}"
    );
    let error = browser.eval(
        "
        const {models} = await import('./models.js');
        const {probes,estimates} = await import('./imputation-data.js');
        const model = models.find(m=>m.id==='knn-imputer');
        return Math.max(...estimates.flatMap((reference,i) => {
            const {height}=model.build(i+1);
            return probes.map((p,j)=>Math.abs(height(...p)-reference[j]));
        }));",
    )?;
    ensure!(
        error.as_f64().is_some_and(|e| e < 1e-12),
        "imputation disagrees with Rust: {error}"
    );
    let error = browser.eval(
        "
        const {models} = await import('./models.js');
        const {checks,posteriors} = await import('./uncertainty-data.js');
        const model = models.find(m=>m.id==='bayesian-ridge');
        return Math.max(...posteriors.flatMap(([,reference],i) => {
            const {height}=model.build(i);
            return checks.map((p,j)=>Math.abs(height(...p)-reference[j]));
        }));",
    )?;
    ensure!(
        error.as_f64().is_some_and(|e| e < 1e-12),
        "Bayesian predictive uncertainty disagrees with Rust: {error}"
    );
    let error = browser.eval(
        "
        const {models} = await import('./models.js');
        const {rates,rateChecks} = await import('./rate-data.js');
        const {sketches,angleChecks} = await import('./projection-data.js');
        const poisson = models.find(m=>m.id==='poisson');
        const projection = models.find(m=>m.id==='random-projection');
        const errors = rates.flatMap(([,ref],i)=>{
            const {height} = poisson.build(10+5*i);
            return rateChecks.map((p,j)=>Math.abs(height(...p)-ref[j]));
        });
        return Math.max(...errors,...sketches.flatMap(([,,ref],i)=>{
            const {height} = projection.build(8*(i+1));
            return angleChecks.map((p,j)=>Math.abs(2*height(...p)-ref[j]));
        }));",
    )?;
    ensure!(
        error.as_f64().is_some_and(|e| e < 1e-12),
        "rate or distance surface disagrees with Rust: {error}"
    );
    let error=browser.eval("
        const {models}=await import('./models.js');
        const {clusterChecks,lloyd,stream,divisions,modes,exemplars,massFits,massChecks,wardCuts,birchTrees,
               prefixes,strengths,partitions}=await import('./cluster-data.js');
        const {mapChecks,stressMaps,paths,localMaps,islands}=await import('./manifold-data.js');
        const {pairedChecks,crossSvd,canonical}=await import('./paired-data.js');
        const {penaltyChecks,groupFits,validations}=await import('./penalty-data.js');
        const {robustChecks,pursuitFits,angleFits,huberFits,consensusFits}=await import('./robust-data.js');
        const {validationChecks,planes,deletedFits,marginFits,logitFits,durationFits}=await import('./validation-data.js');
        const {onlineChecks,windFits,frontFits,supportFits,audioFits,factorFits,batchChecks,batchFits,rainChecks,rainFitsByCutoff}=await import('./online-data.js');
        const {nmfChecks,noteFits,pickupFits,topicChecks,topicFits}=await import('./nonnegative-data.js');
        const {sparseChecks,brushFits,thermalFits,noteChecks,centeredFits}=await import('./sparse-data.js');
        const {marginalChecks,parcelFits,rainFits}=await import('./marginal-data.js');
        const {featureChecks,contourFits,gateFits,cafeFits,fdrChecks,fdrFits,varianceChecks,varianceFits,rfecvChecks,rfecvFits}=await import('./feature-data.js');
        const {sigmoidChecks,sigmoidFits,sensorChecks,sensorFits}=await import('./kernel-data.js');
        const {voteChecks,voteFits,fourthChecks,fourthFits}=await import('./forest-data.js');
        const specs=[['kmeans',lloyd],['mini-batch',stream],['bisecting',divisions],
                     ['mean-shift',modes],['affinity',exemplars],['ward',wardCuts],
                     ['birch',birchTrees],['optics',prefixes],['hdbscan',strengths],['spectral',partitions],
                     ['mds',stressMaps,mapChecks],['isomap',paths,mapChecks],
                     ['lle',localMaps,mapChecks],['tsne',islands,mapChecks],
                     ['pls',crossSvd,pairedChecks],['cca',canonical,pairedChecks],
                     ['multitask',groupFits,penaltyChecks],['elastic-cv',validations,penaltyChecks],
                     ['pursuit',pursuitFits,robustChecks],['lasso-lars',angleFits,robustChecks],
                     ['huber',huberFits,robustChecks],['ransac',consensusFits,robustChecks],
                     ['ridge',planes,validationChecks],['ridge-cv',deletedFits,validationChecks],
                     ['ridge-classifier',marginFits,validationChecks],['logistic-cv',logitFits,validationChecks],
                     ['quantile',durationFits,validationChecks],['sgd-regression',windFits,onlineChecks],
                     ['sgd-classifier',frontFits,onlineChecks],['one-class',supportFits,onlineChecks],
                     ['fastica',audioFits,onlineChecks],['factor-analysis',factorFits,onlineChecks],
                     ['nmf',noteFits,nmfChecks],['mini-batch-nmf',pickupFits,nmfChecks],
                     ['topic-mixtures',topicFits,topicChecks],['dictionary',brushFits,sparseChecks],
                     ['sparse-pca',thermalFits,sparseChecks],['quantile-map',parcelFits,marginalChecks],
                     ['power-map',rainFits,marginalChecks],['bins',contourFits,featureChecks],
                     ['splines',gateFits,featureChecks],['target-encoding',cafeFits,featureChecks],
                     ['select-fdr',fdrFits,fdrChecks],['weighted-dbscan',massFits,massChecks],
                     ['sigmoid-step',sigmoidFits,sigmoidChecks],
                     ['variance-layout',varianceFits,varianceChecks],
                     ['batch-loss',batchFits,batchChecks],['rfecv-step',rfecvFits,rfecvChecks],
                     ['blank-note',centeredFits,noteChecks],['repeat-sensor',sensorFits,sensorChecks],
                     ['signed-votes',voteFits,voteChecks],['fourth-row',fourthFits,fourthChecks],
                     ['rain-rule',rainFitsByCutoff,rainChecks]];
        let max=0;
        for(const [id,fits,checks=clusterChecks] of specs) {
            const model=models.find(m=>m.id===id);
            const [lo,hi,step]=model.range;
            if(Math.round((hi-lo)/step)+1!==fits.length) throw Error('slider size: '+id);
            const tolerance=id==='lle'?5.01e-7:1e-12;
            for(let i=0;i<fits.length;i++) {
                const field=model.build(id==='affinity'?hi-step*i:lo+step*i);
                const expected=fits[i].at(-1);
                checks.forEach((p,j)=>{
                     if(!Number.isFinite(field.height(...p)))throw Error('invalid height: '+id);
                     if(id==='signed-votes' && (field.winner(...p)!==fits[i][1][j] ||
                        field.height(...p)*4-2!==expected[j]))throw Error('wrong vote at '+i+' sample '+j);
                    const error=Math.abs(field.probe(...p)-expected[j])/tolerance;
                    if(!(error<=1))throw Error('probe mismatch: '+id+' setting '+i+' sample '+j);
                    max=Math.max(max,error);
                });
            }
        }
        return max;")?;
    ensure!(
        error.as_f64().is_some_and(|v| v <= 1.),
        "surface probes exceeded tolerance by a factor of {error}"
    );
    for width in [1280, 390] {
        check_viewer(&mut browser, width)?;
        let probes=browser.eval("const a=el('offset'), read=()=>el('projectionResult').value;
            a.value=10;el('svd').click(); const first=read();a.value=1;a.oninput();const next=read();
            el('pca').click();return [first,next,read()]")?;
        for (actual, expected) in probes.as_array().unwrap().iter().zip([
            "(10, 0) · error 3.00",
            "(0, 3) · error 1.00",
            "(1, 3) · error 0.00",
        ]) {
            ensure!(
                actual.as_str().is_some_and(|s| s.ends_with(expected)),
                "wrong reconstruction {actual}"
            );
        }
        let lessons: Vec<String> = serde_json::from_value(browser.eval(
            "
            const out=[];
            for(const button of document.querySelectorAll('.lessons button')) {
                button.click();
                if(button.getAttribute('aria-pressed')!=='true') throw Error('inactive lesson');
                for(const lang of ['rust','python']){
                    el(lang).click();
                    if(document.documentElement.scrollWidth>innerWidth || !el('sample').textContent)
                        throw Error('empty or overflowing '+button.textContent);
                    if(lang==='rust')out.push(el('sample').textContent);
                }
            }
            return out;",
        )?)?;
        ensure!(!lessons.is_empty(), "no lessons rendered");
        if snippets.is_empty() {
            snippets = lessons;
        } else {
            ensure!(lessons == snippets, "mobile snippets differ");
        }
    }
    check_motion(&mut browser)?;
    ensure!(
        browser.eval("return el('evidenceLink').href")? == format!("{url}reliability/"),
        "missing link to estimator evidence"
    );
    ensure!(
        browser.eval("return el('streamLink').href")? == format!("{url}streams/"),
        "missing link to streaming lesson"
    );
    check_benchmarks(&mut browser, &url)?;
    check_svm_guide(&mut browser, &format!("{url}api/"))?;
    check_evidence(&mut browser, &url)?;
    check_streams(&mut browser, &url, site::SITE)?;
    charts::gallery_recovery(&mut browser, &url)?;
    check_books(
        &mut browser,
        &url,
        Some(&std::path::Path::new(site::SITE).join("notebooks")),
    )?;
    browser.call("Page.addScriptToEvaluateOnNewDocument",json!({"source":"
        const get=HTMLCanvasElement.prototype.getContext;
        HTMLCanvasElement.prototype.getContext=function(type,...opts){return type==='webgl2'?null:get.call(this,type,...opts)}"}))?;
    browser.open(&format!("{url}?static#models/knn"))?;
    let posters = browser.eval(
        "const menu=el('modelSelect'), poster=el('poster');
        if(menu.value!=='knn' || !el('modelValue').hidden || !el('playModel').hidden || !el('playPreview').hidden)
            throw Error('static preview controls');
        for(const option of menu.options){
            menu.value=option.value;
            menu.dispatchEvent(new Event('change'));
            await poster.decode();
            if(!poster.src.endsWith('/'+option.value+'.webp') || poster.src!==el('staticFigure').href
               || !poster.alt || poster.naturalWidth!==1080 || poster.naturalHeight!==732)
                throw Error('incorrect static preview for '+option.value);
        }
        return menu.options.length",
    )?;
    drop(browser);
    let code: String = snippets
        .iter()
        .enumerate()
        .map(|(i, rust)| {
            format!("mod lesson_{i} {{\n{rust}\n#[test] fn run() {{ main().unwrap(); }}\n}}\n")
        })
        .collect();
    super::external(&code, false, true)?;
    println!(
        "Verified {} Rust lessons, {} animated notebooks, paired benchmarks, 3D playback, downloads, {posters} WebP fallbacks and both layouts",
        snippets.len(),
        BOOKS.len()
    );
    Ok(())
}

fn local_digest(local: &str) -> Result<String> {
    Ok(sha256(
        &fs::read(super::root()?.join(local)).with_context(|| format!("reading {local}"))?,
    ))
}

fn check_published_digest(browser: &mut Browser, filename: &str, expected: &str) -> Result<()> {
    #[derive(serde::Deserialize)]
    enum Read {
        Digest(String),
        Http {
            status: u16,
            retry_after: Option<String>,
        },
        Rejected(String),
    }

    let request = format!(
        r#"
        let bytes;
        try {{
            const r=await fetch({},{{cache:'no-store'}});
            if(!r.ok) return {{Http:{{status:r.status,retry_after:r.headers.get('Retry-After')}}}};
            bytes=await r.arrayBuffer();
        }} catch (error) {{
            return {{Rejected:String(error)}};
        }}
        const hash=await crypto.subtle.digest('SHA-256',bytes);
        return {{Digest:Array.from(new Uint8Array(hash),b=>b.toString(16).padStart(2,'0')).join('')}};
    "#,
        json!(filename)
    );
    let mut fetch = || -> Result<Read> {
        let response = browser.eval(&request).with_context(|| {
            format!("checking published {filename}, expected SHA-256 {expected}")
        })?;
        Ok(serde_json::from_value(response)?)
    };
    // Re-read just this file once, never a digest mismatch or a server's
    // explicit request to wait. Report a recovered outage as well.
    let mut response = fetch()?;
    if let Read::Http {
        status: status @ 502..=504,
        retry_after: None,
    } = response
    {
        eprintln!("HTTP {status} for {filename}; retrying this file once");
        std::thread::sleep(std::time::Duration::from_secs(1));
        response = fetch()?;
    }
    let actual = match response {
        Read::Digest(hash) => hash,
        Read::Http {
            status,
            retry_after,
        } => {
            let delay = retry_after
                .map(|value| format!("; Retry-After: {value}"))
                .unwrap_or_default();
            anyhow::bail!(
                "HTTP {status} for published {filename}{delay}; expected SHA-256 {expected}"
            )
        }
        Read::Rejected(message) => anyhow::bail!(
            "browser fetch rejected for published {filename}: {message}; expected SHA-256 {expected}"
        ),
    };
    ensure!(
        actual == expected,
        "published {filename} differs from checkout: SHA-256 {actual}, expected {expected}"
    );
    Ok(())
}

#[test]
#[ignore = "requires Chrome; simulates temporary Pages failures over loopback"]
fn published_file_recovery() -> Result<()> {
    let url = site::preview(super::root()?.join("docs"), 0)?;
    let mut browser = Browser::launch()?;
    browser.open(&format!("{url}estimators.json"))?;
    for (statuses, delay, requests, error) in [
        (vec![503, 200], false, 2, None),
        (vec![502, 504], false, 2, Some("HTTP 504")),
        (vec![504, 200], false, 2, Some("SHA-256")),
        (vec![200], false, 1, Some("SHA-256")),
        (vec![404], false, 1, Some("HTTP 404")),
        (vec![429], false, 1, Some("HTTP 429")),
        (
            vec![503],
            true,
            1,
            Some("HTTP 503 for published viewer.js; Retry-After: 60"),
        ),
        (vec![0], false, 1, Some("browser fetch rejected")),
        (vec![502, 0], false, 2, Some("browser fetch rejected")),
    ] {
        browser.eval(&format!(
            r#"
            window.originalFetch ??= window.fetch;
            window.calls = 0;
            const statuses = {};
            window.fetch = async (file, options) => {{
                if(options.cache!=='no-store') throw Error('unexpected cache policy');
                const status = statuses[window.calls++];
                if (status === 0) throw new TypeError('Failed to fetch');
                if (status === 200 && {}) return window.originalFetch(file, options);
                const headers = {} ? {{'Retry-After':'60'}} : {{}};
                return new Response('wrong bytes', {{status, headers}});
            }}"#,
            json!(statuses),
            error.is_none(),
            delay
        ))?;
        let expected = published_digest("viewer.js")?;
        let result = check_published_digest(&mut browser, "viewer.js", &expected);
        if let Some(message) = error {
            let diagnostic = result.unwrap_err().to_string();
            ensure!(
                diagnostic.contains(message)
                    && diagnostic.contains("viewer.js")
                    && diagnostic.contains(&expected),
                "{diagnostic}"
            );
        } else {
            result?;
        }
        ensure!(browser.eval("return window.calls")? == requests);
    }
    Ok(())
}

fn inventory() -> Result<Vec<(String, String)>> {
    let mut paths = Vec::new();
    for filename in [
        "estimators.json",
        "index.html",
        "models.js",
        "playbook.js",
        "viewer.js",
        "style.css",
        "viewer.css",
        "highlight.js",
        "motion.js",
        "notebooks.css",
        "research/notebook-anchors.json",
        "benchmarks/index.html",
        "benchmarks/experiments.html",
        "benchmarks/editions.js",
        "benchmarks/report.json",
        "benchmarks/report.csv",
        "benchmarks/benchatlas.html",
        "benchmarks/benchatlas.css",
        "benchmarks/benchatlas-data.js",
        "benchmarks/benchatlas.js",
        "benchmarks/written-report.js",
        "benchmarks/atlas-v9.html",
        "benchmarks/atlas.css",
        "benchmarks/atlas.js",
        "benchmarks/atlas-plots.js",
        "research/fraud-selection.jsonl",
        "research/fraud-holdout.jsonl",
        "research/benchatlas-v5/bytecode.jsonl",
        "research/benchatlas-v5/uncached-candidate.jsonl",
        "research/extra-trees.jsonl",
        "research/forest-lanes.jsonl",
        "research/binary-counts.jsonl",
        "research/forest-lanes-bike.jsonl",
        "research/forest-lanes-pilots.jsonl",
        "research/isolation-paths.jsonl",
        "research/isolation-paths-batches.jsonl",
        "research/housing-neighborhood.jsonl",
        "research/housing-neighborhood-confirm.jsonl",
        "research/ordered-gradients.jsonl",
        "research/ordered-recheck.jsonl",
        "research/ordered-resident.jsonl",
        "research/ordered-refits.jsonl",
        "research/ordered-response-smoke.jsonl",
        "research/ordered-refit-smoke.jsonl",
        "research/ordered-logits.jsonl",
        "research/ordered-slopes.jsonl",
        "research/binary-logistic.jsonl",
        "research/softmax-tiles.jsonl",
        "research/softmax-tiles-phases.jsonl",
        "research/softmax-tiles-rejected.jsonl",
        "research/logistic-query.jsonl",
        "research/logistic-snapshot-pilots.jsonl",
        "research/logistic-query-wrappers.jsonl",
        "research/logistic-blocks-python.jsonl",
        "research/binary-logistic-confirm.jsonl",
        "research/binary-logistic-before.jsonl",
        "research/binary-logistic-after.jsonl",
        "research/first-maximum.jsonl",
        "research/first-maximum-pilot.jsonl",
        "research/first-maximum-resident.jsonl",
        "research/ridge-query-wide.jsonl",
        "research/ridge-query-wide-confirm.jsonl",
        "research/ridge-query-wide-resident.jsonl",
        "research/ridge-query-first.jsonl",
        "research/ridge-query.jsonl",
        "research/ridge-query-confirm.jsonl",
        "research/ridge-query-resident.jsonl",
        "research/ridge-query-pilot.jsonl",
        "research/ridge-query-products.jsonl",
        "research/ridge-query-products-confirm.jsonl",
        "research/ridge-query-products-resident.jsonl",
        "research/ridge-query-small-before.jsonl",
        "research/ridge-query-small-first.jsonl",
        "research/ridge-query-small-after.jsonl",
        "research/ridge-query-small-wide.jsonl",
        "research/ridge-products.jsonl",
        "research/ridge-products-classifiers.jsonl",
        "research/ridge-output-check.jsonl",
        "research/histogram-training.jsonl",
        "research/histogram-training-confirm.jsonl",
        "research/histogram-scans.jsonl",
        "research/histogram-bins.jsonl",
        "research/histogram-bins-confirm.jsonl",
        "research/histogram-bins-responses.jsonl",
        "research/histogram-bins-regressors.jsonl",
        "research/histogram-bins-pilots.jsonl",
        "research/histogram-scans-confirm.jsonl",
        "research/histogram-scans-responses.jsonl",
        "research/histogram-scans-pilots.jsonl",
        "research/lloyd-products.jsonl",
        "research/lloyd-products-initial.jsonl",
        "research/lloyd-products-explicit.jsonl",
        "research/lloyd-products-native.jsonl",
        "research/lloyd-products-probes.jsonl",
        "research/lloyd-products-resident.jsonl",
        "research/lloyd-bounds-confirm.jsonl",
        "research/lloyd-bounds.jsonl",
        "research/lloyd-bounds-repeat.jsonl",
        "research/lloyd-bounds-finite.jsonl",
        "research/lloyd-bounds-native.jsonl",
        "research/lloyd-bounds-updates.jsonl",
        "research/lloyd-bounds-add.jsonl",
        "research/lloyd-bounds-predict.jsonl",
        "research/lloyd-bounds-phases.jsonl",
        "research/lloyd-bounds-early.jsonl",
        "research/lloyd-bounds-single.jsonl",
        "research/lloyd-bounds-pilots.jsonl",
        "research/lloyd-tiles.jsonl",
        "research/lloyd-tiles-phases.jsonl",
        "research/lloyd-tiles-rejected.jsonl",
        "research/bike-calendar.jsonl",
        "research/bike-calendar-lookup.jsonl",
        "research/bike-losses.jsonl",
        "research/bike-losses-initial.jsonl",
        "research/bike-losses-slopes.jsonl",
        "research/scifact-postings.jsonl",
        "research/scifact-postings-first.jsonl",
        "research/csr-input-buffers.jsonl",
        "research/dense-ridge-response-paired.jsonl",
        "research/dense-ridge-response-confirm.jsonl",
        "research/dense-ridge-response-before.jsonl",
        "research/dense-ridge-response-after.jsonl",
        "research/benchatlas-746357ff/paired.jsonl",
        "research/benchatlas-746357ff/quality.jsonl",
        "research/benchatlas-746357ff/ecg-training.json",
        "reliability/index.html",
        "reliability/style.css",
        "reliability/app.js",
        "reliability/evidence.json",
        "streaming-lesson.html",
        "streams/index.html",
        "streams/style.css",
        "streams/app.js",
        "streams/README.md",
        "streams/online.md",
        "streams/SCORES.md",
        "streams/checkpoints/README.md",
        "streams/checkpoints/CLOCKS.md",
        "streams/before.json",
        "streams/after.json",
        "streams/control.json",
        "streams/paired.json",
        "streams/scalar-before.json",
        "streams/scalar-after.json",
        "streams/scalar-control.json",
        "streams/scalar-paired.json",
        "streams/sparse-before.json",
        "streams/sparse-after.json",
        "streams/sparse-repeat-before.json",
        "streams/sparse-repeat-after.json",
        "streams/dense-before.json",
        "streams/dense-after.json",
        "streams/dense-control.json",
        "streams/dense-paired.json",
        "streams/borrowed-before.json",
        "streams/borrowed-after.json",
        "streams/borrowed-control.json",
        "streams/borrowed-paired.json",
        "streams/dense-sparse-before.json",
        "streams/dense-sparse-after.json",
        "streams/dense-sparse-repeat-before.json",
        "streams/dense-sparse-repeat-after.json",
        "streams/capture/manifest.json",
        "streams/capture/report.json",
        "streams/timeline.json",
        "streams/drift.json",
        "streams/drift-seeds.json",
        "streams/holdout.json",
        "streams/load-comparison.json",
        "streams/together/recording.json",
        "streams/together/a/report.json",
        "streams/together/b/report.json",
        "streams/together/c/report.json",
        "streams/paced/report.json",
        "streams/optimized/report.json",
        "streams/unpaced/report.json",
    ] {
        paths.push((filename.to_owned(), format!("docs/{filename}")));
    }
    for entry in fs::read_dir(super::root()?.join("docs/research"))? {
        let entry = entry?;
        let dir = entry.file_name();
        let dir = dir.to_string_lossy();
        if dir.starts_with("benchatlas-") && entry.path().join("screen.jsonl").is_file() {
            for file in ["screen.jsonl", "report.md"] {
                let filename = format!("research/{dir}/{file}");
                paths.push((filename.clone(), format!("docs/{filename}")));
            }
        }
    }
    for (id, _) in BOOKS {
        let filename = format!("notebooks/{id}.ipynb");
        paths.push((filename.clone(), filename));
    }
    Ok(paths)
}

fn published_digest(path: &str) -> Result<String> {
    // Resolve only names the full audit uses, before opening the browser.
    if let Some(file) = path.strip_prefix("streams/") {
        if file.starts_with("timing-") && file.ends_with(".txt") {
            return timings::expected(&super::root()?.join("docs/streams"), file);
        }
        if stream_downloads().contains(&file) {
            return local_digest(&format!("docs/{path}"));
        }
    }
    let (_, local) = inventory()?
        .into_iter()
        .find(|(name, _)| name == path)
        .with_context(|| format!("not in the published inventory: {path}"))?;
    local_digest(&local)
}

#[test]
fn recheck_uses_the_published_inventory() -> Result<()> {
    for path in [
        "research/lloyd-products-resident.jsonl",
        "streams/timing-constant.txt",
        "streams/series/traffic.csv",
        "research/benchatlas-v9/screen.jsonl",
    ] {
        assert_eq!(
            published_digest(path)?,
            local_digest(&format!("docs/{path}"))?
        );
    }
    let notebook = format!("notebooks/{}.ipynb", BOOKS[0].0);
    assert_eq!(published_digest(&notebook)?, local_digest(&notebook)?);
    for path in [
        "../Cargo.toml",
        "streams/timing-unknown.txt",
        "/viewer.js",
        "https://example.com",
        "viewer.js?other",
        "streams/../viewer.js",
    ] {
        assert!(published_digest(path).is_err(), "{path}");
    }
    Ok(())
}

const PAGES: &str = "https://dmoliveira.github.io/scikit-learn-in-rust/";

pub fn live_file(path: &str) -> Result<()> {
    let expected = published_digest(path)?;
    let mut browser = Browser::launch()?;
    // Establish the Pages origin without loading the interactive gallery.
    let page = if path == "style.css" {
        "viewer.css"
    } else {
        "style.css"
    };
    browser.open(&format!("{PAGES}{page}"))?;
    check_published_digest(&mut browser, path, &expected)?;
    println!("Partial verification: {path} SHA-256 {expected} matches this checkout");
    Ok(())
}

pub fn live() -> Result<()> {
    let mut browser = Browser::launch()?;
    browser.resize(1280, 850, 1.)?;
    browser.open(&format!("{PAGES}#models/kernel-pca"))?;
    let ids = gallery(&mut browser)?;
    for (filename, local) in inventory()? {
        check_published_digest(&mut browser, &filename, &local_digest(&local)?)?;
    }
    let count = browser.eval("return document.querySelectorAll('.lessons button').length")?;
    ensure!(
        browser.eval("return el('modelSelect').value")? == "kernel-pca",
        "kernel PCA deep link failed"
    );
    select(&mut browser, "kernel-ridge")?;
    ensure!(
        browser.eval("return el('modelResult').value.includes('0.454')")? == true,
        "unexpected ridge prediction"
    );
    check_archived_outputs(
        &mut browser,
        "https://dmoliveira.github.io/scikit-learn-in-rust/",
    )?;
    check_streams(
        &mut browser,
        "https://dmoliveira.github.io/scikit-learn-in-rust/",
        "docs",
    )?;
    check_books(
        &mut browser,
        "https://dmoliveira.github.io/scikit-learn-in-rust/",
        None,
    )?;
    check_atlas_charts(
        &mut browser,
        "https://dmoliveira.github.io/scikit-learn-in-rust/",
    )?;
    println!(
        "Published inventory, paired benchmarks, {} interactive models, {} notebooks and {count} lessons verified",
        ids.len(),
        BOOKS.len()
    );
    Ok(())
}
