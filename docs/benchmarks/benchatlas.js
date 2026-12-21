'use strict';

const el = id => document.getElementById(id);
const engines = {baseline: 'Old Rust', rust: 'New Rust', sklearn: 'Python'};
const recordings = {
  screen: 'd6ef0ff47b596652bea06a0f78a0654c102d28dbea541c5607551fcb5419b693',
  paired: '16fa9e72392de0a8b7113578a9764e27192829efe6b1173bed76e15a5f0388f4',
  quality: '27f64530deaaf3b1ec5428ca55d22e94914905c1089f4d36fafa3495e4935946',
  v2: 'd682d867d1b833d0b5daa37a65b649fbdda7c097bc8cc8b048ae6913380393f9',
  v3: '4f8b78441008ddd37d72a221be524bbacda45b9df69e3a1858b2c176efbb667e',
  v4: '88664f5866980041319db1f53a29189d010e8a56e19d4f7918f1f707131a3680',
  v5: '760635a9f89dcb78dc7bf0f187411c8ba343963a24293542ec99e9578d119769',
  v6: 'c61803df3509fe35822d01e78011bc091ade23b7088f6ece69461c90b8250bc0',
  v7: '39450da4bf8f742f85f2cbf0dcecd4ea42b88089f5279a9919825c67cb185b85',
  v9: '7c37f7c25c96fce7853a3c61e073c51c1a88eaad6de10b6dad453c9f9cd8c68e',
  v8: '13b8ebf9a59b5dd5f857a85634083eb548c765339331c335b3b69601f5c3a917',
  forest: '52078dd8572b24503ac306950cda812e869d06f6c184f717b16ed9413d65e701',
  lanes: '14d7ff00572b34e1e78a802eef6e2456d809a8973dcf656b5ace5ccc00c23d1d',
  terms: '150b11f6981580fb0dee39b2fb538b5a8ec0cdc60da2aecfe0b41a10730d38a1',
  paths: 'f9c157f34382813f3a39b2cb8b28226e2b6a8a628e79c805a43a362c18770ce6',
  housing: '94121f47eae18c1f34182d131084b41d0d435c7f9ec570b96341b6d3c0d3d09a',
  gradients: '7088bb3acc113a0b93e646368df42cd2626a120268b7ea7ab68d59a49d5747b4',
  recheck: '175aa63303a7c82d1b61025e9c8193db5e80b9d9375f3259267852f2e0de2b01',
  binary: '8cb24bb0fa3cb179e9463e1cc3d1e3b57a89f0d5d3555fc5e4451e9de92e9ad0',
  softmax: '2139d95ebc42e299af2ffb0b7288ba795af263ce2fde8e12cb6fbc412f8627e9',
  query: '21f335550fb0a8f3cf0a9c26f9792bf488b9e2fefb48c9387e302df16519987a',
  blocks: '95b891986d6e09d78c4826f3c8df33869c3bbe6b6a620f9ebbeb57a8dbd09417',
  maximum: '532fcdcf7addbb9bf74ec64c4be672bb3b69998be812fc00f3debe623390ea06',
  wide: 'f87086f25b65b8906e02a5b58752fcd46b8e3d6ad58fe6845fb7a91716a93002',
  widecheck: 'b0d95ba48bd72fef6e0c30f9c792833883608e13e88fce6ec1f5c9cfd4825ec5',
  ridge: '4fef1c1bbaaa0aec93f3ffb5c5b5c2a6273eb206ecdd32bcf89211e9d8de3eb2',
  histogram: '1869fab217ef7cdce9bb06878a5a51bebc77e0a9e0d800f30031172505d76479',
  scans: '600bc519157dfe25cdf486938b12e6e2d863a48f3901451f199555188d5cd468',
  bins: 'cdb2e800afae4a7a3784ba2b092604e1bc92d94a0cc1933ab2999cc9b5b4aab6',
  products: '7b56cae824da7f3d1a0c15b53af38c0a2978bec73a696a3d91ebd87966eae9ce',
  bounds: 'c383666ddd00eba3bcb84b3e2a7134897ed833f227cf8d18a7fbbe8b02529723',
  lloyd: '945f83e83c0c733b001681b6e68462d82ca9988b0c0a97f157369daa4a83abd2'
};
const datasets = {
  adult: 'Adult Census Income', amazon: 'Amazon Reviews 2023', ames: 'Ames House Prices',
  arxiv: 'OGBN-Arxiv', bank: 'Bank Marketing', beir: 'BEIR / SciFact', bike: 'Bike Sharing',
  cancer: 'Breast Cancer Wisconsin', cifar: 'CIFAR-10', concrete: 'Concrete Strength',
  cover: 'Forest CoverType', credit: 'Home Credit Default Risk', digits: 'Digits', ecg: 'ECG5000',
  electricity: 'Electricity', energy: 'Energy Efficiency', esc: 'ESC-50', fashion: 'Fashion-MNIST',
  fraud: 'Credit Card Fraud', har: 'Human Activity Recognition', housing: 'California Housing',
  ieee: 'IEEE-CIS Fraud', imdb: 'IMDb Reviews', m5: 'M5 Forecasting', mnist: 'MNIST',
  mol: 'OGBG-MolHIV', movies: 'MovieLens 100K', news: '20 Newsgroups', olist: 'Olist',
  porto: 'Porto Seguro', rossmann: 'Rossmann Store Sales', santander: 'Santander Transactions',
  shuttle: 'Shuttle', taxi: 'NYC Yellow Taxi', thyroid: 'AnnThyroid', veterans: 'Veterans Lung Cancer'
};
const metrics = {
  accuracy: 'Accuracy ↑', anomaly_ap: 'Average precision ↑', ari: 'Adjusted Rand index ↑',
  average_precision: 'Average precision ↑', c_index: 'Concordance ↑', gini: 'Normalized Gini ↑',
  load_rmse: 'Mean load RMSE ↓', log_rmse: 'Log RMSE ↓', macro_f1: 'Macro F1 ↑',
  mae: 'MAE ↓', ndcg10: 'NDCG@10 ↑', rmse: 'RMSE ↓', rmspe: 'RMSPE ↓',
  roc_auc: 'ROC AUC ↑', wrmsse: 'WRMSSE ↓'
};
const comparisons = {
  v9: {file: 'benchatlas-v9/screen', title: 'Version 9 · all 71 cases', reference: 'sklearn', prior: 'v8'},
  v8: {file: 'benchatlas-v8/screen', title: 'Version 8 · all 71 cases', reference: 'sklearn', prior: 'v7'},
  v7: {file: 'benchatlas-v7/screen', title: 'Version 7 · all 71 cases', reference: 'sklearn', prior: 'v6'},
  v6: {file: 'benchatlas-v6/screen', title: 'Version 6 · all 71 cases', reference: 'sklearn', prior: 'v5'},
  v5: {file: 'benchatlas-v5/screen', title: 'Version 5 · all 71 cases', reference: 'sklearn', prior: 'v4'},
  v4: {file: 'benchatlas-v4/screen', title: 'Version 4 · all 71 cases', reference: 'sklearn', prior: 'v3'},
  v3: {file: 'benchatlas-v3/screen', title: 'Version 3 · all 71 cases', reference: 'sklearn'},
  v2: {file: 'benchatlas-v2/screen', title: 'Version 2 on the original 70 cases'},
  forest: {file: 'extra-trees', title: 'Extra Trees on nine holdouts'},
  lanes: {file: 'forest-lanes', title: 'Extra Trees · eight queries at a time'},
  terms: {file: 'binary-counts', title: 'Sparse MultinomialNB · binary and 20-class text'},
  paths: {file: 'isolation-paths', title: 'Isolation Forest · six batches of anomaly scores'},
  housing: {file: 'housing-neighborhood-confirm', title: 'California Housing · two recipes'},
  gradients: {file: 'ordered-gradients', title: 'Logistic gradients · nine binary cases and HAR'},
  recheck: {file: 'ordered-recheck', title: 'Logistic gradients · four cases repeated'},
  binary: {file: 'binary-logistic', title: 'Binary logistic regression on five holdouts'},
  softmax: {file: 'softmax-tiles', title: 'Multiclass logistic regression on HAR and CoverType'},
  query: {file: 'logistic-query', title: 'Logistic queries · scoring and copying together', memory: true},
  blocks: {file: 'logistic-query-wrappers', title: 'Logistic queries · full copy vs blocks', memory: true},
  maximum: {file: 'first-maximum', title: 'RidgeClassifier · choosing the first maximum'},
  wide: {file: 'ridge-query-wide', title: 'RidgeClassifier · wide queries in blocks'},
  widecheck: {file: 'ridge-query-wide-confirm', title: 'RidgeClassifier · wide queries repeated'},
  ridge: {file: 'ridge-products', title: 'Multi-output Ridge on M5 and Energy'},
  histogram: {file: 'histogram-training', title: 'Histogram boosting on seven holdouts'},
  scans: {file: 'histogram-scans', title: 'Histogram split search · seven holdouts'},
  bins: {file: 'histogram-bins', title: 'Histogram cut estimation · seven holdouts'},
  products: {file: 'lloyd-products', title: 'K-means · wide training rows'},
  bounds: {file: 'lloyd-bounds-confirm', title: 'K-means · skipping center scans'},
  lloyd: {file: 'lloyd-tiles', title: 'K-means · packing centers'}
};
const file = run => `../research/${comparisons[run]?.file ?? `benchatlas-746357ff/${run}`}.jsonl`;
const defaultReference = run => comparisons[run]?.reference ?? 'baseline';
const caseId = r => [r.name, r.model, r.tag, r.model === 'isolation' && r.options.n_estimators].filter(Boolean).join('-');
const variant = r => [
  r.estimator, r.model === 'calendar' && 'calendar',
  r.options.n_estimators && `${r.options.n_estimators} trees`, r.tag.replace(/^(fold|seed)/, '$1 ')
].filter(Boolean).join(' · ');
const number = n => n.toLocaleString('en-US', {maximumSignificantDigits: 6});

const cache = new Map();
async function load(run) {
  if (!Object.hasOwn(recordings, run)) throw Error('Unknown recording.');
  const response = await fetch(file(run));
  if (!response.ok) throw Error(`Could not load ${run}.jsonl (HTTP ${response.status}).`);
  const bytes = await response.arrayBuffer();
  if (!window.crypto.subtle) throw Error('Open the study over HTTPS or localhost to verify the recording.');
  const digest = new Uint8Array(await crypto.subtle.digest('SHA-256', bytes));
  if (Array.from(digest, b => b.toString(16).padStart(2, '0')).join('') !== recordings[run]) {
    throw Error(`Checksum mismatch for ${run}.jsonl.`);
  }
  const [host, ...rows] = new TextDecoder().decode(bytes).trim().split('\n').map(line => JSON.parse(line));
  return {host, rows};
}

function recording(run) {
  if (!cache.has(run)) cache.set(run, load(run).catch(error => {
    cache.delete(run);
    throw error;
  }));
  return cache.get(run);
}

// Take the median across rounds, including for per-worker RSS increases.
function typical(row, engine, phase, field = 'median_ms') {
  const values = row.trials.map(t => t[engine][phase][field]).sort((a,b) => a-b);
  const mid = Math.floor(values.length / 2);
  return values.length % 2 ? values[mid] : (values[mid-1] + values[mid]) / 2;
}
const peak = (row, engine, phase) => Math.max(...row.trials.map(t => t[engine][phase].peak_mib));
const rss = (row, engine) => Math.max(peak(row, engine, 'fit'), peak(row, engine, 'predict'));
const fit = (r, e) => typical(r, e, 'fit');
const response = (r, e) => typical(r, e, 'predict');
const cpuTime = (r, e, phase) => typical(r, e, phase, 'cpu_median_ms');
const measures = {
  fit: ['Fit time', fit, 'ms'],
  response: ['Response time', response, 'ms'],
  rss: ['Peak memory', rss, 'MiB'],
  quality: ['Prediction quality', (r, e) => Number(r.quality[e].score.toFixed(6))]
};
const referenceName = other => other === 'sklearn' ? 'scikit-learn' : 'old Rust';

function element(name, text, className) {
  const node = document.createElement(name);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function difference(row, other, key) {
  const measure = measures[key][1];
  const oldValue = measure(row, other);
  const newValue = measure(row, 'rust');
  const higher = key === 'quality' && metrics[row.metric].endsWith('↑');
  const gap = higher ? oldValue - newValue : newValue - oldValue;
  return {row, gap, newValue, oldValue, qualifies: key === 'quality' ? gap <= 0 : gap < 0};
}

function overview(rows, run) {
  const other = el('versus').value;
  const includeQuality = Object.hasOwn(comparisons, run);
  const losses = {};
  const joint = new Map(rows.map(row => [row, {}]));
  el('counts').replaceChildren();
  for (const [key, [label]] of Object.entries(measures)) {
    const quality = key === 'quality';
    if (quality && !includeQuality) continue;
    losses[key] = [];
    const group = element('div', '', 'count');
    const tiles = element('div', '', 'tiles');
    if (rows.length > 70) tiles.style.setProperty('--columns', Math.ceil(rows.length / 2));
    tiles.setAttribute('aria-hidden', 'true');
    let lower = 0, equal = 0;
    for (const row of rows) {
      const result = difference(row, other, key);
      const {gap, newValue, oldValue} = result;
      if (gap < 0) lower++;
      if (gap === 0) equal++;
      if (gap > 0) losses[key].push(result);
      joint.get(row)[key] = result.qualifies;
      const tile = element('i', '', gap < 0 ? 'lower' : gap > 0 ? 'higher' : 'equal');
      const detail = quality ? `${metrics[row.metric]}: ${oldValue} → ${newValue}` : change(oldValue, newValue);
      tile.title = `${datasets[row.name]} · ${variant(row)}: ${detail}`;
      tiles.append(tile);
    }
    const line = element('div', label, 'line');
    line.append(element('b', `${lower} / ${rows.length} ${quality ? 'better' : 'lower'}`),
      element('span', `${losses[key].length} ${quality ? 'worse' : 'higher'}, ${equal} equal`, quality ? 'key' : 'sr-only'));
    group.append(line, tiles);
    el('counts').append(group);
  }
  const legend = el('legend');
  const [better, worse] = legend.querySelectorAll('span');
  better.textContent = includeQuality ? 'Better' : 'Lower';
  worse.textContent = includeQuality ? 'Worse' : 'Higher';
  legend.hidden = false;
  if (includeQuality) {
    el(`${run}OverviewNote`).hidden = false;
    showJoint(joint, other, comparisons[run].prior);
    if (['v6', 'v7', 'v8', 'v9'].includes(run)) showClocks(rows, other);
    if (['v7', 'v8', 'v9'].includes(run)) showRecurring(rows, other, run);
    if (['v8', 'v9'].includes(run)) showReuse(rows, other, run);
    if (run === 'v9') showMemory(rows, other, run);
    el('gaps').hidden = false;
    el('gapTitle').textContent = `Where did new Rust trail ${referenceName(other)}?`;
    el('gapReference').textContent = referenceName(other);
    el('gapMetric').onchange = () => showGaps(losses);
    showGaps(losses);
  }
}

const batchCounts = [1, 10, 100];
// Match the offline report's quarter-nanosecond units. Comparing decimal
// milliseconds after multiplying or adding can turn a tie into a win.
const ticksPerMs = 4_000_000;
function projection(row, other, batches) {
  const totals = clock => ['rust', other].map(engine =>
    Math.round(clock(row, engine, 'fit') * ticksPerMs) +
    batches * Math.round(clock(row, engine, 'predict') * ticksPerMs));
  const elapsed = totals(typical);
  const cpu = totals(cpuTime);
  const qualifies = difference(row, other, 'quality').qualifies &&
    elapsed[0] < elapsed[1] && cpu[0] < cpu[1];
  return {elapsed, cpu, qualifies};
}

function showReuse(rows, other, run) {
  const panel = el('reuse');
  const note = el('reuseNote');
  const prior = comparisons[run].prior;
  const batch = rows.filter(r => r.model !== 'online');
  const wins = (cases, n) => cases.filter(r => projection(r, other, n).qualifies).map(caseId);
  el('reuseTitle').textContent = `One fit, many batches: when does Rust beat ${referenceName(other)}?`;
  el('reusePrior').textContent = prior;
  el('reuseCurrent').textContent = run;
  el('reuseRows').replaceChildren();
  note.textContent = '';
  panel.hidden = false;
  const compare = async () => {
    if (!panel.open) return;
    note.textContent = `Checking ${prior}…`;
    try {
      const previous = await recording(prior);
      if (panel.ontoggle !== compare) return;
      panel.ontoggle = null;
      const before = previous.rows.filter(r => r.model !== 'online');
      for (const n of batchCounts) {
        const old = new Set(wins(before, n));
        const now = wins(batch, n);
        tableRow('reuseRows', n, [old.size, now.length, now.filter(id => old.has(id)).length], String);
      }
      note.textContent = `Qualifying cases out of ${batch.length} against ${referenceName(other)}.`;
    } catch (error) {
      if (panel.ontoggle === compare) note.textContent = error.message;
    }
  };
  panel.ontoggle = compare;
  compare();
}

function showProjection(row, other) {
  const online = row.model === 'online';
  el('reuseCase').value = online ? '' : caseId(row);
  el('projection').hidden = el('projectionLink').parentElement.hidden = online;
  el('projectionRows').replaceChildren();
  if (online) return;
  const pair = values => values.map(v => number(v / ticksPerMs)).join(' / ');
  const size = row.shape[2].toLocaleString('en-US');
  el('projectionNote').textContent = `Projected ms for new Rust / ${referenceName(other)} · ${size} queries per batch.`;
  const url = caseURL(row);
  url.hash = 'reuse';
  el('projectionLink').href = url;
  for (const n of batchCounts) {
    const {elapsed, cpu, qualifies} = projection(row, other, n);
    tableRow('projectionRows', n, [pair(elapsed), pair(cpu), qualifies ? 'Yes' : 'No'], String);
  }
}

function showClocks(rows, other) {
  const batch = rows.filter(r => r.model !== 'online');
  el('clocks').hidden = false;
  el('clockTitle').textContent = `When did Rust use less elapsed and CPU time than ${referenceName(other)}?`;
  el('clockNote').textContent = `Count of ${batch.length} batch cases with lower time. “Both” requires the same case to win on both clocks.`;
  el('clockRows').replaceChildren();
  const differences = el('clockDifferences');
  differences.replaceChildren();
  for (const [phase, label] of [['fit', 'Fit'], ['predict', 'Response']]) {
    let elapsed = 0, cpu = 0, both = 0;
    const links = [];
    for (const row of batch) {
      const faster = typical(row, 'rust', phase) < typical(row, other, phase);
      const lessCPU = cpuTime(row, 'rust', phase) < cpuTime(row, other, phase);
      if (faster) elapsed++;
      if (lessCPU) cpu++;
      if (faster && lessCPU) both++;
      if (faster !== lessCPU) {
        const link = element('a', `${datasets[row.name]} · ${variant(row)} (${faster ? 'elapsed' : 'CPU'} only)`);
        link.href = caseURL(row);
        links.push(link);
      }
    }
    tableRow('clockRows', label, [elapsed, cpu, both], String);
    if (links.length) {
      differences.append(element('b', `${label} wins on just one clock: `));
      links.forEach((link, i) => differences.append(i ? ' · ' : '', link));
      differences.append(element('br'));
    }
  }
}

function clockGaps(rows, other, phase) {
  const gaps = new Map();
  for (const row of rows) {
    if (row.model === 'online') continue;
    const elapsed = typical(row, 'rust', phase) - typical(row, other, phase);
    const cpu = cpuTime(row, 'rust', phase) - cpuTime(row, other, phase);
    if (elapsed > 0 && cpu > 0) gaps.set(caseId(row), {row, elapsed, cpu});
  }
  return gaps;
}

function showRecurring(rows, other, run) {
  const prior = comparisons[run].prior;
  const panel = el('recurring');
  const note = el('recurringNote');
  const table = el('recurringTable');
  const phase = el('gapPhase');
  panel.hidden = false;
  el('recurringTitle').textContent = `Where did Rust trail ${referenceName(other)} on both clocks in ${prior} and ${run}?`;
  const compare = async () => {
    if (!panel.open) return;
    panel.ontoggle = null;
    table.hidden = true;
    note.textContent = `Checking ${prior}…`;
    try {
      const previous = await recording(prior);
      if (phase.onchange !== compare) return;
      const before = clockGaps(previous.rows, other, phase.value);
      const now = clockGaps(rows, other, phase.value);
      const repeated = [...now.keys()].filter(id => before.has(id))
        .sort((a,b) => now.get(b).cpu - now.get(a).cpu);
      note.textContent = `${before.size} batch cases took longer on both clocks in ${prior}, ${now.size} in ${run}. ${repeated.length} did so in both. Ties and interleaved replays are excluded.`;
      for (const body of [...table.tBodies]) body.remove();
      for (const id of repeated) {
        const row = now.get(id).row;
        const label = `${datasets[row.name]} · ${variant(row)}`;
        const group = table.createTBody();
        for (const [version, data] of [[run, now], [prior, before]]) {
          const tr = group.insertRow();
          if (version === run) {
            const th = element('th', label);
            th.scope = 'rowgroup';
            th.rowSpan = 2;
            tr.append(th);
          }
          const link = element('a', version);
          link.href = caseURL(row, version);
          link.setAttribute('aria-label', `${version}: ${label}`);
          tr.insertCell().append(link);
          tr.insertCell().textContent = number(data.get(id).elapsed);
          tr.insertCell().textContent = number(data.get(id).cpu);
        }
      }
      table.hidden = !repeated.length;
    } catch (error) {
      if (phase.onchange === compare) {
        note.textContent = error.message;
        panel.ontoggle = compare;
      }
    }
  };
  phase.onchange = panel.ontoggle = compare;
  compare();
}

function showMemory(rows, other, run) {
  const prior = comparisons[run].prior;
  const panel = el('memory');
  const note = el('memoryNote');
  const phase = el('memoryPhase');
  const table = el('memoryTable');
  const body = el('memoryRows');
  const peakGap = row => rss(row, 'rust') - rss(row, other);
  el('memoryTitle').textContent = `Where did Rust use more memory than ${referenceName(other)} in both ${prior} and ${run}?`;
  panel.hidden = false;
  const compare = async () => {
    if (!panel.open) return;
    panel.ontoggle = null;
    table.hidden = true;
    note.textContent = `Checking ${prior}…`;
    try {
      const previous = await recording(prior);
      if (phase.onchange !== compare) return;
      body.replaceChildren();
      const worker = phase.value === 'peak';
      const gap = row => worker ? peakGap(row) :
        typical(row, 'rust', phase.value, 'extra_mib') - typical(row, other, phase.value, 'extra_mib');
      const larger = cases => cases.filter(r => (worker || r.model !== 'online') && gap(r) > 0);
      const before = new Map(larger(previous.rows).map(r => [caseId(r), r]));
      const now = larger(rows);
      const repeated = now.filter(r => before.has(caseId(r))).sort((a, b) => gap(b) - gap(a));
      let lower = 0;
      for (const row of repeated) {
        const old = before.get(caseId(row));
        const label = `${datasets[row.name]} · ${variant(row)}`;
        const tr = body.insertRow();
        const th = element('th', label);
        th.scope = 'row';
        tr.append(th);
        for (const [version, data] of [[prior, old], [run, row]]) {
          const link = element('a', number(gap(data)));
          link.href = caseURL(data, version);
          link.setAttribute('aria-label', `${version}: ${label}, ${link.textContent} MiB more`);
          tr.insertCell().append(link);
        }
        const peaks = [peakGap(old), peakGap(row)];
        const smaller = Math.max(...peaks) < 0;
        if (smaller) lower++;
        tr.insertCell().textContent = smaller ? 'Lower' : Math.min(...peaks) > 0 ? 'Higher' : 'Mixed or tied';
      }
      note.textContent = `${before.size} cases used more in ${prior}, ${now.length} in ${run}. ${repeated.length} did so in both.` +
        (worker ? '' : ` In ${lower} of those, Rust still had a lower worker peak both times.`);
      table.hidden = !repeated.length;
    } catch (error) {
      if (phase.onchange === compare) {
        note.textContent = error.message;
        panel.ontoggle = compare;
      }
    }
  };
  phase.onchange = panel.ontoggle = compare;
  compare();
}

function showJoint(joint, other, prior) {
  const winners = [];
  const counts = new Map();
  for (const [row, {quality, fit, response, rss}] of joint) {
    const faster = quality && fit && response;
    if (faster && rss) winners.push(row);
    for (const name of ['All', row.estimator]) {
      if (!counts.has(name)) counts.set(name, [0, 0, 0, 0]);
      const values = counts.get(name);
      values[0]++;
      if (quality) values[1]++;
      if (faster) values[2]++;
      if (faster && rss) values[3]++;
    }
  }
  el('jointTitle').textContent = `${winners.length} of ${joint.size} cases matched or beat ${referenceName(other)} on quality with faster fits, faster responses and lower peak RSS`;
  el('jointRows').replaceChildren();
  for (const name of [...counts.keys()].sort()) {
    const [total, quality, faster, lower] = counts.get(name);
    tableRow('jointRows', name, [`${quality}/${total}`, faster, lower], String);
  }
  const select = el('jointCase');
  select.parentElement.hidden = !winners.length;
  select.replaceChildren(new Option('Choose a case…', ''),
    ...winners.map(row => new Option(`${datasets[row.name]} · ${variant(row)}`, caseId(row))));
  const panel = el('joint');
  const note = el('jointRepeat');
  note.hidden = !prior;
  panel.hidden = false;
  panel.ontoggle = null;
  if (!prior) return;

  // Only download the previous screen when the comparison is expanded.
  // Switching recordings or references replaces these particular options.
  const options = [...select.options].slice(1);
  const placeholder = select.options[0];
  const compare = async () => {
    if (!panel.open) return;
    panel.ontoggle = null;
    note.textContent = `Checking ${prior}…`;
    try {
      const {rows} = await recording(prior);
      if (!placeholder.isConnected) return;
      const previous = new Set(rows.filter(row =>
        Object.keys(measures).every(key => difference(row, other, key).qualifies)).map(caseId));
      const both = options.filter(option => previous.has(option.value));
      for (const option of both) option.text += ` · also ${prior}`;
      note.textContent = `${both.length} of the ${previous.size} cases meeting all four conditions in ${prior} did so again against ${referenceName(other)}. ${options.length - both.length} more qualified this time. Each screen used one round.`;
    } catch (error) {
      if (placeholder.isConnected) note.textContent = error.message;
    }
  };
  panel.ontoggle = compare;
  compare();
}

function showGaps(losses) {
  const key = el('gapMetric').value;
  const [, , unit] = measures[key];
  const rows = losses[key];
  // Score differences have different units across tasks. List every loss
  // in recording order instead of ranking, for example, RMSE against AUC.
  const shown = unit ? rows.slice().sort((a, b) => b.gap - a.gap).slice(0, 5) : rows;
  el('gapNote').textContent = !shown.length ? 'No losses on this measure in the overview.' :
    unit ? `Largest absolute gaps in ${unit} · showing ${shown.length} of ${rows.length} higher costs.` :
    `${rows.length} ${rows.length === 1 ? 'loss' : 'losses'} at six decimal places, in recording order.`;
  el('gapDetail').textContent = unit ? `Extra ${unit}` : 'Metric';
  el('gapRows').replaceChildren();
  el('gapTable').hidden = !shown.length;
  const format = value => unit ? number(value) : value.toFixed(6);
  for (const {row, newValue, oldValue, gap} of shown) {
    const tr = el('gapRows').insertRow();
    const th = element('th');
    th.scope = 'row';
    const link = element('a', `${datasets[row.name]} · ${variant(row)}`);
    link.href = caseURL(row);
    th.append(link);
    tr.append(th);
    tr.insertCell().textContent = format(newValue);
    tr.insertCell().textContent = format(oldValue);
    tr.insertCell().textContent = unit ? number(gap) : metrics[row.metric];
  }
}

function tableRow(body, label, values, format, bars = false) {
  const tr = el(body).insertRow();
  const th = element('th', label);
  th.scope = 'row';
  tr.append(th);
  for (const value of values) {
    const td = tr.insertCell();
    td.textContent = format(value);
    if (bars) {
      const bar = element('span', '', 'bar');
      bar.style.setProperty('--portion', value / (Math.max(...values) || 1));
      td.append(bar);
    }
  }
}

function drawTable(row, host) {
  const {quality} = row;
  const values = fn => Object.keys(engines).map(e => fn(e));
  const score = v => Math.abs(v) < 10 ? v.toFixed(6) : number(v);
  el('numbers').replaceChildren();
  tableRow('numbers', metrics[row.metric], values(e => quality[e].score), score);
  if ('log_loss' in quality.rust) {
    tableRow('numbers', 'Log loss ↓', values(e => quality[e].log_loss), score);
  }
  if (row.ridge_errors) {
    tableRow('numbers', 'Max solve error ↓', values(e => row.ridge_errors[e]), v => v.toExponential(2));
  }
  if ('adjusted_macro_f1' in quality.rust) {
    tableRow('numbers', 'Adjusted F1 ↑', values(e => quality[e].adjusted_macro_f1), score);
    tableRow('numbers', 'Class 5 recall, adjusted ↑', values(e => quality[e].adjusted_recall[4]), score);
  }
  tableRow('numbers', 'Fit · ms ↓', values(e => fit(row, e)), number, true);
  tableRow('numbers', 'Response · ms ↓', values(e => response(row, e)), number, true);
  const mib = v => v.toFixed(2);
  tableRow('numbers', 'Peak RSS · MiB ↓', values(e => rss(row, e)), mib, true);
  const phases = host.benchmark_version >= 5;
  const memory = phases ? row.model !== 'online' : comparisons[el('run').value]?.memory;
  if (memory) {
    tableRow('numbers', 'Fit peak · MiB ↓', values(e => peak(row, e, 'fit')), mib);
    if (phases) {
      tableRow('numbers', 'Before fit · MiB', values(e => typical(row, e, 'fit', 'baseline_mib')), mib);
      tableRow('numbers', 'Fit increase · MiB ↓', values(e => typical(row, e, 'fit', 'extra_mib')), mib, true);
    }
    tableRow('numbers', 'Query peak · MiB ↓', values(e => peak(row, e, 'predict')), mib);
    tableRow('numbers', 'Before query · MiB', values(e => typical(row, e, 'predict', 'baseline_mib')), mib);
    tableRow('numbers', 'Query increase · MiB ↓', values(e => typical(row, e, 'predict', 'extra_mib')), mib, true);
  }
  if (host.cpu_timer) {
    for (const [phase, label] of callPhases(row, true)) {
      tableRow('numbers', `${label} CPU · ms ↓`, values(e => cpuTime(row, e, phase)), number);
    }
  }
  // The original three recordings predate revision fields in the header.
  const builds = !Object.hasOwn(comparisons, el('run').value)
    ? `Rust fdfa4413 → 746357ff · scikit-learn ${host.sklearn}. `
    : `Rust ${host.baseline_revision.slice(0, 8)} → ${host.candidate_revision.slice(0, 8)} · scikit-learn ${host.sklearn}. `;
  el('measure').textContent = `${builds}${host.rounds} ${host.rounds === 1 ? 'round' : 'rounds'} × ${host.repeats} calls per phase. Arrows show the better direction. Bars compare costs within a row.` +
    (host.wrappers_only ? ' Both Rust builds use the same native extension. Only the Python wrapper differs.' : '') +
    (memory ? ' Peaks are maxima. Starting RSS and increases are medians across rounds. Each increase is measured from that worker’s RSS just before the phase.' : '') +
    (host.cpu_timer ? ' CPU time sums work across worker threads. Switch clocks under “All timed calls”.' : '') +
    (host.cpu_timer && row.model === 'online' ? ' One CPU interval covers the full replay.' : '');
  el('clockControl').hidden = !host.cpu_timer;
  el('clock').onchange = () => drawCalls(row, host.cpu_timer && el('clock').value === 'cpu');
  el('clock').onchange();
}

function callPhases(row, cpu) {
  return cpu && row.model === 'online' ? [['replay', 'Replay']] : [['fit', 'Fit'], ['predict', 'Response']];
}

function drawCalls(row, cpu) {
  const phases = callPhases(row, cpu);
  const field = cpu ? 'cpu_trials_ms' : 'trials_ms';
  const conversion = row.trials[0].rust.csr_conversion;
  el('csrNote').hidden = !conversion;
  if (conversion) phases.push(['train', 'Train CSR'], ['query', 'Query CSR']);
  const calls = (stats, phase) => (stats[phase] ?? stats.csr_conversion?.[phase])?.[field] ?? [];
  const headings = ['Round · engine', ...phases.map(([, name]) => `${name} ${cpu ? 'CPU' : 'calls'} (ms)`)];
  el('callColumns').replaceChildren(...headings.map(label => {
    const th = element('th', label);
    th.scope = 'col';
    return th;
  }));
  el('calls').replaceChildren();
  row.trials.forEach((trial, i) => {
    for (const [engine, stats] of Object.entries(trial)) {
      tableRow('calls', `${i + 1} · ${engines[engine]}`, phases, ([phase]) => calls(stats, phase).map(number).join(' · ') || '—');
    }
  });
  for (const [engine, label] of Object.entries(engines)) {
    tableRow('calls', `${label} range`, phases, ([phase]) => {
      const all = row.trials.flatMap(t => calls(t[engine], phase));
      return all.length ? `${number(Math.min(...all))} – ${number(Math.max(...all))}` : '—';
    });
  }
}

function describe(row) {
  const notes = [];
  if (row.ridge_errors) {
    notes.push(row.ridge_reference === 'sparse' ?
      'New Rust and scikit-learn passed the independent sparse solve check (Rust ≤ 10⁻⁸, Python ≤ 10⁻⁷ absolute error).' :
      'The maximum solve error is the largest prediction difference from independent, augmented least squares. Both new Rust and Python passed the 10⁻⁸ limit.');
    if ('max_rust_output_gap' in row) {
      notes.push(`Largest change between Rust predictions: ${row.max_rust_output_gap.toExponential(2)}.`);
    }
  } else if (row.quality.rust.sha256 === row.quality.baseline.sha256) {
    notes.push('Old and new Rust output hashes match.');
  }
  if (row.model === 'ridge_class') notes.push(`Largest Rust margin change: ${row.margin_gap.baseline.toExponential(2)}.`);
  if (row.model === 'cluster') {
    notes.push('The Rust centers and inertia also match.');
    if (row.quality.rust.sha256 === row.quality.sklearn.sha256) {
      notes.push('New Rust and scikit-learn assigned identical labels.');
    }
  }
  if (row.model === 'cluster' || row.estimator === 'LogisticRegression') {
    const solver = row.model === 'cluster' ? 'Lloyd' : 'L-BFGS';
    const steps = Object.keys(engines).map(e => row.trials[0][e].iterations);
    notes.push(`${solver} steps (old Rust / new Rust / scikit-learn): ${steps.join(' / ')}.`);
  }
  if (row.source.shared_pca_ms) notes.push(`Shared PCA took another ${number(row.source.shared_pca_ms)} ms.`);
  if (row.model === 'online') notes.push('Fit sums all updates; response sums predictions made before each update. Both share a replay peak.');
  if (row.model === 'retrieve') notes.push('Fit includes indexing; response includes ranking.');
  if (row.model === 'extra') notes.push('Equal seeds do not make Rust and scikit-learn draw the same trees.');
  if ('seen_rmse' in row.quality.rust) {
    const q = row.quality.rust;
    notes.push(`Rust RMSE at coordinates present in training: $${number(q.seen_rmse)}. At new coordinates: $${number(q.unseen_rmse)}.`);
    if (row.tag === 'local') notes.push('Fit includes out-of-fold map construction. Response includes map lookup.');
  }
  if (row.model === 'isolation') notes.push(row.options.bootstrap ?
    'All three sampled rows with replacement. Different libraries still draw different trees.' :
    'Rust sampled rows with replacement. Python used its default without replacement. See the quality follow-up for matched sampling.');
  if ('adjusted_macro_f1' in row.quality.rust) notes.push('Adjusted decisions divide probabilities by the square root of each training class count before choosing a label, outside the timer.');
  if (row.name === 'taxi') {
    notes.push(`Training-only pickup-zone median: ${row.naive.toFixed(4)} min MAE. Adding pickup hour and weekend improved it to ${row.source.pickup_time_median_mae.toFixed(4)} min.`);
  } else if (row.naive != null) {
    notes.push(`Control score: ${row.naive.toFixed(6)}.`);
  }
  return notes.join(' ');
}

function change(oldValue, newValue) {
  const percent = 100 * (newValue / oldValue - 1);
  if (!percent) return 'unchanged';
  const amount = Math.abs(percent) < 0.01 ? '<0.01' : Number(Math.abs(percent).toPrecision(3));
  return `${amount}% ${percent < 0 ? 'lower' : 'higher'}`;
}

function caseURL(row, run = el('run').value) {
  const other = el('versus').value;
  const url = new URL(location.pathname, location.origin);
  url.searchParams.set('run', run);
  url.searchParams.set('case', caseId(row));
  if (other !== defaultReference(run)) url.searchParams.set('vs', other);
  url.hash = 'results';
  return url;
}

function display(row, host, updateURL) {
  const url = caseURL(row);
  el('share').href = url;
  const prior = comparisons[el('run').value]?.prior;
  const previous = el('previousCase');
  previous.parentElement.hidden = !prior;
  if (prior) {
    previous.href = caseURL(row, prior);
    previous.textContent = `See this case in ${prior} →`;
  }
  if (updateURL) history.replaceState(null, '', url);
  el('caseTitle').textContent = `${datasets[row.name]} · ${variant(row)}`;
  const [n, p, q] = row.shape.map(count => count.toLocaleString('en-US'));
  const width = row.width && row.width !== row.shape[1] ? `${row.width} features from ${p} inputs` : `${p} features`;
  const targets = row.target_shape?.[1] > 1 ? ` · ${row.target_shape[1]} targets` : '';
  el('shape').textContent = `${n} training rows · ${width}${targets} · ${q} queries · ${row.nnz.length ? 'sparse CSR' : 'dense'}`;
  el('split').textContent = `${row.source.revision} · ${row.source.split}`;
  el('source').href = `https://dmoliveira.github.io/bench-atlas/datasets/${row.name}/`;
  drawTable(row, host);
  const other = el('versus').value;
  if (['v8', 'v9'].includes(el('run').value)) showProjection(row, other);
  const delta = measure => change(measure(row, other), measure(row, 'rust'));
  el('comparison').textContent = `New Rust vs ${referenceName(other)}: fit time ${delta(fit)}, response time ${delta(response)}, peak RSS ${delta(rss)}.`;
  el('check').textContent = describe(row);
  el('raw').textContent = JSON.stringify({host, row}, null, 2);
  el('status').textContent = '';
  el('result').hidden = false;
  el('unavailable').hidden = true;
}

// Same engine order and units as benchmarks/benchatlas_report.py, one row per engine.
function spreadsheet(run, rows, host) {
  const phases = host.benchmark_version >= 5;
  const lines = ['dataset,model,variant,seed,train,features,queries,metric,engine,score,log_loss,fit_ms,response_ms,us_per_query,fit_peak_MiB,query_peak_MiB,peak_MiB,result_sha256,trees,adjusted_macro_f1'];
  if (run === 'housing') lines[0] += ',fitted_features,seen_rmse,unseen_rmse,fit_cpu_ms,response_cpu_ms';
  if (phases) lines[0] += ',rss_scope,fit_start_MiB,fit_extra_MiB,query_start_MiB,query_extra_MiB';
  if (host.benchmark_version >= 6) lines[0] += ',fit_cpu_ms,response_cpu_ms,replay_cpu_ms';
  for (const row of rows) {
    const shared = phases && row.model === 'online';
    for (const [engine, label] of Object.entries(engines)) {
      const q = row.quality[engine];
      const ms = response(row, engine);
      const extra = run === 'housing' ?
        [row.width, q.seen_rmse, q.unseen_rmse, cpuTime(row, engine, 'fit'), cpuTime(row, engine, 'predict')] : [];
      if (phases) {
        extra.push(shared ? 'shared_replay' : 'per_phase');
        for (const phase of ['fit', 'predict']) {
          for (const field of ['baseline_mib', 'extra_mib']) {
            extra.push(shared ? '' : typical(row, engine, phase, field));
          }
        }
      }
      if (host.benchmark_version >= 6) {
        if (shared) extra.push('', '', cpuTime(row, engine, 'replay'));
        else extra.push(cpuTime(row, engine, 'fit'), cpuTime(row, engine, 'predict'), '');
      }
      lines.push([row.name, row.estimator, row.tag || row.model, row.seed, ...row.shape, row.metric,
        label, q.score, q.log_loss, fit(row, engine), ms, 1000 * ms / row.shape[2],
        shared ? '' : peak(row, engine, 'fit'), shared ? '' : peak(row, engine, 'predict'), rss(row, engine),
        q.sha256, row.options.n_estimators, q.adjusted_macro_f1, ...extra].join(','));
    }
  }
  if (el('csv').href) URL.revokeObjectURL(el('csv').href);
  el('csv').href = URL.createObjectURL(new Blob([lines.join('\r\n') + '\r\n'], {type:'text/csv'}));
  el('csv').download = `benchatlas-${run}.csv`;
  el('jsonl').href = file(run);
  el('scope').textContent = `Entire recording · ${rows.length} cases · ${rows.length * 3} measurements`;
}

function unavailable(message) {
  el('status').textContent = message;
  el('result').hidden = true;
  el('unavailable').hidden = false;
}

async function chooseRun(run, requested, reference) {
  el('run').value = run;
  const versionTwo = run === 'v2';
  el('versus').value = ['baseline', 'sklearn'].includes(reference) ? reference : defaultReference(run);
  el('versus').disabled = true;
  el('counts').replaceChildren();
  el('legend').hidden = true;
  el('gapPhase').onchange = null;
  el('memoryPhase').onchange = null;
  for (const panel of [el('gaps'), el('joint'), el('clocks'), el('recurring'), el('reuse'), el('memory')]) {
    panel.ontoggle = null;
    panel.hidden = true;
    panel.open = false;
  }
  for (const key of Object.keys(comparisons)) el(`${key}OverviewNote`).hidden = true;
  recording(Object.hasOwn(comparisons, run) ? run : 'screen').then(({rows}) => {
    if (el('run').value !== run) return;
    const comparable = versionTwo ? rows.filter(row => row.name !== 'taxi') : rows;
    el('overviewTitle').textContent = comparisons[run]?.title ?? 'Where did new Rust use less?';
    el('versus').disabled = false;
    el('versus').onchange = () => {
      overview(comparable, run);
      if (!el('result').hidden) el('variant').onchange();
    };
    overview(comparable, run);
  }).catch(error => {
    if (el('run').value === run) el('counts').textContent = error.message;
  });
  el('result').hidden = el('unavailable').hidden = true;
  el('status').textContent = 'Checking the recording…';
  for (const id of ['dataset', 'variant']) {
    el(id).disabled = true;
    el(id).replaceChildren();
  }
  try {
    const {host, rows} = await recording(run);
    if (el('run').value !== run) return;
    const names = [...new Set(rows.map(r => r.name))].sort((a,b) => datasets[a].localeCompare(datasets[b]));
    const select = el('dataset');
    const options = el('variant');
    select.replaceChildren(...names.map(id => new Option(datasets[id], id)));
    const showVariants = (first, updateURL) => {
      const group = rows.filter(r => r.name === select.value);
      options.replaceChildren(...group.map(r => new Option(variant(r), caseId(r))));
      options.disabled = false;
      options.value = caseId(first || group[0]);
      options.onchange = () => display(group[options.selectedIndex], host, true);
      display(first || group[0], host, updateURL);
    };
    select.onchange = () => showVariants(null, true);
    const inspect = event => {
      const row = rows.find(r => caseId(r) === event.target.value);
      if (!row) return;
      select.value = row.name;
      const estimate = event.target === el('reuseCase');
      showVariants(row, !estimate);
      if (estimate) {
        history.replaceState(null, '', el('projectionLink').href);
      } else {
        options.focus();
        event.target.selectedIndex = 0;
      }
    };
    el('jointCase').onchange = inspect;
    if (['v8', 'v9'].includes(run)) {
      const choices = rows.filter(r => r.model !== 'online')
        .map(r => new Option(`${datasets[r.name]} · ${variant(r)}`, caseId(r)))
        .sort((a, b) => a.text.localeCompare(b.text));
      const placeholder = new Option('Choose a batch case…', '');
      placeholder.disabled = true;
      el('reuseCase').replaceChildren(placeholder, ...choices);
      el('reuseCase').onchange = inspect;
      el('projection').hidden = el('projectionLink').parentElement.hidden = true;
    }
    select.disabled = false;
    spreadsheet(run, rows, host);
    const initial = requested ? rows.find(r => caseId(r) === requested) :
      run === 'v8' ? rows.find(r => r.name === 'arxiv') :
      run === 'v7' ? rows.find(r => r.name === 'fraud' && r.model === 'hist') :
      run === 'v6' ? rows.find(r => r.name === 'bank' && r.model === 'hist') :
      run === 'v5' ? rows.find(r => r.name === 'santander') :
      run === 'v4' || run === 'softmax' ? rows.find(r => r.name === 'cover') :
      ['v3', 'v9', 'lloyd', 'bounds', 'products'].includes(run) ? rows.find(r => r.name === 'mnist' && r.tag === 'pixels') :
      run === 'screen' ? rows.find(r => r.name === 'fashion') :
      run === 'forest' || run === 'lanes' ? rows.find(r => r.name === 'fraud') :
      run === 'terms' ? rows.find(r => r.name === 'imdb') :
      run === 'maximum' ? rows.find(r => r.name === 'arxiv') :
      run === 'paths' ? rows.find(r => r.name === 'shuttle') :
      run === 'scans' ? rows.find(r => r.name === 'bank') :
      run === 'bins' ? rows.find(r => r.name === 'fraud') :
      run === 'histogram' ? rows.find(r => r.name === 'housing') :
      run === 'housing' ? rows.find(r => r.tag === 'local') :
      versionTwo ? rows.find(r => r.name === 'taxi') : rows[0];
    if (!initial) {
      select.selectedIndex = -1;
      unavailable('This case is not in the recording. Choose a dataset.');
      return;
    }
    select.value = initial.name;
    showVariants(initial, requested === undefined);
  } catch (error) {
    if (!el('run').value || el('run').value === run) unavailable(error.message);
  }
}

const params = new URLSearchParams(location.search);
el('run').onchange = () => chooseRun(el('run').value);
// Case links published before the recording selector refer to the original screen.
const initialRun = params.get('run') || (params.has('case') ? 'screen' : 'v9');
function revealTable() {
  const panel = el(location.hash.slice(1));
  if (panel?.matches('#reuse, #recurring, #memory') && !panel.hidden) {
    panel.open = true;
    panel.scrollIntoView();
  }
}
window.addEventListener('hashchange', revealTable);
chooseRun(initialRun, params.get('case'), params.get('vs')).then(revealTable);
