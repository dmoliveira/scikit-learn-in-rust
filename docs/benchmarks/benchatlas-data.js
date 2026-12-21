'use strict';

// The original explorer published ?run=screen before editions were numbered.
const latest = editions.at(-1);
const runKey = edition => edition.version === 1 ? 'screen' : `v${edition.version}`;
const editionFor = run => editions.find(d => run === `v${d.version}` || run === runKey(d));
const guide = edition => `https://github.com/dmoliveira/scikit-learn-in-rust/tree/main/docs/research/${edition.file.split('/')[0]}`;
const dataFile = edition => `../research/${edition.file}.jsonl`;

function chartURL(edition, id, other, clock, metric, mode) {
  const url = new URL('./', location.href);
  url.searchParams.set('run', `v${edition.version}`);
  if (id) url.searchParams.set('case', id);
  if (other === 'baseline') url.searchParams.set('vs', other);
  if (clock === 'cpu' && edition.sklearn.fitCPU != null) url.searchParams.set('clock', clock);
  if (metric && metric !== 'fit') url.searchParams.set('metric', metric);
  if (mode === 'bars') url.searchParams.set('view', mode);
  return url;
}
const el = id => document.getElementById(id);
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
const caseId = r => [r.name, r.model, r.tag, r.model === 'isolation' && r.options.n_estimators].filter(Boolean).join('-');
const variant = r => [
  r.estimator, r.model === 'calendar' && 'calendar',
  r.options.n_estimators && `${r.options.n_estimators} trees`, r.tag.replace(/^(fold|seed)/, '$1 ')
].filter(Boolean).join(' · ');
const number = n => n.toLocaleString('en-US', {maximumSignificantDigits: 6});

async function verifiedRecording(run, path, sha256) {
  const response = await fetch(path);
  if (!response.ok) throw Error(`Could not load ${run}.jsonl (HTTP ${response.status}).`);
  const bytes = await response.arrayBuffer();
  if (!window.crypto.subtle) throw Error('Open the study over HTTPS or localhost to verify the recording.');
  const digest = new Uint8Array(await crypto.subtle.digest('SHA-256', bytes));
  if (Array.from(digest, b => b.toString(16).padStart(2, '0')).join('') !== sha256) {
    throw Error(`Checksum mismatch for ${run}.jsonl.`);
  }
  const [host, ...rows] = new TextDecoder().decode(bytes).trim().split('\n').map(line => JSON.parse(line));
  return {host, rows};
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

function difference(row, other, key, measure = measures[key][1]) {
  const oldValue = measure(row, other);
  const newValue = measure(row, 'rust');
  const higher = key === 'quality' && metrics[row.metric].endsWith('↑');
  const gap = higher ? oldValue - newValue : newValue - oldValue;
  return {row, gap, newValue, oldValue, qualifies: key === 'quality' ? gap <= 0 : gap < 0};
}

// Both the illustrated summary and the ranked plots use this clock and scope.
function reading(row, other, key, clock) {
  if (key === 'quality' || key === 'rss') return difference(row,other,key);
  const phase = key === 'fit' || key === 'fitRSS' ? 'fit' : 'predict';
  const memory = key.endsWith('RSS');
  if (row.model === 'online' && (memory || clock === 'cpu')) return null;
  return difference(row,other,key,(r,e) => memory ?
    typical(r,e,phase,'extra_mib') : clock === 'cpu' ? cpuTime(r,e,phase) : typical(r,e,phase));
}

// Match the offline report's quarter-nanosecond units. Comparing decimal
// milliseconds after multiplying or adding can turn a tie into a win.
const ticksPerMs = 4_000_000;
function projection(row, other, batches) {
  const totals = clock => ['rust', other].map(engine =>
    Math.round(clock(row, engine, 'fit') * ticksPerMs) +
    batches * Math.round(clock(row, engine, 'predict') * ticksPerMs));
  const elapsed = totals(typical);
  const cpu = row.trials[0].rust.fit.cpu_trials_ms ? totals(cpuTime) : null;
  const qualifies = cpu !== null && difference(row, other, 'quality').qualifies &&
    elapsed[0] < elapsed[1] && cpu[0] < cpu[1];
  return {elapsed, cpu, qualifies};
}
