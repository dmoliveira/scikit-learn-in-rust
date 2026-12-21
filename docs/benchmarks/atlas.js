import {curve, distribution, ratioLabel, ring} from './atlas-plots.js?v=2';

// Case numbers are the data-line positions in the checksum-pinned v9 recording.
// Keep folds, seeds and representations separate, including in the issue ledger.
const investigations = {
  659: [14,17,20,23,28,63,64,65,66,67], 667: [3,6,10,13,16,19,22],
  688: [49,50,51,52,53], 689: [20], 700: [27,68,71], 712: [36,37,38,39,40,41],
  725: [17,20,28,42,46,64,65,66,67], 726: [14,17,23,28,63,64,65,66,67],
  727: [12,15,18,21,30], 728: [9,12,15], 729: [4,8,27,29,33,34,70],
  730: [24,54,55,56,57,58,59,61], 731: [49,50,51,53], 732: [25,26],
  733: [62], 734: [47,48,71], 735: [1,2,5,7,11,31,32,35,43,44,45,60,69]
};
const titles = {
  fit: 'Training time', response: 'Prediction time', rss: 'Peak memory', quality: 'Prediction quality',
  fitRSS: 'Training increase', queryRSS: 'Prediction increase'
};
const primary = ['fit','response','rss','quality'];
const memory = ['rss','fitRSS','queryRSS'];
const state = gap => gap > 0 ? 'loss' : gap < 0 ? 'win' : 'tie';
const cost = (value,key) => `${number(value)} ${memory.includes(key) ? 'MiB' : 'ms'}`;
const params = new URLSearchParams(location.search);
let other = params.get('vs') === 'baseline' ? 'baseline' : 'sklearn';
let clock = params.get('clock') === 'cpu' ? 'cpu' : 'elapsed';
let metric = Object.hasOwn(titles,params.get('metric')) ? params.get('metric') : 'fit';
let mode = params.get('view') === 'bars' ? 'bars' : 'line';
let edition, host, cases, selected, highlight;
let pending = 0;
const recordings = new Map();

function load(d) {
  if (!recordings.has(d)) {
    const request = verifiedRecording(`v${d.version}`,dataFile(d),d.sha256).catch(error => {
      recordings.delete(d);
      throw error;
    });
    recordings.set(d,request);
  }
  return recordings.get(d);
}

const ratioText = m => m.newValue === 0 ? (m.oldValue === 0 ? 'Both zero' : 'Rust zero') :
  ratioLabel(m.oldValue/m.newValue);
const verdict = gap => ({win:'Better',loss:'Worse',tie:'Tied'})[state(gap)];

function measure(row,key) {
  if (key === 'quality' || key === 'rss') return difference(row,other,key);
  const phase = key === 'fit' || key === 'fitRSS' ? 'fit' : 'predict';
  if (row.model === 'online' && (memory.includes(key) || clock === 'cpu')) return null;
  return difference(row,other,key,(r,e) => memory.includes(key) ?
    typical(r,e,phase,'extra_mib') : clock === 'cpu' ? cpuTime(r,e,phase) : typical(r,e,phase));
}

function outcome(item,key) {
  const m = item.stats[key];
  if (!m) return 'Shared replay';
  if (key === 'quality') return `${metrics[item.row.metric]} · Rust ${m.newValue.toFixed(6)} vs ${m.oldValue.toFixed(6)}`;
  return `${ratioText(m)} · Rust ${cost(m.newValue,key)} vs ${cost(m.oldValue,key)}`;
}

function describe(row,i) {
  const model = variant(row);
  const name = datasets[row.name];
  const code = String(i+1).padStart(2,'0');
  const control = row.naive != null && (metrics[row.metric].endsWith('↑') ?
    row.quality.rust.score < row.naive : row.quality.rust.score > row.naive);
  const id = caseId(row);
  const search = `${code} ${name} ${model} ${id} ${metrics[row.metric]}`.toLowerCase();
  return {row, id, code, name, model, search, control};
}

function summary(button) {
  const key = button.dataset.metric;
  const counts = {win:0, tie:0, loss:0};
  for (const item of cases) {
    const m = item.stats[key];
    if (m) counts[state(m.gap)]++;
  }
  const labels = key === 'quality' ? ['better','worse'] : key === 'rss' ? ['lower','higher'] : ['faster','slower'];
  const n = counts.win + counts.tie + counts.loss;
  button.setAttribute('aria-pressed',key === metric || (key === 'rss' && memory.includes(metric)));
  const label = element('span',titles[key],'metric-name');
  const wins = element('span',undefined,'wins');
  wins.append(element('b',counts.win),` / ${n} ${labels[0]}`);
  const rest = element('span',`${counts.loss} ${labels[1]}${counts.tie ? ` · ${counts.tie} tied` : ''}`,'rest');
  button.replaceChildren(label,wins,rest);
  ring(button, counts);
}

function currentLink(item) {
  const url = chartURL(edition,item.id,other,clock,metric,mode);
  url.hash = 'detail';
  return url;
}

function versionLink(d, hash) {
  const a = element('a');
  a.href = chartURL(d,selected.id,other,clock,metric,mode) + hash;
  a.onclick = event => {
    if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    switchEdition(d,selected.id,hash);
  };
  return a;
}

function versions() {
  const timed = ['fit','response'].includes(metric);
  const cpu = timed && clock === 'cpu';
  const key = cpu ? metric+'CPU' : metric;
  const label = timed ? `${clock === 'cpu' ? 'CPU' : 'Elapsed'} ${metric === 'fit' ? 'fit' : 'prediction'}` : titles[metric];
  el('stripNote').textContent = `${label} wins`;
  for (const [i,d] of editions.entries()) {
    const count = d[other][key];
    const total = cpu || metric.endsWith('RSS') ? d.batch : d.cases;
    const a = el('versions').children[i] ?? versionLink(d,'');
    if (!a.parentNode) {
      a.append(element('b',`v${d.version}`),element('span'),element('i'));
      el('versions').append(a);
    }
    a.querySelector('span').textContent = count == null ? '—' : `${count}/${total}`;
    a.style.setProperty('--portion',(count ?? 0)/total);
    a.title = `v${d.version} · Rust ${d.candidate} · ${count == null ? 'No CPU clock. Open elapsed times' :
      `${count} wins in ${total} cases`}`;
    a.setAttribute('aria-label',a.title);
    if (d === edition) a.setAttribute('aria-current','page');
    else a.removeAttribute('aria-current');
  }
}

function link(item,cls) {
  const a = element('a',undefined,cls);
  a.href = currentLink(item);
  a.dataset.case = item.id;
  a.onclick = event => {
    if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    select(item,'#detail');
    el('detail').focus({preventScroll:true});
    el('detail').scrollIntoView();
  };
  return a;
}

function leaders(items) {
  const losses = items.filter(d => d.gap > 0);
  const quality = metric === 'quality';
  // Only rank differences in comparable units. Keep scores in recording order.
  const list = quality ? losses : losses.sort((a,b) => b.gap-a.gap).slice(0,5);
  el('gapTitle').textContent = quality ? 'Lower scores' : 'Largest gaps';
  el('gapNote').textContent = quality ? 'Shortfall in each metric’s own units' :
    `Extra ${memory.includes(metric) ? 'memory' : clock+' time'} vs ${referenceName(other)}`;
  el('leaders').replaceChildren(...list.map(d => {
    const a = link(d,'leader');
    const label = element('span',undefined,'who');
    label.append(element('small',`#${d.code}`),d.name);
    const amount = quality ? d.gap.toFixed(6) : `+${cost(+d.gap.toPrecision(4),metric)}`;
    a.append(label, element('b',amount,'loss'),
      element('span',`${d.model}${quality ? ` · ${metrics[d.row.metric]}` : ''}`,'which'));
    if (!quality) {
      const bar = element('span',undefined,'track');
      bar.style.setProperty('--width',`${100*d.gap/list[0].gap}%`);
      a.append(bar);
    }
    return a;
  }));
  el('leaders').classList.toggle('scroll',quality);
  if (!losses.length) el('leaders').append(element('p','No shortfalls for this measure.'));
  el('showGaps').hidden = !losses.length;
  el('showGaps').textContent = losses.length === 1 ? 'See the case in the index →' : `See all ${losses.length} cases with gaps →`;
  el('showGaps').onclick = () => {
    el('search').value = '';
    el('filter').value = metric;
    register();
  };
}

function scoreGrid() {
  const grid = el('scores');
  grid.replaceChildren(...cases.map(item => {
    const a = link(item,item.state);
    a.textContent = `${item.code} ${{win:'+',loss:'−',tie:'='}[item.state]}`;
    a.title = `${item.name} · ${item.model} · ${item.reading}`;
    a.setAttribute('aria-label',`${a.textContent} · ${a.title}`);
    return a;
  }));
}

function plots() {
  const quality = metric === 'quality';
  const measured = cases.filter(d => d.stats[metric]);
  // A sampled increase of zero is real, but has no position on a logarithmic axis.
  const onScale = d => quality || (d.ratio > 0 && Number.isFinite(d.ratio));
  const items = measured.filter(onScale);
  const omitted = measured.filter(d => !onScale(d));
  el('unscaled').hidden = !omitted.length;
  el('unscaled').replaceChildren('Zero increase · off log scale: ',...omitted.map(item => {
    const a = link(item,item.state);
    a.textContent = `#${item.code} ${item.name}`;
    a.title = item.reading;
    return a;
  }));
  const count = items.length;
  el('plotTitle').textContent = quality ? 'Score by case' : `${titles[metric]} ratios`;
  el('plotNote').textContent = quality ? 'Primary score at six decimals · + better, = tied, − worse' :
    `${referenceName(other)} ÷ Rust · ${count} ranked cases · log scale · above 1× favors Rust`;
  if (!quality) {
    const method = element('a',host.rounds === 1 ? 'One round ↘' : `${host.rounds} rounds ↘`);
    method.href = '#method';
    method.onclick = () => { el('method').open = true; };
    el('plotNote').append(' · ', method);
  }
  el('scope').hidden = !memory.includes(metric);
  el('plotMode').hidden = el('ranked').hidden = el('box').hidden = quality || !count;
  el('scores').hidden = !quality;
  if (quality) {
    scoreGrid();
    highlight = null;
  } else if (count) {
    items.sort((a,b) => a.ratio-b.ratio);
    highlight = distribution(items,mode, item => select(item));
  } else highlight = null;
  highlight?.(selected);
}

function measurements(item) {
  const {row,stats} = item;
  el('caseNumber').textContent = `Case ${item.code}`;
  el('pick').value = item.id;
  el('caseTitle').textContent = item.name;
  const [n,p,q] = row.shape.map(number);
  el('shape').textContent = `${item.model} · ${n} train / ${q} test · ${p} features`;
  const url = currentLink(item);
  if (el('history').open) url.hash = 'history';
  el('permalink').href = url;
  url.pathname += 'benchatlas.html';
  url.searchParams.set('run',runKey(edition));
  url.searchParams.set('vs',other);
  url.hash = 'results';
  el('calls').href = el('trials').href = url;
  el('versus').textContent = referenceName(other);
  const online = row.model === 'online';
  const table = el('values');
  table.replaceChildren();
  function add(label,a,b,format,cls) {
    const tr = table.insertRow();
    const th = element('th',label);
    th.scope = 'row';
    tr.append(th);
    const first = tr.insertCell();
    first.textContent = format(a);
    first.className = cls;
    tr.insertCell().textContent = format(b);
  }
  const unit = clock === 'cpu' && !online ? 'CPU ms' : 'ms';
  for (const key of ['fit','response','rss','fitRSS','queryRSS','quality']) {
    if (online && ['fitRSS','queryRSS'].includes(key)) continue;
    const m = stats[key] ?? difference(row,other,key);
    const score = key === 'quality';
    const label = score ? metrics[row.metric] : `${titles[key]} · ${memory.includes(key) ? 'MiB' : unit}`;
    add(label,m.newValue,m.oldValue,score ? n => n.toFixed(6) : number,state(m.gap));
  }
  if (online && host.cpu_timer) {
    const cpu = e => cpuTime(row,e,'replay');
    add('Replay CPU · ms',cpu('rust'),cpu(other),number,state(cpu('rust')-cpu(other)));
  }
  const notes = [];
  if (online) notes.push(`Elapsed update and prediction totals share one replay ${host.cpu_timer ? 'CPU interval and ' : ''}peak.`);
  const controls = {electricity:'persistence',beir:'BM25',taxi:'pickup-zone median'};
  if (item.control) notes.push(`Rust trails the ${controls[row.name] ?? 'simple'} control (${row.naive.toFixed(6)}).`);
  if (row.name === 'taxi') notes.push('The scikit-learn fit uses sparse CG at tolerance 10⁻¹².');
  if (item.id === 'energy-ridge-fold3' && row.ridge_errors?.rust < row.ridge_errors?.baseline &&
      row.quality.rust.score > row.quality.baseline.score) notes.push('The corrected Ridge solve is closer to the independent solution despite higher RMSE than old Rust.');
  if (row.model === 'isolation' && !row.options.bootstrap) notes.push('In v1 Rust sampled with replacement and scikit-learn without replacement.');
  else if (row.model === 'extra' || row.model === 'isolation') notes.push('Matching seeds across libraries can produce different trees.');
  el('context').textContent = notes.join(' ');
  const issues = el('issues');
  issues.hidden = edition.version !== 9;
  issues.replaceChildren();
  if (!issues.hidden) {
    issues.append('Findings');
    for (const n of [724,...Object.keys(investigations).filter(n => investigations[n].includes(+item.code))]) {
      const a = element('a', `#${n} ↗`);
      a.href = `https://github.com/dmoliveira/scikit-learn-in-rust/issues/${n}`;
      issues.append(a);
    }
  }
  el('curveTitle').textContent = online ? (host.cpu_timer ? 'Measured replay CPU' : 'Measured replay time') : 'One fit, repeated predictions';
  el('curveNote').textContent = online ? `${host.repeats * host.rounds} recorded calls · ${host.cpu_timer ? 'CPU' : 'Update + prediction elapsed'} ms per replay` :
    `Projected ${clock} ms for 1–100 batches of ${q} rows, at a constant cost per batch.`;
}

function select(item,hash = location.hash) {
  selected = item;
  measurements(item);
  highlight?.(item);
  curve(item.row,other,clock);
  for (const [i,a] of [...el('versions').children].entries()) {
    a.href = chartURL(editions[i],item.id,other,clock,metric,mode);
  }
  compareCase();
  const a = el('active');
  a.replaceChildren(element('b',`${item.code} · ${item.name}`),element('span',item.reading,item.state),element('b','Inspect →'));
  a.setAttribute('aria-label',`Inspect ${item.name} ${item.model} · ${item.reading}`);
  for (const node of document.querySelectorAll('[data-case]')) {
    node.toggleAttribute('data-active',node.dataset.case === item.id);
  }
  const url = currentLink(item);
  url.hash = hash;
  history.replaceState(null,'',url);
}

function register() {
  const filter = el('filter').value;
  const terms = el('search').value.trim().toLowerCase().replace(/^#/,'').split(/\s+/);
  const visible = cases.filter(item => {
    if (!terms.every(t => item.search.includes(t))) return false;
    if (filter === 'joint') return primary.every(key => item.stats[key]?.qualifies);
    if (filter === 'control') return item.control;
    return filter === 'all' || item.stats[filter]?.gap > 0;
  });
  el('listNote').textContent = `${referenceName(other)} ÷ Rust · ${clock} time and peak RSS. Above 1× favors Rust. Score uses each case’s own metric.`;
  el('count').textContent = `${visible.length} / ${cases.length}`;
  el('empty').hidden = visible.length > 0;
  el('index').replaceChildren(...visible.map(item => {
    const tr = element('tr');
    const th = element('th');
    th.scope = 'row';
    const a = link(item,'case');
    a.toggleAttribute('data-active',item === selected);
    a.append(element('span',item.code),element('b',item.name),element('small',item.model));
    th.append(a);
    tr.append(th);
    for (const key of primary) {
      const cell = tr.insertCell();
      const m = item.stats[key];
      const cls = m ? state(m.gap) : 'shared';
      const label = !m ? '—' : key === 'quality' ? verdict(m.gap) : ratioText(m);
      cell.append(element('span',label,cls));
      cell.title = outcome(item,key);
    }
    tr.onclick = e => {if (!e.target.closest('a')) a.click();};
    return tr;
  }));
}

function update(hash) {
  for (const item of cases) {
    item.stats = Object.fromEntries(Object.keys(titles).map(k => [k,measure(item.row,k)]));
    const m = item.stats[metric];
    item.state = m ? state(m.gap) : 'shared';
    item.gap = m?.gap;
    item.ratio = m && metric !== 'quality' ? m.oldValue/m.newValue : null;
    item.reading = outcome(item,metric);
  }
  for (const button of document.querySelectorAll('[data-clock]')) button.setAttribute('aria-pressed',button.dataset.clock === clock);
  for (const button of document.querySelectorAll('[data-view]')) button.setAttribute('aria-pressed',button.dataset.view === mode);
  document.querySelectorAll('[data-metric]').forEach(summary);
  versions();
  leaders(cases.filter(item => item.stats[metric]));
  register();
  plots();
  select(selected,hash);
}

// Fetch older recordings only when the reader asks for this case's history.
async function compareCase() {
  const panel = el('history');
  if (!panel.open) return;
  const item = selected;
  const note = el('historyNote');
  const table = panel.querySelector('table');
  table.hidden = true;
  note.textContent = 'Checking the other recordings…';
  const results = await Promise.allSettled(editions.map(load));
  if (selected !== item || !panel.open) return;
  const score = metric === 'quality';
  const timed = metric === 'fit' || metric === 'response';
  const unit = score ? metrics[item.row.metric] : `${titles[metric]} · ${timed ? clock+' ms' : 'MiB'}`;
  note.textContent = `${item.name} · ${item.model} · ${unit}. Each version uses its own reference measurement.`;
  el('historyRef').textContent = referenceName(other);
  const body = el('historyRows');
  body.replaceChildren();
  const cells = [];
  for (const [i,result] of results.entries()) {
    const d = editions[i];
    const tr = body.insertRow();
    const th = element('th');
    tr.append(th);
    const row = result.value?.rows.find(r => caseId(r) === item.id);
    const a = row ? versionLink(d,'#history') : element('span');
    a.textContent = `v${d.version}`;
    if (d === edition) a.setAttribute('aria-current','page');
    th.append(a);
    const missing = result.status === 'rejected' ? 'Verification failed' : !row ? 'Not recorded' :
      timed && clock === 'cpu' && !result.value.host.cpu_timer ? 'No CPU clock' : null;
    const m = missing ? null : measure(row,metric);
    if (!m) {
      const td = tr.insertCell();
      td.colSpan = 3;
      td.textContent = missing ?? 'Shared replay';
      continue;
    }
    for (const v of [m.newValue,m.oldValue]) {
      const td = tr.insertCell();
      td.textContent = score ? v.toFixed(6) : number(v);
      if (!score) cells.push([td,v]);
    }
    const td = tr.insertCell();
    td.textContent = score ? verdict(m.gap) : ratioText(m);
    td.className = state(m.gap);
  }
  const max = Math.max(...cells.map(([,v]) => v),0);
  for (const [td,v] of cells) td.style.setProperty('--portion',max ? v/max : 0);
  table.hidden = false;
}

async function switchEdition(d,id,hash,notice = '') {
  const token = ++pending;
  const status = el('status');
  const dashboard = el('dashboard');
  dashboard.setAttribute('aria-busy','true');
  let data;
  try {
    data = await load(d);
  } catch (error) {
    if (pending !== token) return;
    dashboard.removeAttribute('aria-busy');
    status.hidden = false;
    status.textContent = `${error.message} ${edition ? `Still showing v${edition.version}.` : ''}`;
    return;
  }
  if (pending !== token) return;
  dashboard.removeAttribute('aria-busy');
  edition = d;
  host = data.host;
  cases = data.rows.map(describe);
  const requested = cases.find(item => item.id === id);
  selected = requested ?? cases.find(item => item.id === 'ieee-linear') ?? cases[0];
  const version = `v${d.version}`;
  const messages = [notice];
  if (d.version === 2) messages.push('Charts include all 71 cases. The original v2 summary separates NYC Taxi from the first 70.');
  if (id && !requested) messages.push(`Case not recorded in ${version}. Showing ${selected.name}.`);
  if (!host.cpu_timer && clock === 'cpu') {
    clock = 'elapsed';
    messages.push(`No CPU clock in ${version}. Showing elapsed time.`);
  }
  status.textContent = messages.filter(Boolean).join(' ');
  status.hidden = !status.textContent;
  document.title = `BenchAtlas ${version} · Benchmarks`;
  el('edition').textContent = `BenchAtlas ${version}`;
  el('coverage').replaceChildren(`${d.cases} cases · ${d.datasets} datasets `,
    element('span',`${host.cpu} · ${host.threads} thread${host.threads === 1 ? '' : 's'}`));
  el('candidate').textContent = `Rust ${d.version === 9 ? '0.14.0' : d.candidate} vs`;
  el('reference').options[0].text = `scikit-learn ${host.sklearn}`;
  el('reference').options[1].text = `Old Rust · ${host.baseline_revision?.slice(0,8) ?? 'fdfa4413'}`;
  el('cpu').disabled = !host.cpu_timer;
  el('cpu').textContent = host.cpu_timer ? 'CPU' : 'CPU from v6';
  el('sample').textContent = `${version} · Rust ${d.candidate} · ${host.rounds} round${host.rounds === 1 ? '' : 's'} × ${host.repeats} timed calls per phase. ` +
    `Timings are medians. ${d.batch} batch cases support projections. ` +
    (host.cpu_timer ? 'CPU time sums work across process threads.' : 'Only elapsed time was recorded.');
  el('guide').href = guide(d);
  el('download').href = dataFile(d);
  el('download').download = `benchatlas-${version}.jsonl`;
  el('findings').textContent = d.version === 9 ? 'Findings ↗' : 'Roadmap ↗';
  el('findings').href = `https://github.com/dmoliveira/scikit-learn-in-rust/issues/${d.version === 9 ? 724 : 588}`;
  el('pick').replaceChildren(...cases.map(item => new Option(`${item.code} · ${item.name} · ${item.model}`,item.id)));
  dashboard.hidden = false;
  el('comparison').inert = false;
  update(hash);
  if (['#detail','#cases','#method','#history'].includes(hash)) {
    const target = el(hash.slice(1));
    if (target.matches('details')) target.open = true;
    target.scrollIntoView();
  }
}

async function start() {
  if (!window.d3) throw Error('D3 is unavailable. Open the staged playbook or retry the live page.');
  el('reference').value = other;
  el('reference').onchange = e => {other = e.target.value; update();};
  if (memory.includes(metric)) el('memory').value = metric;
  el('memory').onchange = e => {metric = e.target.value; update();};
  for (const button of document.querySelectorAll('[data-metric]')) {
    button.onclick = () => {
      metric = button.dataset.metric;
      el('memory').value = 'rss';
      update();
    };
  }
  for (const button of document.querySelectorAll('[data-clock]')) {
    button.onclick = () => {clock = button.dataset.clock; update();};
  }
  for (const button of document.querySelectorAll('[data-view]')) {
    button.onclick = () => {mode = button.dataset.view; update();};
  }
  el('pick').onchange = e => select(cases[e.target.selectedIndex]);
  el('history').ontoggle = () => {
    if (!selected) return;
    const url = currentLink(selected);
    if (el('history').open) url.hash = 'history';
    el('permalink').href = url;
    if (location.hash === '#history' || el('history').open) history.replaceState(null,'',url);
    compareCase();
  };
  el('permalink').onclick = async event => {
    event.preventDefault();
    const link = el('permalink');
    try {
      await navigator.clipboard.writeText(link.href);
      link.textContent = 'Copied ✓';
      setTimeout(() => {link.textContent = 'Copy link';},1800);
    } catch {
      prompt('Copy this case link',link.href);
    }
  };
  el('filter').onchange = el('search').oninput = register;
  el('empty').querySelector('button').onclick = () => {
    el('search').value = '';
    el('filter').value = 'all';
    register();
    el('search').focus();
  };
  const requested = editionFor(params.get('run'));
  await switchEdition(requested ?? latest,params.get('case'),location.hash,
    !requested && params.has('run') ? `Unknown edition. Showing v${latest.version}.` : '');
  if (!edition) return;
  let width = el('dashboard').clientWidth;
  new ResizeObserver(() => {
    if (width === el('dashboard').clientWidth) return;
    width = el('dashboard').clientWidth;
    plots();
    curve(selected.row,other,clock);
  }).observe(el('dashboard'));
}

start().catch(error => {
  el('dashboard').hidden = true;
  el('status').hidden = false;
  el('status').textContent = error.message;
});
