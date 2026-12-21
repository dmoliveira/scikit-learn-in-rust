import {curve, distribution, ratioLabel, ring} from './atlas-plots.js';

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
let cases, selected, highlight;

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
  return `${ratioLabel(m.oldValue/m.newValue)} · Rust ${cost(m.newValue,key)} vs ${cost(m.oldValue,key)}`;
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
  const url = new URL('atlas-v9.html',location.href);
  url.searchParams.set('case',item.id);
  if (other !== 'sklearn') url.searchParams.set('vs',other);
  if (clock !== 'elapsed') url.searchParams.set('clock',clock);
  if (metric !== 'fit') url.searchParams.set('metric',metric);
  if (mode !== 'line') url.searchParams.set('view',mode);
  url.hash = 'detail';
  return url;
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
  const items = cases.filter(d => d.stats[metric]);
  const count = items.length;
  el('plotTitle').textContent = quality ? 'Score by case' : `${titles[metric]} ratios`;
  el('plotNote').textContent = quality ? 'Primary score at six decimals · + better, = tied, − worse' :
    `${referenceName(other)} ÷ Rust · ${count} ranked cases · log scale · above 1× favors Rust`;
  if (!quality) {
    const method = element('a','One round ↘');
    method.href = '#method';
    method.onclick = () => { el('method').open = true; };
    el('plotNote').append(' · ', method);
  }
  el('scope').hidden = !memory.includes(metric);
  el('plotMode').hidden = el('ranked').hidden = el('box').hidden = quality;
  el('scores').hidden = !quality;
  if (quality) {
    scoreGrid();
    highlight = null;
  } else {
    items.sort((a,b) => a.ratio-b.ratio);
    highlight = distribution(items,mode, item => select(item));
  }
  highlight?.(selected);
}

function measurements(item) {
  const {row,stats} = item;
  el('caseNumber').textContent = `Case ${item.code}`;
  el('pick').value = item.id;
  el('caseTitle').textContent = item.name;
  const [n,p,q] = row.shape.map(number);
  el('shape').textContent = `${item.model} · ${n} train / ${q} test · ${p} features`;
  el('calls').href = `benchatlas.html?run=v9&case=${item.id}&vs=${other}#results`;
  el('permalink').href = currentLink(item);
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
  if (online) {
    const cpu = e => cpuTime(row,e,'replay');
    add('Replay CPU · ms',cpu('rust'),cpu(other),number,state(cpu('rust')-cpu(other)));
  }
  const notes = [];
  if (online) notes.push('Elapsed update and prediction totals share one replay CPU interval and peak.');
  const controls = {electricity:'persistence',beir:'BM25',taxi:'pickup-zone median'};
  if (item.control) notes.push(`Both engines trail the ${controls[row.name]} control (${row.naive.toFixed(6)}).`);
  if (row.name === 'taxi') notes.push('The scikit-learn fit uses sparse CG at tolerance 10⁻¹².');
  if (item.code === '33') notes.push('The corrected Ridge solve is closer to the independent solution despite higher RMSE than old Rust.');
  if (row.model === 'extra' || row.model === 'isolation') notes.push('Matching seeds across libraries can produce different trees.');
  el('context').textContent = notes.join(' ');
  const issues = [724,...Object.keys(investigations).filter(n => investigations[n].includes(+item.code))];
  el('issues').replaceChildren('Findings',...issues.map(n => {
    const a = element('a', `#${n} ↗`);
    a.href = `https://github.com/dmoliveira/scikit-learn-in-rust/issues/${n}`;
    return a;
  }));
  el('curveTitle').textContent = online ? 'Measured replay CPU' : 'One fit, repeated predictions';
  el('curveNote').textContent = online ? 'Two recorded calls · CPU ms per full replay' :
    `Projected ${clock} ms for 1–100 batches of ${q} rows, at a constant cost per batch.`;
}

function select(item,hash = location.hash) {
  selected = item;
  measurements(item);
  highlight?.(item);
  curve(item.row,other,clock);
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
      const label = !m ? '—' : key === 'quality' ? {win:'Better',loss:'Worse',tie:'Tied'}[cls] : ratioLabel(m.oldValue/m.newValue);
      cell.append(element('span',label,cls));
      cell.title = outcome(item,key);
    }
    tr.onclick = e => {if (!e.target.closest('a')) a.click();};
    return tr;
  }));
}

function update() {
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
  leaders(cases.filter(item => item.stats[metric]));
  register();
  plots();
  select(selected);
}

async function start() {
  if (!window.d3) throw Error('D3 is unavailable. Open the staged playbook or retry the live page.');
  const {rows} = await verifiedRecording('v9',`../research/${v9.file}.jsonl`,v9.sha256);
  cases = rows.map(describe);
  const requested = cases.find(d => d.id === params.get('case'));
  selected = requested ?? cases.find(d => d.id === 'ieee-linear');
  if (requested || !params.has('case')) el('status').hidden = true;
  else el('status').textContent = 'Unknown v9 case. Showing IEEE-CIS Fraud. Choose a case below.';
  el('dashboard').hidden = false;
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
  el('pick').replaceChildren(...cases.map(d => new Option(`${d.code} · ${d.name} · ${d.model}`,d.id)));
  el('pick').onchange = e => select(cases[e.target.selectedIndex]);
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
  update();
  if (['#detail','#cases','#method'].includes(location.hash)) el(location.hash.slice(1)).scrollIntoView();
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
