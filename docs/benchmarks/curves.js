'use strict';

const el = id => document.getElementById(id);
const revision = 'aa2865e902922ef3594bfa13e823998745826284';
const archives = {
  images: 'dcead9c3ae774cf8c90bfc66d36e35b5ba91a8c9126df0736f4a3de590eba803',
  linear: '20e5dbc5ff9f3dcce440cd9b1e0def4c3c4688b3664df49218736408d477c3e1'
};
const path = suite => `../research/${suite}-curve-aa2865e.jsonl`;
const models = {default:'scikit-learn default', brute:'scikit-learn brute', sklearn:'scikit-learn', binding:'Rust via Python'};
const integer = n => n.toLocaleString('en-US');
const ms = n => `${Number(n.toPrecision(4))} ms`;
const median = values => values.sort((a,b) => a-b)[1]; // Three archived rounds.
const workload = row => row.model === 'knn' ? row.name : row.model;
const matrix = row => `${integer(row.shape[0])} × ${row.shape[1]}${row.name === 'collinear' ? ' · near-copy' : ''}`;

async function load(suite) {
  const response = await fetch(path(suite));
  if (!response.ok) throw Error('Workload archive unavailable.');
  const bytes = await response.arrayBuffer();
  const hash = await crypto.subtle.digest('SHA-256', bytes);
  if (Array.from(new Uint8Array(hash), b => b.toString(16).padStart(2,'0')).join('') !== archives[suite])
    throw Error('Workload archive checksum mismatch.');
  const [header,...rows] = new TextDecoder().decode(bytes).trim().split('\n').map(line => JSON.parse(line));
  if (header.revision !== revision || header.rounds !== 3 || header.threads !== 1)
    throw Error('This is a different build or timing budget.');
  return rows;
}

// A cheaper fit can be depleted by slow prediction. A zero initial debt
// in the archive is not a promise of cheaper predictions forever.
function crossing(debt, saving) {
  if (debt > 0) {
    if (saving <= 0) return 'A slower fit and no prediction savings: there is no break-even.';
    return `First batch count that repays the extra fit time: ${integer(Math.ceil(debt/saving))}.`;
  }
  if (saving < 0) return `The fit advantage runs out. Rust costs more from batch ${integer(Math.floor(debt/saving)+1)}.`;
  return 'Rust starts with no extra fit cost and keeps that advantage as the batch count grows.';
}

function inspect(row, engine) {
  const image = row.model === 'knn', summary = row.summary[engine], quality = row.quality[engine];
  const suite = image ? 'images' : 'linear';
  el('ratio').textContent = `${integer(row.shape[2])} queries · prediction ratio ${summary.ratio.toFixed(3)}× · 95% interval [${summary.interval.map(n => n.toFixed(3)).join(', ')}].`;
  el('quality').textContent = image
    ? `${quality.label_disagreements} label disagreements. ${quality.reordered_rows} queries had a different neighbor order; ${quality.different_sets} had a different set. ${row.name === 'ties' ? 'This is a duplicate and distance-tie check.' : 'The 4,096-query batches cycle through 360 test images.'}`
    : `Maximum prediction gap ${quality.max_prediction_error.toExponential(2)}. ${row.name === 'collinear' ? 'The last column almost repeats the first.' : 'The features are independent Gaussian draws.'}`;
  el('values').replaceChildren();
  el('other').textContent = models[engine];
  function add(label, value) {
    const tr = el('values').insertRow();
    const th = document.createElement('th');
    th.scope = 'row';
    th.textContent = label;
    tr.append(th);
    for (const key of ['native',engine]) tr.insertCell().textContent = value(key);
  }
  for (const [phase, title] of [['fit','Fit'], ['predict','Batch']]) {
    const measure = (key, field) => median(row.trials.map(t => t[key][phase][field]));
    add(title, key => ms(measure(key,'median_ms')));
    add(`${title} peak MiB`, key => measure(key,'peak_mib').toFixed(2));
    add(`${title} extra MiB`, key => measure(key,'extra_mib').toFixed(2));
  }
  if (image) {
    add('Accuracy', key => `${(100*row.quality[key].accuracy).toFixed(2)}%`);
    add('Max distance gap', key => row.quality[key].max_distance_error.toExponential(2));
  } else {
    add('Scaled residual', key => row.quality[key].gradient_inf.toExponential(2));
    if (row.model === 'logistic') add('Solver steps', key => row.trials[0][key].steps);
  }
  el('digest').textContent = row.sha256;
  el('raw').href = path(suite);
  el('rerun').textContent = `python benchmarks/workload_curve.py ${suite} --output target/${suite}.jsonl`;
  const debt = summary.native_extra_fit_ms, saving = summary.saved_per_batch_ms;
  el('crossing').textContent = crossing(debt, saving);
  el('math').textContent = `Rust minus comparison: ${ms(debt)} for the fit, ${ms(-saving)} per batch.`;
  function project() {
    const count = el('count');
    if (!count.validity.valid) {
      el('projection').value = 'Enter a whole number from 0 to 1,000,000.';
      el('share').removeAttribute('href');
      return;
    }
    const gap = debt - count.valueAsNumber * saving;
    el('projection').value = gap === 0 ? 'Projected tie' : `Projected: native Rust takes ${ms(Math.abs(gap))} ${gap < 0 ? 'less' : 'more'}.`;
    el('share').href = `?${new URLSearchParams({model:workload(row), revision, fixture:row.sha256, engine, batches:count.value})}`;
  }
  el('count').oninput = project;
  project();
}

function render(rows) {
  const model = el('model'), shape = el('matrix'), engine = el('engine');
  const params = new URLSearchParams(location.search);
  const selected = rows.find(r => r.sha256 === params.get('fixture'));
  model.value = params.get('model') ?? 'digits';
  if (params.has('batches')) el('count').value = params.get('batches');
  const pinned = ['revision','fixture','engine','batches'].some(key => params.has(key));
  if (!model.value || (pinned && (!selected || params.get('revision') !== revision ||
      workload(selected) !== model.value || !params.has('batches') || !el('count').validity.valid ||
      !Object.hasOwn(models, params.get('engine')) || !Object.hasOwn(selected.summary, params.get('engine')))))
    throw Error('That exact comparison is unavailable. Open the benchmark charts to choose another.');
  let batch = selected?.shape[2] ?? 1;
  function draw() {
    const group = rows.filter(r => workload(r) === model.value && matrix(r) === shape.value);
    const current = group.find(r => r.shape[2] === batch) ?? group[0];
    const key = engine.value;
    const span = Math.max(1, ...group.flatMap(r => r.summary[key].interval.map(x => Math.abs(Math.log2(x)))));
    const position = value => `${50 + 42 * Math.log2(value) / span}%`;
    el('meaning').textContent = `Queries per batch · ${models[key]} time divided by native Rust time. The dot is the median and the line is the 95% interval. Equal distances from the center mean reciprocal speedups.`;
    el('curve').replaceChildren();
    for (const row of group) {
      const label = document.createElement('label');
      const title = document.createElement('span');
      const radio = document.createElement('input');
      radio.type = 'radio';
      radio.name = 'batch';
      radio.value = row.shape[2];
      radio.checked = row === current;
      radio.onchange = () => {
        batch = row.shape[2];
        inspect(row, key);
      };
      title.append(radio, integer(row.shape[2]));
      const track = document.createElement('span'), number = document.createElement('b');
      const {interval,ratio} = row.summary[key];
      track.className = 'track';
      track.style.setProperty('--lo', position(interval[0]));
      track.style.setProperty('--hi', position(interval[1]));
      track.style.setProperty('--at', position(ratio));
      number.textContent = `${ratio.toFixed(2)}×`;
      label.append(title,track,number);
      el('curve').append(label);
    }
    batch = current.shape[2];
    inspect(current, key);
  }
  function setup(initial) {
    const group = rows.filter(r => workload(r) === model.value);
    const choices = [...new Set(group.map(matrix))];
    const previous = shape.value;
    shape.replaceChildren(...choices.map(label => new Option(label,label)));
    if (initial && selected) shape.value = matrix(selected);
    else if (choices.includes(previous)) shape.value = previous;
    const keys = group[0].model === 'knn' ? ['default','brute'] : ['sklearn','binding'];
    const before = engine.value;
    engine.replaceChildren(...keys.map(key => new Option(models[key],key)));
    if (initial && selected) engine.value = params.get('engine');
    else if (keys.includes(before)) engine.value = before;
    draw();
  }
  model.onchange = () => setup(false);
  shape.onchange = engine.onchange = draw;
  setup(true);
  el('runner').href = `https://github.com/dmoliveira/scikit-learn-in-rust/blob/${revision}/benchmarks/workload_curve.py`;
  el('status').textContent = `Recorded at ${revision.slice(0,7)} · Apple M5 Pro · one thread · scikit-learn 1.10.0 · ${rows.length} checked workloads`;
  el('lab').hidden = false;
}

Promise.all(Object.keys(archives).map(load)).then(groups => render(groups.flat())).catch(error => {
  el('status').textContent = error.message;
});
