// The axes are logarithmic, but ranks, quartiles and fences use the original ratios.
export const ratioLabel = x => {
  if (x === 1) return '1×';
  const rounded = Number(x.toPrecision(3));
  return rounded === 1 ? (x > 1 ? '>1×' : '<1×') : `${rounded}×`;
};

// Keep the real numbers, links and accessible labels available immediately.
// A new selection replaces the SVG. Never let its old timer redraw the new one.
const reduced = matchMedia('(prefers-reduced-motion: reduce)');
const mix = (a,b,t) => t === 1 ? b : a + (b-a)*t;
function animate(svg, draw, duration = 480) {
  const node = svg.node();
  if (reduced.matches) {
    draw(1);
    return () => {};
  }
  draw(0);
  const timer = d3.timer(ms => {
    if (!node.isConnected) return timer.stop();
    if (reduced.matches || ms >= duration) return finish();
    draw(d3.easeCubicInOut(ms/duration));
  });
  node.setAttribute('data-moving','');
  function finish() {
    if (!node.hasAttribute('data-moving')) return;
    timer.stop();
    draw(1);
    node.removeAttribute('data-moving');
  }
  return finish;
}

const rings = new WeakMap();
export function ring(node, counts) {
  const svg = d3.select(node).append('svg').attr('viewBox', '-36 -36 72 72').attr('aria-hidden', true);
  const slices = d3.pie().sort(null).value(d => d[1])(Object.entries(counts));
  const arc = d3.arc().innerRadius(26).outerRadius(34).padAngle(.045).cornerRadius(2);
  const paths = svg.selectAll('path').data(slices).join('path').attr('class', d => d.data[0]);
  const before = rings.get(node) ?? [0,0,0];
  const angles = before.slice();
  rings.set(node,angles);
  animate(svg, t => {
    slices.forEach((s,i) => {angles[i] = mix(before[i],s.endAngle,t);});
    paths.attr('d', (_,i) => arc({startAngle:angles[i-1] ?? 0, endAngle:angles[i]}));
  },600);
  svg.append('text').attr('dy', '.35em').text(`${Math.round(100 * counts.win / d3.sum(slices, d => d.value))}%`);
}

function canvas(id, height) {
  const node = el(id);
  node.replaceChildren();
  const width = node.clientWidth;
  const svg = d3.select(node).append('svg').attr('viewBox', `0 0 ${width} ${height}`).attr('aria-hidden', true);
  return {svg, width};
}

function rule(svg, x1, y1, x2, y2, cls = 'grid') {
  return svg.append('line').attr('x1', x1).attr('y1', y1).attr('x2', x2).attr('y2', y2).attr('class', cls);
}

function text(svg, x, y, value, anchor = 'middle') {
  return svg.append('text').attr('x', x).attr('y', y).attr('text-anchor', anchor).text(value);
}

// Include parity even for a one-sided sample. Thin tick labels on narrow screens.
function logAxis(values, range, spacing) {
  const lo = Math.min(1, values[0]), hi = Math.max(1, values.at(-1));
  const pad = Math.log2(hi / lo) * .055 || .1;
  const scale = d3.scaleLog([lo / 2 ** pad, hi * 2 ** pad], range);
  const ticks = [1];
  const candidates = scale.ticks(40).sort((a,b) => Math.abs(Math.log(a)) - Math.abs(Math.log(b)));
  for (const t of candidates) {
    if (ticks.every(v => Math.abs(scale(t) - scale(v)) > spacing)) ticks.push(t);
  }
  return {scale, ticks};
}

function showTip(event, item) {
  const tip = el('tip');
  tip.replaceChildren(element('b', `${item.code} · ${item.name}`),
    element('span', item.model), element('strong', item.reading, item.state));
  tip.hidden = false;
  const left = Math.min(event.clientX + 12, innerWidth - tip.offsetWidth - 8);
  const top = event.clientY - tip.offsetHeight - 14;
  tip.style.left = `${Math.max(8, left)}px`;
  tip.style.top = `${top < 8 ? event.clientY + 15 : top}px`;
}

const hideTip = () => { el('tip').hidden = true; };
window.addEventListener('scroll', hideTip, {passive: true});

let previousRank, previousBox, previousCurve;

export function distribution(items, mode, choose) {
  hideTip();
  const {svg, width} = canvas('ranked', 222);
  const ratios = items.map(d => d.ratio);
  const x = d3.scaleLinear([0, items.length-1], [52, width - 12]);
  const {scale:y, ticks} = logAxis(ratios, [190, 14], 24);
  const base = y(1);
  for (const tick of ticks) {
    const cls = tick === 1 ? 'parity' : 'grid';
    rule(svg, 46, y(tick), width - 5, y(tick), cls);
    text(svg, 39, y(tick)+4, ratioLabel(tick), 'end').attr('class', cls);
  }
  const last = items.length;
  const step = width > 480 ? 10 : 20;
  for (const n of [1, ...d3.range(step, last-4, step), last]) text(svg, x(n-1), 215, n);

  const py = d => y(d.ratio);
  // The envelope follows rank. Individual cases can move to a different
  // rank, so interpolate those by stable ID, never by JSONL row number.
  const before = previousRank?.width === width && previousRank.mode === mode ? previousRank : null;
  const old = new Map(before?.points.map(p => [p.id,p]));
  const points = items.map((d,i) => ({id:d.id,x:x(i),y:py(d)}));
  const starts = points.map(p => old.get(p.id) ?? {x:p.x,y:base});
  const heights = points.map((p,i) => before ?
    before.heights[Math.round(i*(before.heights.length-1)/Math.max(1,last-1))] : base);
  const startHeights = heights.slice();
  const current = starts.map(p => ({...p}));
  previousRank = {width,mode,points:current,heights};
  let drawMarks;
  if (mode === 'line') {
    const area = d3.area().x((_,i) => x(i)).y0(base).y1(v => v);
    const line = d3.line().x((_,i) => x(i)).y(v => v);
    for (const [cls, end] of [['win', 0], ['loss', 198]]) {
      const grad = svg.append('linearGradient').attr('id', cls).attr('gradientUnits','userSpaceOnUse')
        .attr('x1', 0).attr('x2', 0).attr('y1', base).attr('y2', end).attr('class', cls);
      grad.append('stop').attr('offset', 0).attr('stop-color', 'currentColor').attr('stop-opacity', .05);
      grad.append('stop').attr('offset', 1).attr('stop-color', 'currentColor').attr('stop-opacity', .5);
      svg.append('clipPath').attr('id', `clip-${cls}`).append('rect')
        .attr('width', width).attr('y', Math.min(end,base)).attr('height', Math.abs(end-base));
      const g = svg.append('g').attr('clip-path', `url(#clip-${cls})`);
      g.append('path').attr('class','fill').attr('fill', `url(#${cls})`);
      g.append('path').attr('class', `trace ${cls}`);
    }
    const dots = svg.selectAll('circle').data(items).join('circle')
      .attr('r', width < 500 ? 1.5 : 2.5).attr('class', d => d.state);
    drawMarks = () => {
      svg.selectAll('path.fill').attr('d',area(heights));
      svg.selectAll('path.trace').attr('d',line(heights));
      dots.attr('cx',(_,i) => current[i].x).attr('cy',(_,i) => current[i].y);
    };
  } else {
    const w = (x(1)-x(0)) * .78;
    const bars = svg.selectAll('rect').data(items).join('rect')
      .attr('width', w).attr('rx', Math.min(1.5,w/2)).attr('class', d => d.state);
    drawMarks = () => bars.attr('x',(_,i) => current[i].x-w/2)
      .attr('y',(_,i) => Math.min(base,current[i].y))
      .attr('height',(_,i) => Math.max(1,Math.abs(base-current[i].y)));
  }
  const top = items.at(-1);
  if (py(items[Math.floor(last*.6)]) - py(top) > 32) {
    const label = width < 440 ? `#${top.code}` : top.name;
    text(svg, width-24, py(top)-4, `${label} · ${ratioLabel(top.ratio)}`, 'end').attr('class','extreme');
  }
  const cursor = svg.append('g').attr('class', 'cursor');
  rule(cursor, 0, 6, 0, 195, 'guide');
  cursor.append('circle').attr('r', 5);
  const at = event => Math.max(0, Math.min(last-1, Math.round(x.invert(d3.pointer(event,svg.node())[0]))));
  const slide = i => {
    cursor.attr('transform', `translate(${current[i].x},0)`);
    cursor.select('circle').attr('cy', current[i].y).attr('class', items[i].state);
  };
  const slider = el('ranked');
  let index;
  const finish = animate(svg,t => {
    points.forEach((p,i) => {
      current[i].x = mix(starts[i].x,p.x,t);
      current[i].y = mix(starts[i].y,p.y,t);
      heights[i] = mix(startHeights[i],p.y,t);
    });
    drawMarks();
    if (index >= 0) slide(index);
  },before ? 460 : 680);
  slider.setAttribute('aria-valuemax', last);
  slider.onkeydown = event => {
    finish();
    if (event.key === 'Enter') {el('active').click(); return;}
    const next = {ArrowLeft:index-1, ArrowDown:index-1, ArrowRight:index+1, ArrowUp:index+1, Home:0, End:last-1};
    if (!Object.hasOwn(next,event.key)) return;
    event.preventDefault();
    choose(items[Math.min(last-1,Math.max(0,next[event.key]))]);
  };
  svg.on('pointermove', event => {
    finish();
    const i = at(event);
    cursor.attr('display',null);
    slide(i);
    showTip(event,items[i]);
  }).on('pointerleave', () => {
    hideTip();
    if (index < 0) cursor.attr('display','none');
    else slide(index);
  })
    .on('click', event => {finish(); hideTip(); choose(items[at(event)]);});

  boxplot(items, ratios, choose);
  return selected => {
    index = items.indexOf(selected);
    cursor.attr('display', index < 0 ? 'none' : null);
    if (index < 0) {
      slider.setAttribute('aria-valuetext', `${selected.reading}. Use arrow keys to choose a ranked case.`);
      slider.setAttribute('aria-valuenow', 1);
    } else {
      slide(index);
      slider.setAttribute('aria-valuenow', index+1);
      slider.setAttribute('aria-valuetext', `${selected.code} ${selected.name} ${selected.model}: ${selected.reading}`);
    }
  };
}

function boxplot(items, ratios, choose) {
  const [q1,median,q3] = [.25,.5,.75].map(p => d3.quantileSorted(ratios,p));
  const fence = (q3-q1) * 1.5;
  const min = ratios.find(x => x >= q1-fence);
  const max = ratios.findLast(x => x <= q3+fence);
  const outside = items.filter(d => d.ratio < min || d.ratio > max);
  el('quartiles').replaceChildren(...['Q1','Median','Q3'].map((name,i) => {
    const label = element('span', `${name} `);
    label.append(element('b', ratioLabel([q1,median,q3][i])));
    return label;
  }));
  const {svg, width} = canvas('whiskers',70);
  const {scale:x, ticks} = logAxis(ratios,[23,width-24],width < 480 ? 40 : 52);
  // Pack overlapping dots vertically without jittering their measured ratios.
  const lanes = [];
  const offsets = outside.map(d => {
    const pos = x(d.ratio);
    let lane = lanes.findIndex(last => pos-last > 9);
    if (lane < 0) lane = lanes.length;
    lanes[lane] = pos;
    return Math.ceil(lane/2) * (lane%2 ? -9 : 9);
  });
  const center = Math.max(25,7+Math.floor(lanes.length/2)*9);
  svg.attr('viewBox',`0 0 ${width} ${center*2+20}`);
  for (const t of ticks) {
    rule(svg, x(t), 5, x(t), center*2-4, t === 1 ? 'parity' : 'grid');
    text(svg, x(t), center*2+11, ratioLabel(t));
  }
  const whisker = rule(svg,0,center,0,center,'whisker');
  const caps = [0,1].map(() => rule(svg,0,center-8,0,center+8,'whisker'));
  const box = svg.append('rect').attr('y',center-13).attr('rx',4).attr('height',26).attr('class','iqr');
  const mid = rule(svg,0,center-13,0,center+13,'median');
  const target = [min,q1,median,q3,max].map(x);
  const start = previousBox?.width === width ? previousBox.positions : target.map(() => x(median));
  const positions = start.slice();
  previousBox = {width,positions};
  animate(svg,t => {
    target.forEach((v,i) => {positions[i] = mix(start[i],v,t);});
    const [left,lo,m,hi,right] = positions;
    whisker.attr('x1',left).attr('x2',right);
    caps[0].attr('x1',left).attr('x2',left);
    caps[1].attr('x1',right).attr('x2',right);
    box.attr('x',lo).attr('width',hi-lo);
    mid.attr('x1',m).attr('x2',m);
  });
  svg.selectAll('circle').data(outside).join('circle').attr('cx',d => x(d.ratio))
    .attr('cy',(_,i) => center+offsets[i]).attr('class','outlier').attr('r',3.6).attr('tabindex',0).attr('role','button')
    .attr('aria-label', d => `${d.code} ${d.name} ${d.model} · ${ratioLabel(d.ratio)}`)
    .on('pointerenter', showTip).on('pointerleave', hideTip)
    .on('focus', (event,d) => {
      const {left,top} = event.target.getBoundingClientRect();
      showTip({clientX:left,clientY:top},d);
    }).on('blur',hideTip)
    .on('click', (_,d) => {hideTip(); choose(d);})
    .on('keydown', (e,d) => {
      if (e.key === 'Enter' || e.key === ' ') {e.preventDefault(); choose(d);}
    });
  svg.attr('aria-hidden',null);
  el('whiskers').setAttribute('aria-label', `Whiskers ${ratioLabel(min)} to ${ratioLabel(max)}. ${outside.length} outliers.`);
}

// For early replays, sum the recorded elapsed intervals within each call.
// Never turn interleaved updates and predictions into a batch projection.
export function curve(row, other, clock) {
  const online = row.model === 'online';
  const data = online ? row.trials.flatMap(trial => trial.rust.fit.trials_ms.map((_,i) =>
    ['rust',other].map(e => trial[e].replay?.cpu_trials_ms[i] ??
      (trial[e].fit.trials_ms[i] + trial[e].predict.trials_ms[i])))) :
    d3.range(1,101).map(n => projection(row,other,n)[clock].map(v => v/ticksPerMs));
  const count = data.length;
  const {svg,width} = canvas('curve',188);
  const x = d3.scaleLinear([1,count],[48,width-14]);
  const y = d3.scaleLinear([0,d3.max(data.flat())],[155,12]).nice(4);
  for (const t of y.ticks(4)) {
    rule(svg,43,y(t),width-9,y(t));
    text(svg,36,y(t)+4,d3.format('.3~s')(t),'end');
  }
  for (const t of online ? d3.range(1,count+1) : [1,25,50,75,100]) text(svg,x(t),180,t);
  const guide = rule(svg,0,6,0,155,'guide');
  const lines = [];
  const points = ['candidate','reference'].map(cls => {
    lines.push(svg.append('path').attr('class', `trace ${cls}`));
    return svg.append('circle').attr('r',4.5).attr('class',cls);
  });
  const slider = el('batches');
  slider.max = count;
  slider.setAttribute('aria-label',online ? 'Recorded replay' : 'Prediction batches');
  const heights = data.map(pair => pair.map(y));
  const before = previousCurve?.length === count ? previousCurve : heights.map(() => [155,155]);
  const current = before.map(pair => pair.slice());
  previousCurve = current;
  const paths = [0,1].map(i => d3.line().x((_,j) => x(j+1)).y(pair => pair[i]));
  const finish = animate(svg,t => {
    heights.forEach((pair,j) => pair.forEach((v,i) => {current[j][i] = mix(before[j][i],v,t);}));
    lines.forEach((line,i) => line.attr('d',paths[i](current)));
    points.forEach((p,i) => p.attr('cy',current[slider.value-1][i]));
  });
  const inspect = n => {
    slider.value = n;
    guide.attr('x1',x(n)).attr('x2',x(n));
    const values = data[n-1];
    points.forEach((p,i) => p.attr('cx',x(n)).attr('cy',current[n-1][i]));
    const unit = online ? `Replay ${n}` : `${n} batch${n===1?'':'es'}`;
    el('readout').replaceChildren(element('b',unit),
      element('span',`Rust ${number(values[0])} ms`,'candidate'),
      element('span',`${referenceName(other)} ${number(values[1])} ms`,'reference'));
  };
  slider.oninput = () => {finish(); inspect(+slider.value);};
  svg.on('pointermove click', event => {
    finish();
    const n = Math.max(1, Math.min(count, Math.round(x.invert(d3.pointer(event)[0]))));
    inspect(n);
  });
  inspect(+slider.value);
}
