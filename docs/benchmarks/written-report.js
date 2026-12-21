// The site build renders the Markdown checked by benchatlas_editions.py.
// Keep its long tables out of the initial download and the chart update loop.
const panel = el('report');
const body = el('reportBody');
const status = el('reportStatus');
let source, request;

export function setReport(d,cases,inspect) {
  source = d && {edition:d,cases,inspect};
  request = null;
  body.replaceChildren();
  status.textContent = '';
  el('reportCase').hidden = true;
  el('editionFiles').hidden = !d;
  if (!d) {
    panel.open = false;
    return;
  }
  const version = `v${d.version}`;
  const recording = `docs/research/${d.file}.jsonl`;
  const flags = d.version === 1 ? ` --old fdfa4413 --new ${d.candidate}` :
    d.version === 2 ? '' : ` --verify-replay docs/research/${editions[d.version-2].file}.jsonl`;
  el('reportTitle').textContent = `Full benchmark report · ${version}`;
  el('replayNote').textContent = `Rebuild ${version} and export all ${3*d.cases} engine measurements from the repository root. Use a new CSV filename.`;
  el('replayCommand').textContent = `python3 -S benchmarks/benchatlas_report.py ${recording}${flags} --csv atlas-${version}.csv > atlas-${version}.md`;
  for (const id of ['markdown','reportFile','reportDownload']) {
    el(id).href = new URL('report.md',el('download').href);
    el(id).download = `benchatlas-${version}.md`;
  }
  el('csvDownload').href = el('csv').href;
  el('csvDownload').download = `benchatlas-${version}.csv`;
  if (panel.open) openReport();
}

// Match benchatlas_report.title(), including tags. Tables have different
// orderings and can omit cases or repeat one for each of the three engines.
function title({row}) {
  const trees = ['extra','isolation'].includes(row.model) && `(${row.options.n_estimators} trees)`;
  return [`${row.name} · ${row.estimator}`,row.model === 'calendar' && 'calendar',trees,row.tag].filter(Boolean).join(' ');
}

async function render(current) {
  const {edition:d,cases,inspect} = current;
  status.textContent = 'Loading the written report…';
  const url = new URL(`report-${d.reportSha256}.html`,el('download').href);
  const response = await fetch(url);
  if (!response.ok) throw Error(`HTTP ${response.status}`);
  const doc = new DOMParser().parseFromString(await response.text(),'text/html');
  if (source !== current) return;
  if (!doc.querySelector('h1') || !doc.querySelector('table')) throw Error('Invalid report');
  const byTitle = new Map(cases.map(item => [title(item),item]));
  if (byTitle.size !== cases.length) throw Error('Ambiguous case labels');
  // The report has its own heading hierarchy. Give every section a stable
  // link and a keyboard-scrollable region for wide three-engine tables.
  const contents = element('div', '', 'contents');
  const sections = document.createDocumentFragment();
  let heading;
  for (const node of [...doc.body.children]) {
    if (/^H[123]$/.test(node.tagName)) {
      const level = +node.tagName[1];
      heading = element(`h${level+1}`,node.textContent);
      sections.append(heading);
      if (level === 1) continue;
      heading.id = 'report-' + node.textContent.toLowerCase().replace(/[^a-z0-9]+/g,'-').replace(/-$/,'');
      const link = element('a',node.textContent);
      link.href = `#${heading.id}`;
      if (level === 2) contents.append(link);
      const anchor = element('a',' #');
      anchor.href = link.href;
      anchor.setAttribute('aria-label',`Link to ${node.textContent}`);
      heading.append(anchor);
    } else if (node.matches('table')) {
      const region = element('div','','table-wrap');
      region.tabIndex = 0;
      region.setAttribute('role','region');
      region.setAttribute('aria-label',heading.textContent);
      for (const cell of node.querySelectorAll('td')) {
        const item = byTitle.get(cell.textContent);
        if (!item) continue;
        const button = element('button',cell.textContent);
        button.dataset.case = item.id;
        button.toggleAttribute('data-active',item.id === el('variant').value);
        button.onclick = () => inspect(item);
        cell.replaceChildren(button);
      }
      if (node.querySelector('thead')?.textContent.includes('Train / query')) {
        region.id = 'report-case';
        el('reportCase').hidden = false;
      }
      region.append(node);
      sections.append(region);
    } else sections.append(node);
  }
  body.replaceChildren(contents,sections);
  status.textContent = `Archived v${d.version} · all three engines · ${d.cases} cases. Select a case name to inspect its measurements.`;
}

export async function openReport(hash) {
  if (!source) return;
  const current = source;
  panel.open = true;
  request ??= render(current);
  try {
    await request;
    if (source !== current || !hash || location.hash !== hash) return;
    const target = el(hash.slice(1));
    if (hash === '#report-case') {
      const selected = target?.querySelector('[data-active]');
      selected?.focus({preventScroll:true});
      selected?.scrollIntoView({block:'center'});
    } else target?.scrollIntoView();
  } catch (error) {
    if (source !== current) return;
    request = null;
    status.textContent = `Could not load v${current.edition.version} (${error.message}). Reopen to retry or download the Markdown.`;
    if (hash) panel.scrollIntoView();
  }
}

panel.ontoggle = () => {
  if (panel.open) openReport();
};
