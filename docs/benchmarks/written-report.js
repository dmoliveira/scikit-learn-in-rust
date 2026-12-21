// The site build renders the Markdown checked by benchatlas_editions.py.
// Keep its long tables out of the initial download and the chart update loop.
const panel = el('report');
const body = el('reportBody');
const status = el('reportStatus');
let edition, request;

export function setReport(d) {
  edition = d;
  request = null;
  body.replaceChildren();
  status.textContent = '';
  el('editionFiles').hidden = !d;
  if (!d) {
    panel.open = false;
    return;
  }
  const version = `v${d.version}`;
  const source = `docs/research/${d.file}.jsonl`;
  const flags = d.version === 1 ? ` --old fdfa4413 --new ${d.candidate}` :
    d.version === 2 ? '' : ` --verify-replay docs/research/${editions[d.version-2].file}.jsonl`;
  el('reportTitle').textContent = `Full benchmark report · ${version}`;
  el('replayNote').textContent = `Rebuild ${version} and export all ${3*d.cases} engine measurements from the repository root. Use a new CSV filename.`;
  el('replayCommand').textContent = `python3 -S benchmarks/benchatlas_report.py ${source}${flags} --csv atlas-${version}.csv > atlas-${version}.md`;
  for (const id of ['markdown','reportFile','reportDownload']) {
    el(id).href = new URL('report.md',el('download').href);
    el(id).download = `benchatlas-${version}.md`;
  }
  el('csvDownload').href = el('csv').href;
  el('csvDownload').download = `benchatlas-${version}.csv`;
  if (panel.open) openReport();
}

async function render(d) {
  status.textContent = 'Loading the written report…';
  const url = new URL(`report-${d.reportSha256}.html`,el('download').href);
  const response = await fetch(url);
  if (!response.ok) throw Error(`HTTP ${response.status}`);
  const doc = new DOMParser().parseFromString(await response.text(),'text/html');
  if (edition !== d) return;
  if (!doc.querySelector('h1') || !doc.querySelector('table')) throw Error('Invalid report');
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
      region.append(node);
      sections.append(region);
    } else sections.append(node);
  }
  body.replaceChildren(contents,sections);
  status.textContent = `Archived v${d.version} · all three engines · ${d.cases} cases. The tables use the original report’s order and clocks.`;
}

export async function openReport(hash) {
  if (!edition) return;
  const current = edition;
  panel.open = true;
  request ??= render(current);
  try {
    await request;
    if (edition === current && hash && location.hash === hash) el(hash.slice(1))?.scrollIntoView();
  } catch (error) {
    if (edition !== current) return;
    request = null;
    status.textContent = `Could not load v${edition.version} (${error.message}). Reopen to retry or download the Markdown.`;
  }
}

panel.ontoggle = () => {
  if (panel.open) openReport();
};
