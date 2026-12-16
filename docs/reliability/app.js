const $ = id => document.getElementById(id);
const sitePath = (path, revision = "main") => {
  if (path.startsWith("docs/reliability/")) {
    return path.slice("docs/reliability/".length).split("/").map(encodeURIComponent).join("/");
  }
  if (path.startsWith("docs/")) {
    return `../${path.slice("docs/".length).split("/").map(encodeURIComponent).join("/")}`;
  }
  return `https://github.com/dmoliveira/scikit-learn-in-rust/blob/${encodeURIComponent(revision)}/${path.split("/").map(encodeURIComponent).join("/")}`;
};
const link = (path, label, revision) => {
  const a = document.createElement("a");
  a.href = sitePath(path, revision);
  if (a.host !== location.host) {
    a.rel = "noreferrer";
  }
  a.textContent = label;
  return a;
};
const text = (tag, value, className) => {
  const node = document.createElement(tag);
  node.textContent = value;
  if (className) node.className = className;
  return node;
};
const number = value => Number(value.toPrecision(6)).toString();

function comparisonTable(title, columns, rows) {
  const table = document.createElement("table");
  table.className = "quality";
  table.append(text("caption", title));
  const head = document.createElement("thead");
  const header = document.createElement("tr");
  for (const label of columns) {
    const th = text("th", label);
    th.scope = "col";
    header.append(th);
  }
  head.append(header);
  table.append(head);
  const body = document.createElement("tbody");
  for (const [name, ...values] of rows) {
    const row = document.createElement("tr");
    const label = text("th", name);
    label.scope = "row";
    row.append(label, ...values.map(value => text("td", value == null ? "Not reported" : number(value))));
    body.append(row);
  }
  table.append(body);
  const region = text("div", "", "table-wrap");
  region.tabIndex = 0;
  region.setAttribute("role", "region");
  region.setAttribute("aria-label", title);
  region.append(table);
  return region;
}

// Fetch the original report only on demand. Never substitute a newer run
// for a stale index entry, even if it used the same fixture.
const reports = new Map();
async function inspectOperation(panel, model, item) {
  if (!reports.has(item.report)) {
    reports.set(item.report, fetch(sitePath(item.report)).then(async response => {
      if (!response.ok) throw Error(`Report unavailable (${response.status}).`);
      const bytes = await response.arrayBuffer();
      const hash = await crypto.subtle.digest("SHA-256", bytes);
      const sha256 = Array.from(new Uint8Array(hash), byte => byte.toString(16).padStart(2,"0")).join("");
      return {sha256, report: JSON.parse(new TextDecoder().decode(bytes))};
    }));
  }
  const {sha256, report} = await reports.get(item.report);
  const record = report.records.find(r => r.models.includes(model) && r.case === item.case &&
    r.operation === item.operation && r.fixture_sha256 === item.fixture_sha256);
  if (sha256 !== item.report_sha256 || (report.format ?? 1) !== item.format ||
      report.revision !== item.revision || report.reference_version !== item.reference_version ||
      !record || record.observed !== item.observed || record.tolerance !== item.tolerance)
    throw Error("Report and index disagree. Reload before interpreting this comparison.");
  const fixture = JSON.parse(record.fixture);
  const outputs = record.rust.map((v, i) => [
    record.outputs?.[i] ?? `#${i+1}`, v, record.reference[i], Math.abs(v - record.reference[i])
  ]);
  const estimator = record.models.at(-1).split(".").at(-1);
  const classes = new Set(fixture.y).size;
  if (item.format === 2) {
    if (record.outputs.length !== outputs.length) throw Error("Unexpected output width.");
  } else if (item.case === "invalid") {
    outputs[0][0] = "Rejected (1 = yes)";
  } else if (["RidgeClassifier","LogisticRegression","RandomForestClassifier"].includes(estimator)) {
    const queries = fixture.query.length;
    const margins = estimator === "RidgeClassifier";
    const width = margins && classes === 2 ? 1 : classes;
    if (classes + queries*(1+width) !== outputs.length) throw Error("Unexpected output width.");
    outputs.forEach((row, i) => {
      if (i < classes) row[0] = `Class ${i+1}`;
      else if (i < classes+queries) row[0] = `Label · query ${i+1-classes}`;
      else {
        const j = i-classes-queries;
        const label = record.reference[width === 1 ? 1 : j%width];
        row[0] = `${margins ? "Margin" : "Probability"} · query ${1+Math.floor(j/width)}, class ${label}`;
      }
    });
  }
  const table = comparisonTable("Recorded outputs in operation order",
    ["Output", "Rust", "Python", "Absolute gap"], outputs);
  for (const [i, tr] of [...table.querySelectorAll("tbody tr")].entries()) {
    if (outputs[i][3] > item.tolerance) tr.className = "outside";
  }
  const input = document.createElement("details");
  input.append(text("summary", "Training and query inputs"),
    text("pre", JSON.stringify(fixture, null, 2)));
  panel.replaceChildren(table, input);
}

function render(row, runs, operations) {
  const card = text("article", "", "card");
  const head = text("div", "", "card-head");
  const identity = document.createElement("div");
  identity.append(text("h3", row.name), text("div", `${row.module} · ${row.implementation === "core" ? "Rust core" : "FerroLearn"}${row.python ? " · Python binding" : ""}`, "path"));
  head.append(identity, text("span", row.status, `badge ${row.status}`));
  card.append(head);
  const scopes = text("div", "", "scopes");
  for (const scope of row.evidence) {
    scopes.append(text("span", scope, scope === "known difference" ? "difference" : ""));
  }
  card.append(scopes);
  const refs = text("div", "", "refs");
  row.source.forEach(path => {
    const label = row.source.length === 1 ? "Source" : path.split("/").at(-1);
    refs.append(link(path, label));
  });
  row.tests.forEach(path => {
    const label = path.startsWith("benchmarks/") ? "Reference test" :
      path.endsWith(".py") ? "Binding test" : "Rust test";
    refs.append(link(path, label));
  });
  if (!refs.childElementCount) refs.append(text("span", "No imported references"));
  card.append(refs);

  for (const item of operations) {
    const details = document.createElement("details");
    const model = `${row.module}.${row.name}`;
    details.dataset.revision = item.revision;
    details.dataset.fixture = item.fixture_sha256;
    details.dataset.model = model;
    const scope = item.case === "pipeline" ? "Pipeline" : `Direct · ${item.case}`;
    details.append(text("summary", `${scope} · ${item.outcome} · ${item.revision.slice(0, 8)} · ${item.operation}`));
    for (const [label, value] of [
      ["Input", item.representation],
      ["Max absolute difference", `${number(item.observed)} (tolerance ${number(item.tolerance)})`],
      ["Reference", `scikit-learn ${item.reference_version}`],
      ["Runtime", item.runtime],
      ["Recorded", `${item.date} at ${item.revision}`],
      ["Fixture SHA-256", item.fixture_sha256],
      ["At this revision", "python benchmarks/operations.py" +
        (item.format === 2 ? ` --fixture ${item.fixture_sha256}` : "")],
    ]) details.append(text("p", `${label}: ${value}`, "detail"));
    if (item.reason) details.append(text("p", item.reason, "detail difference"));
    const panel = text("div", "Loading recorded outputs…", "record");
    const share = text("a", "Link to this result");
    share.href = `?${new URLSearchParams({model, revision:item.revision, fixture:item.fixture_sha256})}`;
    details.append(panel, share, " · ", link(item.report, "Raw report"), " · ",
      link("benchmarks/operations.py", "Runner at this revision", item.revision));
    details.addEventListener("toggle", function show() {
      if (!details.open) return;
      details.removeEventListener("toggle", show);
      inspectOperation(panel, model, item).catch(error => {
        panel.textContent = error.message;
      });
    });
    card.append(details);
  }
  for (const item of row.checks) {
    const details = document.createElement("details");
    const scope = item.scope === "pipeline" ? "Pipeline" : "Archived check";
    details.append(text("summary", `${scope} · ${item.test} · ${item.status} · ${item.date}`));
    for (const [label, value] of [
      ["Source revision", "Not recorded in this log"],
      ["Test", item.test], ["Version", item.version], ["Training rows", String(item.samples)],
      ["Options", item.options], ["Command", item.command],
    ]) details.append(text("p", `${label}: ${value}`, "detail"));
    details.append(link(item.report, "Recorded test output"));
    card.append(details);
  }
  for (const item of row.theorems) {
    const details = document.createElement("details");
    details.append(text("summary", `Lean · ${item.name}`), text("p", item.scope, "detail"),
      link(item.path, "Read the proof"));
    card.append(details);
  }

  for (const item of runs) {
    const details = document.createElement("details");
    const run = [item.case, `${item.train.toLocaleString()} train`, `${item.threads} thread${item.threads === 1 ? "" : "s"}`, item.revision, item.date];
    details.append(text("summary", run.filter(Boolean).join(" · ")), text("p", item.dataset, "detail"));
    details.append(comparisonTable(`Held-out scores · ${item.test.toLocaleString()} rows`,
      ["Metric", "Rust", "scikit-learn", "Baseline"],
      item.scores.map(score => [`${score.name} ${score.higher_is_better ? "↑" : "↓"}`, score.rust, score.python, score.dummy])));
    const timings = [];
    for (const [engine, measurements] of [["Rust", item.rust], ["scikit-learn", item.python]]) {
      for (const phase of ["fit", "inference"]) {
        const m = measurements[phase];
        timings.push([`${engine} ${phase}`, m.median_ms, m.peak_mib, m.extra_mib]);
      }
    }
    details.append(comparisonTable("Time and sampled process memory",
      ["Phase", "Median ms", "Peak MiB", "Extra MiB"], timings));
    details.append(text("p", "Extra memory is the peak above each phase’s starting RSS. Memory was sampled in a separate warm-up.", "detail"));
    const data = [
      [item.output_gap_name, number(item.output_gap)],
      ...(item.prepare_ms == null ? [] : [["Shared preparation", `${number(item.prepare_ms)} ms outside the model clocks`]]),
      ["Workload", `${item.train.toLocaleString()} train / ${item.test.toLocaleString()} test · ${item.features.toLocaleString()} features`],
      ["Sampling", `${item.repeats} repeats · seed ${item.seed} · ${item.threads} thread(s)`],
      ["Job options", [
        item.train_prefix == null ? null : `train_prefix=${item.train_prefix}`,
        item.batch_rows == null ? null : `batch_rows=${item.batch_rows}`,
        item.average == null ? null : `average=${item.average}`,
      ].filter(Boolean).join(", ") || "No extra job options recorded"],
      ["Options", item.options],
      ["Rust runtime", item.system],
      ["Reference runtime", item.reference],
      ["Run at commit", item.revision || "Not recorded"],
      ...(item.fetch ? [["Download", item.fetch]] : []),
      ["Reproduce", item.command],
    ];
    for (const [label, value] of data) {
      const line = text("p", "", "detail");
      line.append(text("strong", `${label}: `), text(value.startsWith("cargo ") ? "code" : "span", value));
      details.append(line);
    }
    const raw = link(item.report, "Raw report JSON");
    raw.className = "detail";
    details.append(raw);
    card.append(details);
  }

  return card;
}

fetch("evidence.json").then(response => {
  if (!response.ok) throw new Error(`Could not load evidence (${response.status})`);
  return response.json();
}).then(data => {
  for (const key of ["inventory_count", "imported_count", "unknown_count",
    "untested_count", "passed_count", "failed_count"]) {
    const id = key === "inventory_count" ? "total" : key.replace("_count", "");
    $(id).textContent = data[key].toLocaleString();
  }
  const modules = [...new Set(data.estimators.map(row => row.module))].sort();
  $("coverage").textContent = `Operation-scoped paths: ${data.direct_count} directly compared · ${data.pipeline_count} tested in a pipeline · ${data.difference_count} with a known difference. These counts overlap. Older checks without a scope are shown separately.`;
  const params = new URLSearchParams(location.search);
  const model = params.get("model");
  if (model && data.estimators.some(row => `${row.module}.${row.name}` === model)) {
    $("search").value = model;
  }
  for (const module of modules) {
    const option = document.createElement("option");
    option.value = module;
    option.textContent = module;
    $("module").append(option);
  }
  const estimators = data.estimators.sort((a, b) => Number(b.imported) - Number(a.imported));
  const update = () => {
    const query = $("search").value.trim().toLowerCase();
    const status = $("status").value;
    const scope = $("scope").value;
    const module = $("module").value;
    const rows = [];
    for (const row of estimators) {
      if ((status && row.status !== status) || (module && row.module !== module)) continue;
      if (scope && !row.evidence.includes(scope)) continue;
      const path = `${row.module}.${row.name}`.toLowerCase();
      const modelMatches = query === model?.toLowerCase() ? path === query : path.includes(query);
      const runs = modelMatches ? row.benchmarks : row.benchmarks.filter(item =>
        `${item.dataset} ${item.case}`.toLowerCase().includes(query));
      const recorded = row.operations || [];
      const operations = modelMatches ? recorded : recorded.filter(item =>
        `${item.operation} ${item.representation} ${item.fixture_sha256} ${item.revision}`.toLowerCase().includes(query));
      if (modelMatches || runs.length || operations.length) rows.push(render(row, runs, operations));
    }
    $("cards").replaceChildren(...rows);
    $("matches").textContent = `${rows.length} of ${data.inventory_count} paths`;
  };
  ["search", "status", "module", "scope"].forEach(id => $(id).addEventListener("input", update));
  update();
  if (params.has("fixture") || params.has("revision")) {
    const result = [...$("cards").querySelectorAll("details[data-fixture]")].find(node =>
      node.dataset.model === model && node.dataset.fixture === params.get("fixture") &&
      node.dataset.revision === params.get("revision"));
    if (result) {
      result.open = true;
      result.querySelector("summary").focus();
    } else {
      $("matches").textContent = "This exact archived result is unavailable. Other records are shown below.";
    }
  }
}).catch(error => {
  $("matches").textContent = error.message;
});
