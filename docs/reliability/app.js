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

function comparisonTable(title, columns, rows, format = number) {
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
    row.append(label, ...values.map(value => text("td", value == null ? "Not reported" : format(value))));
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
class ReportError extends Error {}
async function readReport(item) {
  const response = await fetch(sitePath(item.report), {cache: "no-cache"});
  if (!response.ok) throw Error(`Report unavailable (${response.status}).`);
  const bytes = await response.arrayBuffer();
  const hash = await crypto.subtle.digest("SHA-256", bytes);
  const sha256 = Array.from(new Uint8Array(hash), byte => byte.toString(16).padStart(2,"0")).join("");
  if (sha256 !== item.report_sha256) throw Error("Report SHA-256 differs from the index.");
  return JSON.parse(new TextDecoder().decode(bytes));
}

function verifiedReport(item) {
  // Share a pending request across cards, but never cache a failed read.
  const key = `${item.report_sha256}:${item.report}`;
  if (!reports.has(key)) {
    reports.set(key, readReport(item).catch(error => {
      reports.delete(key);
      throw new ReportError(error.message);
    }));
  }
  return reports.get(key);
}

async function showReport(panel, load, prefix = "") {
  try {
    await load();
  } catch (error) {
    const status = text("div", prefix + error.message);
    status.setAttribute("role", "status");
    panel.replaceChildren(status);
    if (!(error instanceof ReportError)) return;
    const retry = text("button", "Retry report");
    retry.type = "button";
    retry.addEventListener("click", () => {
      panel.tabIndex = -1;
      panel.focus({preventScroll: true});
      status.textContent = "Checking report…";
      showReport(panel, load, prefix);
    }, {once: true});
    status.append(" ", retry);
  }
}

// Only the named result inherits the link's intervention. A query number
// is local to one experiment, even when two cards share a fixture.
const params = new URLSearchParams(location.search);
const settingKeys = ["weight", "query", "trace", "counts", "training", "alpha", "flags", "reading",
  "blank", "layout", "batch", "step", "tol", "route", "storage", "zero", "nu", "epsilon"];
const hasSettings = settingKeys.some(key => params.has(key));
const uniqueResult = ["model", "revision", "fixture"].every(key => params.getAll(key).length === 1);
function checkSettings(pin, required, name) {
  if (pin && settingKeys.some(key => pin.getAll(key).length !== (required.includes(key) ? 1 : 0)))
    throw Error(`The requested ${name} is unavailable.`);
}

async function inspectVotes(panel, item, model, pin) {
  checkSettings(pin, ["trace", "counts", "query"], "vote experiment");
  const replay = item.forest_replay;
  const report = await verifiedReport(replay);
  if (report.fixture_sha256 !== item.fixture_sha256 || report.sklearn !== item.reference_version)
    throw Error("These trees belong to another fixture or reference.");
  const comparisons = new Map([
    ["own", ["Original draws", 0, 3]],
    ["sklearn", ["Both use Python draws", 1, 3]],
    ["rust", ["Both use Rust draws", 0, 2]]
  ]);
  const counts = document.createElement("select");
  const query = document.createElement("select");
  for (const [id, [title]] of comparisons) counts.add(new Option(title, id));
  report.fixture.query.forEach((x, i) => query.add(new Option(`[${x.join(", ")}]`, String(i+1))));
  if (pin) {
    counts.value = pin.get("counts");
    query.value = pin.get("query");
    if (pin.get("trace") !== replay.revision || !counts.value || !query.value)
      throw Error("The requested vote experiment is unavailable.");
  }
  const controls = text("div", "", "vote-controls");
  for (const [label, input] of [["Query", query], ["Training row counts", counts]]) {
    const field = text("label", label);
    field.append(input);
    controls.append(field);
  }
  const summary = text("p", "");
  summary.setAttribute("role", "status");
  const rows = text("div", "");
  const share = text("a", "Link to these votes");
  function update() {
    const q = Number(query.value) - 1;
    const [, a, b] = comparisons.get(counts.value);
    const pairs = report.trees.map(({index, votes}) =>
      [`Tree ${index}`, report.classes[votes[a][q]], report.classes[votes[b][q]]]);
    const n = pairs.length;
    const different = pairs.filter(([, x, y]) => x !== y).length;
    const [rust, python] = [a, b].map(i => report.positive_votes[i][q]);
    summary.textContent = `Class ${report.positive}: Rust ${rust}/${n}, Python ${python}/${n}. ` +
      `Different votes: ${different} of ${n}. ` +
      (rust === python && different ? "The differences cancel in the average." : "");
    const table = comparisonTable("Predicted class in each pure leaf",
      ["Tree ID", "Rust", "Python"], pairs);
    table.querySelectorAll("tbody tr").forEach((tr, i) => {
      if (pairs[i][1] !== pairs[i][2]) tr.className = "changed-vote";
    });
    rows.replaceChildren(table);
    share.href = `?${new URLSearchParams({model, revision:item.revision, fixture:item.fixture_sha256,
      trace:replay.revision, counts:counts.value, query:query.value})}`;
  }
  counts.addEventListener("change", update);
  query.addEventListener("change", update);
  update();
  const trace = document.createElement("details");
  trace.open = !!pin;
  trace.append(text("summary", "Which trees voted differently?"),
    text("p", `Separate replay at ${replay.revision}. Each leaf here predicts one class with ` +
      "certainty. Keep each splitter’s seed and change only the bootstrap counts. " +
      "Only the original draws reproduce the two fitted forests.", "detail"),
    controls, summary, rows, share, " · ", link(replay.report, "Raw tree records"), " · ",
    link("benchmarks/tests/forest_reference/classification.rs", "Replay code", replay.revision),
    text("pre", "SKLEARN_FOREST_VOTES_REPORT=target/votes.json cargo xtask reference forest_reference"));
  panel.replaceChildren(trace);
}

function outputTable(outputs, tolerance, format) {
  const table = comparisonTable("Recorded outputs in operation order",
    ["Output", "Rust", "Python", "Absolute gap"], outputs, format);
  for (const [i, tr] of [...table.querySelectorAll("tbody tr")].entries()) {
    if (outputs[i][3] > tolerance) tr.className = "outside";
  }
  return table;
}

function inspectWeights(model, item, fixture, outputs, pin) {
  checkSettings(pin, ["weight", "query"], "weight or query");
  const weights = fixture.last_row_weights;
  const size = 3 + fixture.query.length * 4;
  if (outputs.length !== size * weights.length || !weights.includes("0"))
    throw Error("Unexpected weight path.");
  const panel = text("div", "", "votes weights");
  const controls = text("div", "", "vote-controls");
  const weight = document.createElement("select"), query = document.createElement("select");
  for (const w of weights) weight.add(new Option(w === "drop" ? "Drop row" : w, w));
  fixture.query.forEach((x, i) => query.add(new Option(`${i+1}: [${x.join(", ")}]`, String(i+1))));
  weight.value = pin ? pin.get("weight") : "0";
  query.value = pin ? pin.get("query") : "4";
  if (!weight.value || !query.value) throw Error("The requested weight or query is unavailable.");
  for (const [label, input] of [["Last row weight", weight], ["Query", query]]) {
    const field = text("label", label);
    field.append(input);
    controls.append(field);
  }
  const status = text("p", "");
  status.setAttribute("role", "status");
  const scores = text("div", ""), values = document.createElement("details");
  const raw = text("div", "");
  values.append(text("summary", "All outputs for this fit"), raw);
  const share = text("a", "Link to this weight and query");
  function draw() {
    const q = Number(query.value) - 1, base = weights.indexOf("0") * size;
    const start = weight.selectedIndex * size, label = 3 + q;
    const offset = 3 + fixture.query.length + 3*q;
    const [before, rust, python] = [outputs[base+label][1], ...outputs[start+label].slice(1,3)];
    status.textContent = `Masked prediction: ${before}. Selected fit: Rust ${rust}, Python ${python}. ` +
      (rust === python && before !== rust ? "Both changed their answer." : "");
    const margins = [0,1,2].map(i => [`Class ${outputs[start+i][1]}`, outputs[base+offset+i][1],
      outputs[start+offset+i][1], outputs[start+offset+i][2]]);
    scores.replaceChildren(comparisonTable("Largest signed margin wins. These are not probabilities.",
      ["Class", "Rust at 0", "Rust", "Python"], margins));
    raw.replaceChildren(outputTable(outputs.slice(start, start + size), item.tolerance));
    share.href = `?${new URLSearchParams({model, revision:item.revision, fixture:item.fixture_sha256,
      weight:weight.value, query:query.value})}`;
  }
  query.onchange = weight.onchange = draw;
  draw();
  panel.append(text("strong", "How small is a negligible weight?"),
    text("p", `The last row [${fixture.x.at(-1).join(", ")}] has class ${fixture.y.at(-1)}. ` +
      "Try 0.000010 and 0.000011 on query 4. Which margin wins? These are eight recorded refits."),
    controls, status, scores, values, share, " · ",
    link("benchmarks/ridge_weights.py", "Exact calculation", item.revision),
    text("pre", "python benchmarks/ridge_weights.py"));
  return panel;
}

function inspectReadings(model, item, fixture, outputs, pin) {
  checkSettings(pin, ["flags", "reading"], "reading or flag setting");
  const panel = text("div", "", "votes readings");
  const controls = text("div", "", "vote-controls");
  const flags = document.createElement("select"), reading = document.createElement("select");
  flags.add(new Option("No flags", "off"));
  flags.add(new Option("Append flags", "on"));
  reading.add(new Option("Implicit zero", "absent"));
  reading.add(new Option("Stored zero", "zero"));
  reading.add(new Option("Stored NaN", "missing"));
  flags.value = pin ? pin.get("flags") : "off";
  reading.value = pin ? pin.get("reading") : "absent";
  if (!flags.value || !reading.value) throw Error("The requested reading or flag setting is unavailable.");
  for (const [label, input] of [["Training fit", flags], ["Last reading (x3)", reading]]) {
    const field = text("label", label);
    field.append(input);
    controls.append(field);
  }
  const status = text("p", ""), result = text("div", "");
  status.setAttribute("role", "status");
  const raw = document.createElement("details");
  raw.append(text("summary", "All six recorded decisions at full precision"),
    outputTable(outputs, item.tolerance, String));
  const share = text("a", "Link to this fit and reading");
  function draw() {
    const prefix = `Flags ${flags.value} · query ${reading.selectedIndex + 1} · `;
    const rows = outputs.filter(([key]) => key.startsWith(prefix))
      .map(([key, ...rest]) => [key.slice(prefix.length), ...rest]);
    const [, rust, python] = rows.find(([key]) => key === "Label");
    const flag = rows.find(([key]) => key === "Flag x3");
    const [first, second] = fixture.query[reading.selectedIndex];
    const fill = rows.find(([key]) => key === "Filled x3")[1];
    status.textContent = `After filling: [${first}, ${second}, ${fill}]. ${flag ? `Last flag: ${flag[1]}.` : "No flags."} ` +
      `Predicted label: Rust ${rust}, Python ${python}.`;
    result.replaceChildren(outputTable(rows, item.tolerance));
    share.href = `?${new URLSearchParams({model, revision:item.revision, fixture:item.fixture_sha256,
      flags:flags.value, reading:reading.value})}`;
  }
  flags.onchange = reading.onchange = draw;
  draw();
  panel.append(text("strong", "Can a zero change the prediction?"),
    text("p", "The last sensor’s training median is zero. Switch from a stored zero to a gap. " +
      "Does the answer change? Try each of the two recorded fits on the same three queries."),
    controls, status, result,
    text("p", "Input slots count stored entries in the query. Column x2 had no training values, " +
      "so only x0, x1 and x3 remain. A positive ridge margin selects 99; otherwise 7."),
    raw, share, " · ", link("benchmarks/sparse_readings.py", "Exact calculation", item.revision),
    text("pre", "python benchmarks/sparse_readings.py"));
  return panel;
}

// The support experiments change only the row order or layout and, when
// recorded, the inspected parameter. A layout swap keeps the same model,
// revision, order and candidate, even on a pipeline or search card.
function supportPanel(model, item, fixture, outputs, pin, report, view) {
  const grid = item.case === "pipeline", key = fixture.layouts ? "layout" : "zero";
  const {problem, parameter, symbol, initial} = view;
  const choices = fixture[parameter];
  checkSettings(pin, choices ? [key, parameter] : [key], problem);
  const panel = text("div", "", `votes ${view.id}`);
  const controls = text("div", "", "vote-controls");
  function select(title, name, choices, initial) {
    const field = text("label", title), input = document.createElement("select");
    for (const value of choices) input.add(new Option(value, value));
    input.value = pin ? pin.get(name) : initial;
    if (!input.value) throw Error(`The requested ${problem} is unavailable.`);
    input.onchange = draw;
    field.append(input);
    controls.append(field);
    return input;
  }
  const mode = fixture.layouts ? select("Input", key, fixture.layouts, "CSR")
    : select("Zero-weight row", key, Object.keys(fixture.orders), "first");
  const choice = choices && select(`Inspect ${symbol}`, parameter, choices, initial);
  const status = text("p", ""), result = text("div", ""), why = text("p", "");
  status.setAttribute("role", "status");
  const raw = document.createElement("details");
  raw.append(text("summary", "All recorded outputs at full precision"), outputTable(outputs, item.tolerance, String));
  const share = text("a", "Link to this setting");
  const other = grid && report.records.find(r => r.operation === item.operation &&
    r.models.includes(model) && r.fixture_sha256 !== item.fixture_sha256);
  const swap = text("a", fixture.kernel === "linear" ? "Use the precomputed matrix" : "Use the CSR rows");
  const rows = new Map(outputs.map(row => [row[0], row.slice(1)]));
  function draw() {
    const row = name => [name, ...rows.get(`${mode.value} · ${name}`)];
    const settings = {[key]: mode.value};
    if (choice) settings[parameter] = choice.value;
    const selected = view.rows(row, mode.value, choice?.value, status, why);
    result.replaceChildren(outputTable(selected, item.tolerance, String));
    const href = fixture => `?${new URLSearchParams({model, revision:item.revision, fixture, ...settings})}`;
    share.href = href(item.fixture_sha256);
    if (other) swap.href = href(other.fixture_sha256);
  }
  draw();
  panel.append(text("strong", view.title), text("p", view.intro), controls, status, result, why, raw, share);
  if (other) panel.append(" · ", swap);
  panel.append(" · ", link(view.source, view.action, item.revision));
  return panel;
}

function inspectSupports(model, item, fixture, outputs, pin, report) {
  const grid = item.case === "pipeline", capped = item.case === "ordinary";
  function rows(row, mode, nu, status, why) {
    if (grid) {
      const candidate = name => row(`ν ${nu} · ${name}`);
      const label = candidate("Label at 2"), winner = row("Selected ν");
      status.textContent = `ν ${nu} at 2: Rust ${label[1]}, Python ${label[2]}. ` +
        `Selected ν: Rust ${winner[1]}, Python ${winner[2]}.`;
      why.textContent = "Both pipelines use scikit-learn’s grid. Only the detector receives weights. " +
        "The first best ν wins. The refit includes both test rows, so its labels do not measure validation accuracy.";
      return [candidate("Offset"), candidate("Decision at 2"), label, candidate("Label at 3"),
        ...fixture.nu.map(v => row(`ν ${v} · Accuracy`)), winner, row("Best score"),
        row("Refit · Offset"), row("Refit · Label at 2"), row("Refit · Label at 3")];
    }
    const x = capped ? 1.5 : 2;
    const decision = row(`Decision at ${x}`), label = row(`Label at ${x}`);
    status.textContent = `Decision at ${x}: Rust ${decision[1]}, Python ${decision[2]}. ` +
      `Label: Rust ${label[1]}, Python ${label[2]}.`;
    if (capped) {
      why.textContent = "The two capped supports score 1 and 0. The unused rows score 3 and 2. " +
        "The midpoint of the feasible interval [1, 2] is 1.5. A zero decision counts as an outlier.";
    } else {
      const values = fixture.orders[mode].map(i => x * fixture.x[i][0]);
      const sum = i => `${row("Dual 1")[i]} × ${values[row("Support 1")[i]]} + ` +
        `${row("Dual 2")[i]} × ${values[row("Support 2")[i]]} − ${row("Offset")[i]} = ${decision[i]}`;
      why.textContent = `Kernel row for 2: [${values.join(", ")}]. Read zero-based columns. ` +
        `Rust: ${sum(1)}. Python: ${sum(2)}. Only a positive decision counts as an inlier.`;
    }
    return [...["Support 1", "Dual 1", "Support 2", "Dual 2", "Offset", `Score at ${x}`].map(row), decision, label];
  }
  return supportPanel(model, item, fixture, outputs, pin, report, {
    id: "support-columns", problem: "one-class layout, row position or ν",
    parameter: "nu", symbol: "ν", initial: "0.5", rows,
    title: grid ? "Can moving an unused row change the winning ν?"
      : capped ? "Where is the boundary when both supports are capped?" : "Which columns set the score?",
    intro: grid ? `${item.representation}. Hold out 2 and 3 with labels −1 and +1. ` +
      "Inspect a four-row fit, then compare the six-row refits."
      : capped ? "Fit 3, 1, 2, 0 with unit weights. Does 1.5 count as an inlier?"
      : "Give 0, 4, 1, 2 weights 0, 1, 0.5, 1.5. Move the unused 0 to the end. What happens to the label at 2?",
    source: "benchmarks/support_columns.py", action: "Check the expansion"
  });
}

function inspectTube(model, item, fixture, outputs, pin, report) {
  const grid = item.case === "pipeline", line = item.case === "ordinary";
  const learned = "nu" in fixture || fixture.options?.nu !== undefined;
  const parameter = learned ? "nu" : "epsilon", symbol = learned ? "ν" : "ε";
  const measures = read => learned ? ["Half-width", "Mass per side", "Cancelled per side"].map(read) : [];
  function rows(row, mode, value, status, why) {
    const fit = value ? name => row(`${symbol} ${value} · ${name}`) : row;
    const count = fit("Supports"), bias = fit("Intercept"), right = fit("Prediction at 2");
    if (grid) {
      const winner = row(`Selected ${symbol}`), final = row("Refit · Prediction at 2");
      status.textContent = `${item.representation}, unused row ${mode}. ` +
        `At ${symbol} ${value}, validation prediction at 2: Rust ${right[1]}, Python ${right[2]}. ` +
        `Selected ${symbol}: Rust ${winner[1]}, Python ${winner[2]}. ` +
        `Refit at 2: Rust ${final[1]}, Python ${final[2]}.`;
      why.textContent = fixture.kernel === "linear"
        ? "The CSR fits store the support rows. Their positions in the original table do not affect prediction."
        : mode === "fourth" ? "The unused row comes last in the fold. In the refit it precedes both new rows. " +
          "Python reads columns 3 and 4 for those supports instead of 4 and 5. The slope changes from 1 to 1.5."
        : mode === "first" ? "Dropping the first row shifts the Python column lookup during validation. " +
          (learned ? "All five Python scores are negative. At ν = 1, both predictions are 1 and R² is −¼, the best of the five."
            : "Only the constant model scores above the three negative R² values. Its refit has no supports.")
        : "The unused row follows every support. The column numbers agree in both fits.";
      return [count, bias, ...measures(fit), fit("Prediction at -2"), right,
        ...fixture[parameter].map(v => row(`${symbol} ${v} · R²`)),
        winner, row("Best score"), row("Refit · Supports"), row("Refit · Intercept"),
        ...measures(name => row(`Refit · ${name}`)),
        row("Refit · Prediction at -2"), final];
    }
    const supports = Array.from({length: count[1]}, (_, j) => j + 1);
    if (line && learned) {
      const width = fit("Half-width");
      status.textContent = `${mode}, ν ${value}. Half-width: Rust ${width[1]}, Python ${width[2]}.`;
      why.textContent = value === "1"
        ? "Each side holds ⅞. At x = 1, ⅛ on the negative side cancels ⅛ on the positive side. The edges meet."
        : "Each side holds 7/16. The line touches opposite edges at 0 and 1. Its intercept and half-width are both 21/32.";
    } else if (line) {
      status.textContent = `${mode}, ε ${value}. Supports: Rust ${count[1]}, Python ${count[2]}.`;
      why.textContent = count[1] === 0
        ? "The constant 1 misses each endpoint by exactly 3. There is no penalty and the slope is zero."
        : "At −1 and 2 the line touches opposite sides of the tube. Its slope is (3.9 + 1.9) / 3.";
    } else {
      status.textContent = `Unused row ${mode}. Prediction at 2: Rust ${right[1]}, Python ${right[2]}.`;
      const values = fixture.orders[mode].map(i => 2 * fixture.x[i][0]);
      const sum = i => supports.map(j => `${fit(`Dual ${j}`)[i]} × (${values[fit(`Support ${j}`)[i]]})`)
        .concat(bias[i]).join(" + ");
      why.textContent = `Kernel row for 2: [${values.join(", ")}]. Use zero-based columns, then add the intercept. ` +
        `Rust: ${sum(1)} = ${right[1]}. Python: ${sum(2)} = ${right[2]}.`;
    }
    return [count, bias, ...measures(fit), ...supports.flatMap(j => [fit(`Support ${j}`), fit(`Dual ${j}`)]),
      ...fixture.query.map(([x]) => fit(`Prediction at ${x}`))];
  }
  const intro = grid ? `${item.representation}. Hold out −2 and 2 with targets −2 and 2. ` +
    `Only the regression step receives weights. Inspect one ${symbol}, compare all R² scores, ` +
    "then check the winner on all six rows. Try the unused row fourth."
    : line ? learned ? "Fit y = 2x at −1, 0, 1, 2 with weights ¼, ½, 1, 0. Raise ν from ½ to 1."
      : "Fit y = 2x at −1, 0, 1, 2. Widen the error allowance ε from 0.1 to 3."
    : `Fit y = 2x at 2, −1, 0, 1 with weights 0, ¼, ½, 1 and ${learned ? "ν = ½" : "ε = ¼"}. ` +
      "Move the unused 2 to the end.";
  return supportPanel(model, item, fixture, outputs, pin, report, {
    id: learned ? "nu-svr-tube" : "svr-tube",
    problem: `${learned ? "NuSVR" : "SVR"} layout, row position or ${symbol}`,
    parameter, symbol, initial: learned ? (grid ? "0.75" : "0.5") : (grid ? "0.25" : "0.1"), rows,
    title: grid ? "Same validation scores, same refit?"
      : line && learned ? "Can the two sides share a support?"
      : line ? "Can a constant fit all four targets?" : "Which columns give the signed prediction?",
    intro: learned ? intro + " Rust reports the half-width. The Python reference width is derived from " +
      "the fitted supports. Both mass columns are calculated from ν, weights and signed coefficients." : intro,
    source: "benchmarks/epsilon_tube.py", action: "Check the optimal fit"
  });
}

function inspectSlopes(model, item, fixture, outputs, pin, report) {
  checkSettings(pin, ["layout", "alpha"], "Ridge layout or penalty");
  const panel = text("div", "", "votes ridge-slopes");
  const controls = text("div", "", "vote-controls");
  const layout = document.createElement("select"), alpha = document.createElement("select");
  for (const mode of fixture.layouts) layout.add(new Option(mode, mode));
  for (const value of fixture.options.alphas) alpha.add(new Option(value, value));
  layout.value = pin ? pin.get("layout") : "CSR";
  alpha.value = pin ? pin.get("alpha") : "1";
  if (!layout.value || !alpha.value) throw Error("The requested Ridge layout or penalty is unavailable.");
  for (const [title, input] of [["Input", layout], ["Inspect α", alpha]]) {
    const field = text("label", title);
    field.append(input);
    controls.append(field);
  }
  const status = text("p", ""), result = text("div", ""), raw = document.createElement("details");
  status.setAttribute("role", "status");
  raw.append(text("summary", "Both layouts, scores and refits at full precision"),
    outputTable(outputs, item.tolerance, String));
  const tied = fixture.weights[4] === 1;
  const other = report.records.find(r => r.models.includes(model) && r.operation === item.operation &&
    r.case === (tied ? "ordinary" : "difficult"));
  const before = "fc56490e75005066e199e13e0a3a52142ad15312";
  const after = "f128103954fcf58061c718e7f035d56b39796881";
  const share = text("a", "Link to this layout and penalty");
  const weight = text("a", `Try weight ${tied ? 2 : 1} on row five`);
  const revision = text("a", item.revision === before ? "Same input after the fix" : "Same input before the fix");
  const rows = new Map(outputs.map(row => [row[0], row.slice(1)]));
  function draw() {
    const row = key => [key, ...rows.get(`${layout.value} · ${key}`)];
    const line = key => row(`α ${alpha.value} · ${key}`);
    const label = line("Label at 1"), winner = row("Selected α");
    status.textContent = `${layout.value}, α ${alpha.value} at +1: Rust ${label[1]}, Python ${label[2]}. ` +
      `Selected α: Rust ${winner[1]}, Python ${winner[2]}.`;
    result.replaceChildren(outputTable([
      line("Slope 3"), line("Slope 41"), label, line("Label at -1"),
      ...fixture.options.alphas.map(a => row(`α ${a} · Accuracy`)), winner,
      row("Refit · Label at 1"), row("Refit · Label at -1")
    ], item.tolerance, String));
    const href = (revision, fixture) => `?${new URLSearchParams({model, revision, fixture,
      layout:layout.value, alpha:alpha.value})}`;
    share.href = href(item.revision, item.fixture_sha256);
    if (other) weight.href = href(item.revision, other.fixture_sha256);
    revision.href = href(item.revision === before ? after : before, item.fixture_sha256);
  }
  layout.onchange = alpha.onchange = draw;
  draw();
  panel.append(text("strong", "Same final labels, same penalty?"),
    text("p", `Row five has weight ${fixture.weights[4]}. The first five rows give slopes ` +
      (tied ? "[1, 1, −3] / (7 + α)" : "[3, −1, −5] / (11 + α)") +
      " for classes 3, 41 and 97. Who wins at +1? Equal margins favor the smaller label."),
    controls, status, result,
    text("p", "The five-row RidgeClassifier fits explain the two validation scores. " +
      "RidgeClassifierCV keeps the first best penalty and refits on all seven rows. " +
      "Inspecting a penalty leaves that choice in place."), raw, share);
  if (other) panel.append(" · ", weight);
  if ([before, after].includes(item.revision)) panel.append(" · ", revision);
  panel.append(" · ", link("benchmarks/ridge_slopes.py", "Check the fractions", item.revision));
  return panel;
}

function inspectSearch(model, item, fixture, outputs, pin) {
  const sparse = !!fixture.storage;
  const key = sparse ? "storage" : "route";
  checkSettings(pin, [key], "search setting");
  const panel = text("div", "", "votes search-replay");
  const controls = text("div", "", "vote-controls");
  const label = text("label", sparse ? "Type of each reading" : "Weight destination");
  const mode = document.createElement("select");
  for (const value of fixture.storage ?? fixture.routes) mode.add(new Option(value, value));
  if (pin) mode.value = pin.get(key);
  if (!mode.value) throw Error("The requested search setting is unavailable.");
  label.append(mode);
  controls.append(label);
  const status = text("p", ""), result = text("div", "");
  status.setAttribute("role", "status");
  const raw = document.createElement("details");
  raw.append(text("summary", "Both settings, folds and ranks at full precision"),
    outputTable(outputs, item.tolerance, String));
  const share = text("a", "Link to this search setting");
  const rows = new Map(outputs.map(row => [row[0], row.slice(1)]));
  function draw() {
    const row = name => [name, ...rows.get(`${mode.value} · ${name}`)];
    const means = fixture.order.map(value => row(`${sparse ? "α" : "Constant"} ${value} · Mean`));
    const winner = row(sparse ? "Selected α" : "Selected constant");
    const best = row("Best score");
    const refit = sparse ? fixture.query.map(([x]) => row(`Reading ${x} · Label`))
      : ["Prior 0", "Prior 1", "Later score"].map(row);
    const why = sparse
      ? mode.value === "uint8" ? "Last sum: 300 in the Rust binding, 44 in Python." : "Last sum: 300 in both."
      : mode.value === "sample_weight" ? "The one gets five votes." : "The one gets one vote.";
    status.textContent = `${why} ${winner[0]}: Rust ${winner[1]}, Python ${winner[2]}.`;
    result.replaceChildren(outputTable([...means, winner, best, ...refit], item.tolerance));
    share.href = `?${new URLSearchParams({model, revision:item.revision, fixture:item.fixture_sha256,
      [key]:mode.value})}`;
  }
  mode.onchange = draw;
  draw();
  panel.append(text("strong", sparse ? "Is the higher score trustworthy?" : "Can a fit weight change a test vote?"),
    text("p", sparse
      ? "Two values of 150 share one sparse position. Predict the winning penalty before changing their type."
      : "Each test fold contains 0, 0, 1 with weights 1, 1, 5. Which constant wins if only the pipeline step receives weights?"),
    controls, status, result,
    text("p", sparse
      ? "The reference combines duplicate bytes before widening: 300 wraps to 44. Adding in a wider type lowers the best accuracy from 3/4 to 1/3 and reverses all three labels."
      : "Training uses the weights either way. The step keeps them out of validation. The later score counts each row once."),
    text("p", `Recorded searches in candidate order. Both use ${fixture.estimator} from scikit-learn.`),
    raw, share, " · ", link("benchmarks/search_weights.py", "Check the calculation", item.revision));
  return panel;
}

function inspectMargins(model, item, fixture, outputs, pin) {
  checkSettings(pin, ["tol", "query"], "tolerance or query");
  const panel = text("div", "", "votes margins");
  const controls = text("div", "", "vote-controls");
  const tol = document.createElement("select"), query = document.createElement("select");
  for (const key of fixture.tolerances) tol.add(new Option(key, key));
  fixture.query.forEach(([hue, tone], i) => query.add(new Option(`${i+1}: ${hue} / ${tone}`, String(i+1))));
  tol.value = pin ? pin.get("tol") : "1e-9";
  query.value = pin ? pin.get("query") : "5";
  if (!tol.value || !query.value) throw Error("The requested tolerance or query is unavailable.");
  for (const [name, input] of [["Solver tolerance", tol], ["Query: hue / tone", query]]) {
    const label = text("label", name);
    label.append(input);
    controls.append(label);
  }
  const status = text("p", ""), result = text("div", ""), raw = document.createElement("details");
  status.setAttribute("role", "status");
  const share = text("a", "Link to this tolerance and query");
  function draw() {
    const prefix = `tol ${tol.value} · `;
    const fit = outputs.filter(([key]) => key.startsWith(prefix));
    const rows = new Map(fit.map(([key, a, b]) => [key.slice(prefix.length), [a, b]]));
    const levels = fixture.query[query.selectedIndex], hue = levels[0];
    const exact = hue === "sky" ? 1 : hue === "ash" ? -1 : 0;
    const terms = [["Bias", 0, ...rows.get("Bias")]];
    for (const [i, level] of levels.entries()) {
      if (!fixture.encoder.categories[i].includes(level)) continue;
      const column = `${i === 0 ? "hue" : "tone"}_${level}`;
      terms.push([column, i === 0 ? exact : 0, ...rows.get(column)]);
    }
    const label = positive => positive ? "sky" : "ash";
    const [rust, python] = rows.get(`Predict sky · query ${query.value}`).map(label);
    terms.push(["Margin", exact, ...rows.get(`Margin · query ${query.value}`)],
      ["Label", label(exact > 0), rust, python]);
    status.textContent = `Exact optimum: ${label(exact > 0)}. Rust: ${rust}. Python: ${python}.`;
    const table = comparisonTable("Bias plus active columns. Only a positive margin selects sky.",
      ["Term", "Optimum", "Rust", "Python"], terms, v => typeof v === "number" ? number(v) : v);
    if (rust !== python) table.querySelector("tbody tr:last-child").className = "changed-vote";
    result.replaceChildren(table);
    raw.replaceChildren(text("summary", `All recorded outputs at tol = ${tol.value}`),
      outputTable(fit, Number(tol.value), String));
    share.href = `?${new URLSearchParams({model, revision:item.revision, fixture:item.fixture_sha256,
      tol:tol.value, query:query.value})}`;
  }
  tol.onchange = query.onchange = draw;
  draw();
  panel.append(text("strong", "Same fold scores, same label?"),
    text("p", "All three penalties scored 82%, 88% and 86% on the three folds. Both searches picked the first, C = 0.025. Try tightening the tolerance on queries 2 and 5."),
    controls, status, result,
    text("p", "At the exact minimum only hue_sky and hue_ash have nonzero weights. An unknown level activates no column. The declared level “missing” activates a column that was never trained. Either can leave the decision to a tiny fitted margin."),
    raw, share, " · ", link("benchmarks/linear_margins.py", "Replay and exact check", item.revision));
  return panel;
}

function inspectRestart(model, item, fixture, outputs, pin) {
  const classifier = model === "neural_network.MLPClassifier";
  const validation = fixture.options.early_stopping;
  const adam = fixture.options.solver === "adam";
  checkSettings(pin, classifier ? ["step", "query"] : ["step"], "MLP step or query");
  const panel = text("div", "", "votes restart");
  const controls = text("div", "", "vote-controls");
  const step = document.createElement("select"), query = document.createElement("select");
  step.add(new Option("Saved fit", "saved"));
  for (const call of fixture.calls)
    step.add(new Option(call === "fit" ? "Warm fit" : "partial_fit", call));
  fixture.query.forEach(([x], i) => query.add(new Option(`x = ${x}`, String(i+1))));
  step.value = pin ? pin.get("step") : fixture.calls[0];
  if (classifier) query.value = pin ? pin.get("query") : (adam ? "3" : "1");
  if (!step.value || !query.value) throw Error("The requested MLP step or query is unavailable.");
  for (const [name, input] of [["Training step", step], ["Query", query]]) {
    if (!classifier && input === query) continue;
    const label = text("label", name);
    label.append(input);
    controls.append(label);
  }
  const status = text("p", ""), result = text("div", "");
  status.setAttribute("role", "status");
  const raw = document.createElement("details");
  raw.append(text("summary", "All recorded steps at full precision"),
    outputTable(outputs, item.tolerance, String));
  const share = text("a", "Link to this step");
  // These two runs differ only in the chosen validation bias and prediction.
  // Keep the step and fixture fixed when switching between the archives.
  const refits = ["5d5d67cedeb8ee33185d80ad6e010a8d5e8c7310", "e2461938dde54b1fafeee365f8c878329c47eb9f"];
  const other = validation && refits.includes(item.revision) && refits.find(id => id !== item.revision);
  const compare = other && text("a", `Same step at ${other.slice(0, 8)}`, "compare-refit");
  const rows = new Map(outputs.map(([key, ...values]) => [key, values]));
  function draw() {
    const stage = step.value === "saved" ? "Saved" : step.value;
    const key = classifier ? `query ${query.value} · ` : "";
    const answer = classifier ? "Label" : "Prediction";
    const selected = ["Samples", "Weight", "Bias", "Last loss"];
    if (validation) selected.push("Validation 1", "Validation 2");
    const table = selected.map(name => [name, ...rows.get(`${stage} · ${name}`)]);
    const current = rows.get(`${stage} · ${key}${answer}`);
    table.push([answer, ...current]);
    if (classifier) {
      for (const name of ["P(7)", "P(41)"]) table.push([name, ...rows.get(`${stage} · ${key}${name}`)]);
    }
    const saved = rows.get(`Saved · ${key}${answer}`);
    const change = (before, after) => stage === "Saved" ? number(after) : `${number(before)} → ${number(after)}`;
    status.textContent = `${answer}: Rust ${change(saved[0], current[0])}, Python ${change(saved[1], current[1])}.`;
    result.replaceChildren(outputTable(table, item.tolerance));
    const params = new URLSearchParams({model, revision:item.revision, fixture:item.fixture_sha256, step:step.value});
    if (classifier) params.set("query", query.value);
    share.href = `?${params}`;
    if (compare) {
      params.set("revision", other);
      compare.href = `?${params}`;
    }
  }
  step.onchange = query.onchange = draw;
  draw();
  panel.append(text("strong", validation ? "Same scores, same prediction?"
    : adam ? "Which query changes class after the next batch?"
    : classifier ? "Can momentum change the winner?" : "Will a perfect prediction stay put?"),
    text("p", validation ? "Both fits hold out rows 1 and 3 (counting from zero). In the warm fit the training targets are 4 and 4; validation targets are −1 and 1. Higher R² is better."
      : adam ? "The second sparse batch gives x = 0 weight 2 and x = 2 weight ½. Adam keeps both gradient histories."
      : "Start both calls from the same saved weights and repeat the training rows. Only partial_fit keeps the previous velocity."),
    controls, status, result,
    text("p", "Last loss is measured before the last update. " +
      (validation ? (item.outcome === "known difference"
        ? "Neither new score beats zero. Rust restores the first new epoch; Python keeps the last."
        : "Neither new score beats zero. Both engines keep the last update, even though the first epoch scored higher.")
        : classifier ? "A probability above ½ for class 41 selects it; otherwise class 7 wins."
        : "At x = 0 the bias is the prediction. The new gradient is zero, but half the old velocity remains.")),
    raw, share, " · ", link("benchmarks/mlp_restart.py", "Replay code", item.revision));
  if (compare) panel.append(" · ", compare);
  return panel;
}

function inspectBayes(model, item, fixture, outputs, pin) {
  const codes = model === "naive_bayes.CategoricalNB";
  checkSettings(pin, codes ? ["batch", "query"] : ["query"], "Bayes comparison");
  const panel = text("div", "", "votes bayes");
  const controls = text("div", "", "vote-controls");
  const field = text("label", codes ? "Recorded fit and query" : "Copies of each word");
  const select = document.createElement("select");
  // Code 3 was only queried after the update. Offer exactly the observed
  // combinations, so a shared link can never switch to another training set.
  const stages = codes ? [
    ["omit", `${fixture.train_sizes[0]} rows`, "Omit row", fixture.query],
    ["include", `${fixture.train_sizes[1]} rows`, "Zero weight", fixture.query],
    ["update", "Update", "Update", fixture.update.query],
  ] : [[null, "Fit", "", fixture.query]];
  const choices = stages.flatMap(([batch, prefix, title, queries]) => queries.map((x, i) => ({
    batch, prefix, query:String(i+1), label:codes ? `${title} · code ${x[0]}` : `[${x.join(", ")}]`
  })));
  choices.forEach(({label}, i) => select.add(new Option(label, String(i))));
  select.selectedIndex = pin ? choices.findIndex(({batch, query}) =>
    batch === pin.get("batch") && query === pin.get("query")) : (codes ? 0 : 1);
  if (select.selectedIndex < 0) throw Error("The requested Bayes comparison is unavailable.");
  field.append(select);
  controls.append(field);
  const status = text("p", ""), result = text("div", "");
  status.setAttribute("role", "status");
  const raw = document.createElement("details");
  raw.append(text("summary", "All recorded counts and predictions at full precision"),
    outputTable(outputs, item.tolerance, String));
  const share = text("a", "Link to this comparison");
  const rows = new Map(outputs.map(([key, ...values]) => [key, values]));
  function draw() {
    const {batch, prefix, query, label} = choices[select.selectedIndex];
    const fit = name => [name, ...rows.get(`${prefix} · ${name}`)];
    const response = name => [name, ...rows.get(`${prefix} · query ${query} · ${name}`)];
    const winner = response("Label"), first = response("P(7)"), second = response("P(41)");
    const selected = [fit("Mass 7"), fit("Mass 41")];
    const params = new URLSearchParams({model, revision:item.revision, fixture:item.fixture_sha256});
    let detail;
    if (codes) {
      const width = fit("Batch width 1");
      const retained = batch === "update" ? rows.get(`${stages[1][1]} · Batch width 1`)[0] : width[1];
      detail = `Batch width ${width[1]}. Retained width ${retained}.`;
      selected.push(["Batch width", ...width.slice(1)]);
      params.set("batch", batch);
    } else {
      const sum = i => number(first[i] + second[i]);
      detail = `Probability sum: Rust ${sum(1)}, Python ${sum(2)}.`;
    }
    status.textContent = `${label}: Rust ${winner[1]}, Python ${winner[2]}. ${detail}`;
    result.replaceChildren(outputTable([...selected, winner, first, second], item.tolerance, String));
    params.set("query", query);
    share.href = `?${params}`;
  }
  select.onchange = draw;
  draw();
  panel.append(text("strong", codes ? "Can a zero-weight row change the winner?" : "Can repeating both words break a tie?"),
    text("p", codes
      ? "Class 7 has code 0 and mass 1. Class 41 has code 1 and mass 3. Ask for code 0. Now add code 3 with zero weight. Which class wins?"
      : "Class 7 saw only the second word. Class 41 saw neither. Try three of each word, then seven, then 1e100. Both normalized weight vectors sum to one."),
    controls, status, result,
    text("p", codes
      ? "Smoothing reserves every code through the largest, even with zero weight. The update adds half a row of code 0 to class 7. Its batch spans one code, but code 3 still works."
      : "Equal counts give equal scores. Rust cancels the common term and selects the first class. Rounding can change the reference winner. At 1e100 the reference loses the correction needed for probabilities to sum to one."),
    raw, share, " · ", link("benchmarks/bayes_counts.py", "Check the calculation", item.revision));
  return panel;
}

function inspectCentroids(model, item, fixture, outputs, pin) {
  const documents = !!fixture.train_sizes;
  const key = documents ? "blank" : "layout";
  checkSettings(pin, [key, "query"], "centroid comparison");
  const panel = text("div", "", "votes centroids");
  const controls = text("div", "", "vote-controls");
  const fit = document.createElement("select"), query = document.createElement("select");
  if (documents) {
    fit.add(new Option("Omit the blank row", "omit"));
    fit.add(new Option("Include it in class 99", "include"));
  } else {
    for (const layout of fixture.layouts) fit.add(new Option(layout, layout));
  }
  fixture.query.forEach((q, i) => query.add(new Option(documents ? q || "(blank)" : String(q[0]), String(i+1))));
  if (pin) {
    fit.value = pin.get(key);
    query.value = pin.get("query");
  } else if (!documents) {
    fit.value = "CSR";
    query.value = "3";
  }
  if (!fit.value || !query.value) throw Error("The requested centroid comparison is unavailable.");
  for (const [label, input] of [[documents ? "Training documents" : "Storage", fit], ["Query", query]]) {
    const field = text("label", label);
    field.append(input);
    controls.append(field);
  }
  const status = text("p", ""), result = text("div", "");
  status.setAttribute("role", "status");
  const raw = document.createElement("details");
  raw.append(text("summary", "Both fits and all predictions at full precision"),
    outputTable(outputs, item.tolerance, String));
  const share = text("a", "Link to this fit and query");
  const rows = new Map(outputs.map(row => [row[0], row]));
  function draw() {
    const prefix = documents ? `${fixture.train_sizes[fit.selectedIndex]} rows` : fit.value;
    const row = name => [name, ...rows.get(`${prefix} · ${name}`).slice(1)];
    const label = row(`query ${query.value} · Label`);
    const means = [7, 99].flatMap(id => (documents ? ["blue", "red"] : ["x0"])
      .map(term => row(`Mean ${id} · ${term}`)));
    const q = fixture.query[query.selectedIndex];
    const explanation = documents
      ? `Counts [blue, red]: [${Number(q === "blue")}, ${Number(q === "red")}]. ` +
        `Mean red count in class 99: ${means[3][1]}.`
      : `Query ${q[0]}. Midpoint from recorded means: Rust ${means[1][1]/2}, Python ${means[1][2]/2}.`;
    status.textContent = `${explanation} Predicted label: Rust ${label[1]}, Python ${label[2]}.`;
    result.replaceChildren(outputTable([...means, label], item.tolerance, String));
    share.href = `?${new URLSearchParams({model, revision:item.revision, fixture:item.fixture_sha256,
      [key]:fit.value, query:query.value})}`;
  }
  fit.onchange = query.onchange = draw;
  draw();
  panel.append(text("strong", documents ? "Can an empty document change the winner?" : "Where does the label flip?"),
    text("p", documents
      ? "Class 99 starts with “red red”. Class 7 has “blue” and “blue blue”. Both “green” and a blank query give zero counts. Add a blank training row. Which class mean is now closer to zero?"
      : "Class 7 has mean zero. Class 99 has readings 10¹⁵, 1 and −10¹⁵. Their exact mean is 1/3. Try 0.16 in both layouts, then 0.15625. A tie goes to class 7."),
    controls, status, result,
    text("p", "Means and labels come from the reloaded models. " + (documents
      ? "The counts above use only the two words in the fitted vocabulary."
      : "The exact midpoint is 1/6. Dividing each reading before adding moves the CSR reference midpoint to 5/32.")),
    raw, share, " · ", link("benchmarks/empty_documents.py", "Exact calculation", item.revision),
    text("pre", "python benchmarks/empty_documents.py"));
  return panel;
}

function inspectCrossFit(model, item, fixture, outputs, pin) {
  checkSettings(pin, ["training", "alpha"], "fit or penalty");
  const panel = text("div", "", "votes crossfit");
  const controls = text("div", "", "vote-controls");
  const training = document.createElement("select"), alpha = document.createElement("select");
  training.add(new Option("Cross-fit by fold", "Cross-fit"));
  training.add(new Option("Use all labels (leakage)", "Full"));
  for (const key of fixture.alphas) alpha.add(new Option(key, key));
  training.value = pin ? pin.get("training") : "Cross-fit";
  alpha.value = pin ? pin.get("alpha") : "1";
  if (!training.value || !alpha.value) throw Error("The requested fit or penalty is unavailable.");
  for (const [name, input] of [["Training means", training], ["Ridge penalty α", alpha]]) {
    const field = text("label", name);
    field.append(input);
    controls.append(field);
  }
  const status = text("p", ""), results = text("div", ""), raw = text("div", "");
  status.setAttribute("role", "status");
  const details = document.createElement("details");
  details.append(text("summary", "Training values and full precision outputs"), raw);
  const share = text("a", "Link to this fit");
  const rows = new Map(outputs.map(row => [row[0], row]));
  function draw() {
    const mode = training.value, key = alpha.value;
    const prefix = `α ${key} · ${mode} · `;
    const encoded = fixture.x.map((_, i) => rows.get(`${mode} training · row ${i+1}`)[1]);
    const data = fixture.query.map(([level], i) => {
      const [, rust, python] = rows.get(prefix + `Predict 41 · query ${i+1}`);
      // For this fixture, the unseen level always scores -1/3. Among seen
      // levels only those with encoding zero can win in the cross-fitted line.
      const positive = mode === "Cross-fit" ? level !== 4 && level !== 2 && +key < 1
        : level === 2 && +key < 4;
      return [`${level}${level === 4 ? " (new)" : ""}`, positive ? 41 : 3, rust ? 41 : 3, python ? 41 : 3];
    });
    const table = comparisonTable("Predicted label · a positive margin selects 41, otherwise 3",
      ["Level", "Exact", "Rust", "Python"], data);
    const differences = data.filter(([, , r, p]) => r !== p).length;
    table.querySelectorAll("tbody tr").forEach((tr, i) => {
      if (data[i][2] !== data[i][3]) tr.className = "changed-vote";
    });
    const [, r, p] = rows.get(prefix + "Intercept");
    status.textContent = `Training column: [${encoded.join(", ")}]. ` +
      `At levels 1 and 3 the margin equals the intercept: Rust ${r}, Python ${p}. ` +
      `${differences} of 4 labels differ between engines.`;
    results.replaceChildren(table);
    const fit = outputs.filter(([label]) => label.startsWith(prefix));
    const common = outputs.filter(([label]) => label.startsWith(`${mode} training`) || label.startsWith("Query"));
    raw.replaceChildren(outputTable([...common, ...fit], item.tolerance, String));
    share.href = `?${new URLSearchParams({model, revision:item.revision, fixture:item.fixture_sha256,
      training:mode, alpha:key})}`;
  }
  training.onchange = alpha.onchange = draw;
  draw();
  panel.append(text("strong", "Does a tiny margin change the label?"),
    text("p", "Each pair of training rows forms a fold. Try α = 1, then the next larger float. " +
      "Compare with the shortcut that lets each row help encode its own label. These are recorded fits."),
    controls, status, results, details, share, " · ",
    link("benchmarks/ridge_crossfit.py", "Exact calculation", item.revision),
    text("pre", "python benchmarks/ridge_crossfit.py"));
  return panel;
}

async function inspectOperation(panel, model, item) {
  const report = await verifiedReport(item);
  const record = report.records.find(r => r.models.includes(model) && r.case === item.case &&
    r.operation === item.operation && r.fixture_sha256 === item.fixture_sha256);
  if ((report.format ?? 1) !== item.format ||
      report.revision !== item.revision || report.reference_version !== item.reference_version ||
      !record || record.observed !== item.observed || record.tolerance !== item.tolerance ||
      record.reason !== item.reason || record.representation !== item.representation)
    throw Error("Report and index disagree. Reload before interpreting this comparison.");
  const fixture = JSON.parse(record.fixture);
  const pin = uniqueResult && hasSettings && params.get("model") === model &&
    params.get("revision") === item.revision && params.get("fixture") === item.fixture_sha256 ? params : null;
  const centroids = record.models.at(-1) === "neighbors.NearestCentroid" && (fixture.train_sizes || fixture.layouts);
  const bayes = item.case === "difficult" && ((model === "naive_bayes.CategoricalNB" && fixture.train_sizes) ||
    (model === "naive_bayes.ComplementNB" && fixture.options?.norm));
  const restart = ["neural_network.MLPClassifier", "neural_network.MLPRegressor"].includes(model) && fixture.calls;
  const margins = record.models.at(-1) === "svm.LinearSVC" && fixture.tolerances;
  const search = item.case !== "invalid" && model === `model_selection.${fixture.search}` &&
    (fixture.storage || fixture.routes);
  const slopes = item.case !== "invalid" && model === "linear_model.RidgeClassifierCV" && fixture.layouts;
  const supports = record.models.at(-1) === "svm.OneClassSVM" && (fixture.layouts || fixture.orders);
  const tube = ["svm.SVR", "svm.NuSVR"].includes(record.models.at(-1)) && (fixture.layouts || fixture.orders);
  if (pin && !fixture.last_row_weights && !fixture.folds && !fixture.flags && !centroids && !bayes && !restart && !margins && !search && !slopes && !supports && !tube && !item.forest_replay)
    throw Error("The requested setting is unavailable for this comparison.");
  const outputs = record.rust.map((v, i) => [
    record.outputs?.[i] ?? `#${i+1}`, v, record.reference[i], Math.abs(v - record.reference[i])
  ]);
  const estimator = record.models.at(-1).split(".").at(-1);
  const classes = new Set(fixture.y).size;
  if (item.format >= 2) {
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
  const table = fixture.last_row_weights ? inspectWeights(model, item, fixture, outputs, pin)
    : fixture.folds ? inspectCrossFit(model, item, fixture, outputs, pin)
    : fixture.flags ? inspectReadings(model, item, fixture, outputs, pin)
    : supports ? inspectSupports(model, item, fixture, outputs, pin, report)
    : tube ? inspectTube(model, item, fixture, outputs, pin, report)
    : slopes ? inspectSlopes(model, item, fixture, outputs, pin, report)
    : search ? inspectSearch(model, item, fixture, outputs, pin)
    : margins ? inspectMargins(model, item, fixture, outputs, pin)
    : restart ? inspectRestart(model, item, fixture, outputs, pin)
    : bayes ? inspectBayes(model, item, fixture, outputs, pin)
    : centroids ? inspectCentroids(model, item, fixture, outputs, pin)
    : outputTable(outputs, item.tolerance);
  const input = document.createElement("details");
  input.append(text("summary", "Training and query inputs"),
    text("pre", JSON.stringify(fixture, null, 2)));
  panel.replaceChildren(table, input);
  if (item.case === "invalid") {
    const error = record.rejection;
    panel.prepend(text("pre", error ?
      `Checked call: ${error.stage}\nRust: ${error.rust ?? "Accepted"}\nPython: ${error.reference}` :
      "Earlier archive: rejection stage and messages were not recorded."));
  }
  if (item.forest_replay) {
    const votes = text("div", "Checking the separate tree replay…", "votes");
    panel.prepend(votes);
    showReport(votes, () => inspectVotes(votes, item, model, pin), "Vote replay unavailable: ");
  }
}

// An earlier operation report cannot borrow a later pipeline, discrepancy
// or pass. Text logs lack per-fixture digests and stay in the full view.
function atRevision(row, revision) {
  if (!revision) return row;
  const operations = row.operations?.filter(item => item.revision === revision);
  if (!operations?.length) return null;
  const evidence = [];
  if (row.python) evidence.push("exported");
  if (operations.some(item => item.case === "pipeline")) evidence.push("tested in a pipeline");
  if (operations.some(item => item.case !== "pipeline")) evidence.push("directly compared");
  if (operations.some(item => item.outcome === "known difference")) evidence.push("known difference");
  const status = operations.some(item => item.outcome === "failed") ? "failed"
    : operations.some(item => item.outcome === "passed") ? "passed" : "untested";
  return {...row, operations, status, evidence, checks: [], benchmarks: [], theorems: []};
}

function render(row, runs, operations, revision) {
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
  if (!revision) card.append(refs);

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
         (item.format >= 2 ? ` --fixture ${item.fixture_sha256}` : "")],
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
      showReport(panel, () => inspectOperation(panel, model, item));
    });
    card.append(details);
  }
  for (const item of row.checks) {
    const details = document.createElement("details");
    const scope = {
      stateless: "Stateless transform", declared: "Declared vocabulary", pipeline: "Pipeline",
    }[item.scope] ?? "Archived check";
    const inputOnly = item.scope === "stateless" || item.scope === "declared";
    details.append(text("summary", `${scope} · ${item.test} · ${item.status} · ${item.date}`));
    for (const [label, value] of [
      ["Source revision", item.revision ?? "Not recorded in this log"],
      ["Test", item.test], ["Version", item.version], [inputOnly ? "Input rows" : "Training rows", String(item.samples)],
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
  $("coverage").textContent = `Across all records: ${data.direct_count} paths directly compared · ${data.pipeline_count} tested in a pipeline · ${data.difference_count} with a known difference. These counts overlap. Choose a revision to see only its operation results.`;
  const model = params.get("model");
  const revisions = new Set(data.estimators.flatMap(row => (row.operations ?? []).map(op => op.revision)));
  for (const revision of revisions) {
    $("revision").add(new Option(`Run ${revision.slice(0, 8)}`, revision));
  }
  if (revisions.has(params.get("revision"))) $("revision").value = params.get("revision");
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
    const revision = $("revision").value;
    const rows = [];
    for (const entry of estimators) {
      const row = atRevision(entry, revision);
      if (!row) continue;
      if ((status && row.status !== status) || (module && row.module !== module)) continue;
      if (scope && !row.evidence.includes(scope)) continue;
      const path = `${row.module}.${row.name}`.toLowerCase();
      const modelMatches = query === model?.toLowerCase() ? path === query : path.includes(query);
      const runs = modelMatches ? row.benchmarks : row.benchmarks.filter(item =>
        `${item.dataset} ${item.case}`.toLowerCase().includes(query));
      const recorded = row.operations || [];
      const operations = modelMatches ? recorded : recorded.filter(item =>
        `${item.operation} ${item.representation} ${item.fixture_sha256} ${item.revision}`.toLowerCase().includes(query));
      if (modelMatches || runs.length || operations.length) rows.push(render(row, runs, operations, revision));
    }
    $("cards").replaceChildren(...rows);
    $("matches").textContent = `${rows.length} of ${data.inventory_count} paths` +
      (revision ? ` · operations at ${revision.slice(0, 8)} only` : "");
  };
  ["search", "status", "module", "scope", "revision"].forEach(id => $(id).addEventListener("input", update));
  update();
  if (params.has("fixture") || hasSettings ||
      (params.has("revision") && !revisions.has(params.get("revision")))) {
    const result = uniqueResult && [...$("cards").querySelectorAll("details[data-fixture]")].find(node =>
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
