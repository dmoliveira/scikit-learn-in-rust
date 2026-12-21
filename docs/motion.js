// Play exactly the slider's valid settings. Slow fits never skip a frame.
let active;
export function pausePlayback() { active?.(); }
document.addEventListener("visibilitychange",()=>{ if(document.hidden) pausePlayback(); });
window.addEventListener("pagehide",pausePlayback);

export function player(button,slider,render) {
  const region = button.closest(".chart,.lab,.model-info");
  let timer, resume = false;
  function label(action) {
    button.textContent = action;
    button.setAttribute("aria-label",`${action} ${button.dataset.subject}`);
    button.classList.toggle("playing",action==="Pause");
    region.setAttribute("aria-busy",action==="Pause");
  }
  function pause() {
    if (active!==pause) return;
    clearTimeout(timer);
    active = null;
    resume = slider.valueAsNumber < Number(slider.max);
    label(resume ? "Resume" : "Replay");
  }
  function play() {
    pausePlayback();
    active = pause;
    label("Pause");
    if (!resume || slider.valueAsNumber>=Number(slider.max)) {
      slider.value = slider.min;
      render();
    }
    const steps = (slider.max-slider.min)/Number(slider.step || 1);
    const delay = Math.min(1200,Math.max(70,5500/steps));
    function advance() {
      slider.stepUp();
      render();
      if (slider.valueAsNumber>=Number(slider.max)) pause();
      else timer = setTimeout(advance,delay);
    }
    timer = setTimeout(advance,delay);
  }
  function reset() {
    pause();
    resume = false;
    label("Play");
  }
  button.onclick = () => active===pause ? pause() : play();
  slider.addEventListener("input",()=>{
    pausePlayback();
    resume = slider.valueAsNumber < Number(slider.max);
    label(resume ? "Play" : "Replay");
  });
  new IntersectionObserver(([entry])=>{
    if (!entry.isIntersecting) pause();
  }).observe(region);
  reset();
  return {play,pause,reset};
}

// Keep the saved figure and links usable even when the frames are offline.
function chart(box) {
  const id = box.dataset.chart;
  const url = new URL(`notebooks/${id}.json`,import.meta.url);
  const controls = document.createElement("div");
  controls.className = "timeline";

  async function load(manual) {
    let data, failure = "Unavailable";
    try {
      let response = await fetch(url,manual ? {cache:"reload"} : {});
      if (!manual && [502,503,504].includes(response.status) && !response.headers.has("Retry-After")) {
        box.dataset.retry = response.status;
        await new Promise(resolve=>setTimeout(resolve,1000));
        response = await fetch(url,{cache:"reload"});
      }
      if (!response.ok) return unavailable(`HTTP ${response.status}`);
      failure = "Invalid data";
      data = await response.json();
      const {frames,initial} = data;
      if (!Array.isArray(frames) || !Number.isInteger(initial) || !frames[box.dataset.frame ?? initial] ||
          !frames.every(pair=>Array.isArray(pair) && typeof pair[0]==="string" && typeof pair[1]==="string"))
        return unavailable(failure);
    } catch {
      return unavailable(failure);
    }
    const focused = controls.contains(document.activeElement);
    controls.replaceChildren();
    box.append(controls);
    playback(box,controls,data);
    if (focused) controls.querySelector(".play").focus();
  }

  function unavailable(reason) {
    const status = document.createElement("span");
    status.setAttribute("role","status");
    status.textContent = `Preview only · ${reason}`;
    const retry = document.createElement("button");
    retry.type = "button";
    retry.className = "chart-retry";
    retry.textContent = "Retry";
    retry.setAttribute("aria-label",`Retry ${id.replaceAll("-"," ")} chart`);
    retry.onclick = () => {
      if (retry.hasAttribute("aria-disabled")) return;
      retry.setAttribute("aria-disabled","true");
      delete box.dataset.retry;
      status.textContent = "Loading animation…";
      load(true);
    };
    const focused = controls.contains(document.activeElement);
    controls.replaceChildren(status,retry);
    box.append(controls);
    if (focused) retry.focus();
  }
  load(false);
}

function playback(box,controls,{initial,frames}) {
  const id = box.dataset.chart;
  const image = box.querySelector("img");
  const button = document.createElement("button");
  button.className = "play";
  button.dataset.subject = `${id.replaceAll("-"," ")} chart`;
  const slider = document.createElement("input");
  slider.type = "range";
  slider.min = 0;
  slider.max = frames.length-1;
  slider.value = box.dataset.frame ?? initial;
  slider.setAttribute("aria-label",button.dataset.subject);
  const link = box.closest("article")?.querySelector("[data-result]")
    ?? box.nextElementSibling?.querySelector("a[href^='#result-']");
  function render() {
    const [summary,svg] = frames[slider.valueAsNumber];
    image.alt = summary;
    image.src = `data:image/svg+xml,${encodeURIComponent(svg)}`;
    slider.setAttribute("aria-valuetext",summary);
    if (link) link.hash = `result-${id}-${slider.value}`;
  }
  controls.append(button,slider);
  slider.oninput = render;
  slider.setAttribute("aria-valuetext",frames[slider.valueAsNumber][0]);
  player(button,slider,render);
  if (box.id === "chart") {
    // A landing link may target a table row below the lazy-loaded chart.
    const follow = () => {
      const prefix = `#result-${id}-`;
      if (!location.hash.startsWith(prefix)) return;
      const setting = location.hash.slice(prefix.length);
      if (!/^(0|[1-9]\d*)$/.test(setting) || Number(setting) >= frames.length) return;
      slider.value = setting;
      slider.dispatchEvent(new Event("input"));
    };
    follow();
    addEventListener("hashchange",follow);
  }
}

const visible = new IntersectionObserver(entries=>{
  for (const {target,isIntersecting} of entries) if (isIntersecting) {
    visible.unobserve(target);
    chart(target);
  }
},{rootMargin:"480px"});
document.querySelectorAll("[data-chart]").forEach(box=>{
  if (box.id === "chart" && location.hash.startsWith("#result-")) chart(box);
  else visible.observe(box);
});
for (const row of document.querySelectorAll(".lab .timeline")) {
  const button = row.querySelector("button"), slider = row.querySelector("input");
  player(button,slider,()=>slider.oninput());
  button.hidden = false;
}

// Keep the native-only chart available even without the paired snapshot.
const timings = document.querySelector(".native-times table");
if (timings) {
  const bars = new IntersectionObserver(([entry])=>{
    if (!entry.isIntersecting) return;
    for (const row of timings.tBodies[0].rows) {
      const ms = Number(row.lastElementChild.textContent);
      row.style.setProperty("--length",`${100*ms/5}%`);
    }
    timings.classList.add("reveal");
    bars.disconnect();
  });
  bars.observe(timings);
}

async function comparison(panel) {
  const response = await fetch(new URL("benchmarks/report.json",import.meta.url));
  if (!response.ok) return;
  const {experiments} = await response.json();
  const select = panel.querySelector("select"), rows = panel.querySelector("tbody");
  for (const c of experiments) select.add(new Option(c.name+" · "+c.model,c.case));
  function render() {
    const c = experiments[select.selectedIndex];
    rows.replaceChildren();
    function pair(label,a,b,digits) {
      const row = rows.insertRow(), title = document.createElement("th");
      title.textContent = label;
      title.scope = "row";
      row.append(title);
      for (const value of [a,b]) {
        const cell = row.insertCell();
        cell.textContent = value.toFixed(digits);
        const bar = document.createElement("i");
        bar.style.setProperty("--length",`${100*value/Math.max(a,b)}%`);
        cell.append(bar);
      }
    }
    for (const [key,label] of [["fit","Training"],["inference","Test"]]) {
      const a = c.rust[key], b = c.python[key];
      pair(label+" · ms",a.median_ms,b.median_ms,3);
      pair(label+" · MiB",a.peak_mib,b.peak_mib,2);
    }
    const score = c.scores[0];
    const quality = `${score.name} ${score.higher_is_better?"↑":"↓"}: Rust ${score.rust.toFixed(4)}, Python ${score.python.toFixed(4)}.`;
    panel.querySelector("p").textContent = `${c.train.toLocaleString("en-US")} train / ${c.test.toLocaleString("en-US")} test · median of ${c.repeats} · ${c.threads} thread${c.threads===1?"":"s"} per engine. RAM is sampled peak RSS. ${quality}`;
    document.getElementById("compareLink").href = "benchmarks/experiments.html#"+c.case;
  }
  select.onchange = render;
  render();
  panel.hidden = false;
  document.querySelector(".native-times").open = false;
  const bars = new IntersectionObserver(([entry])=>{
    if (!entry.isIntersecting) return;
    rows.classList.add("reveal");
    bars.disconnect();
  });
  bars.observe(rows);
}
const panel = document.getElementById("comparison");
if (panel) comparison(panel).catch(()=>{}); // The native table is the offline fallback.
