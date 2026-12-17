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

// Preview images and downloads work before the animation data arrives.
async function chart(box) {
  const id = box.dataset.chart;
  const response = await fetch(new URL(`notebooks/${id}.json`,import.meta.url));
  if (!response.ok) return;
  const {initial,frames} = await response.json();
  const image = box.querySelector("img");
  const controls = document.createElement("div");
  controls.className = "timeline";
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
  box.append(controls);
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
    chart(target).catch(()=>{}); // Retain the saved figure when offline.
  }
},{rootMargin:"480px"});
document.querySelectorAll("[data-chart]").forEach(box=>{
  if (box.id === "chart" && location.hash.startsWith("#result-")) chart(box).catch(()=>{});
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
    document.getElementById("compareLink").href = "benchmarks/#"+c.case;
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
