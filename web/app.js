// FaceFind front end. No framework, no build step.
const COLOURS = ["#2747D9", "#D6336C", "#0B8A6A", "#B7791F", "#7048E8", "#C92A2A", "#1C7ED6", "#5C940D"];
const $ = (s) => document.querySelector(s);
const state = { meta: null, last: null, source: null, busy: false };

const el = {
  drop: $("#drop"), file: $("#file"), frame: $("#frame"), photo: $("#photo"), overlay: $("#overlay"),
  scan: $("#scan"), frameNote: $("#frameNote"), reset: $("#reset"), intro: $("#intro"), samples: $("#samples"),
  shuffle: $("#shuffle"), summary: $("#summary"), summaryText: $("#summaryText"), timing: $("#timing"),
  legend: $("#timingLegend"), error: $("#error"), results: $("#results"), backbone: $("#backbone"),
  threshold: $("#threshold"), thresholdOut: $("#thresholdOut"), thresholdHint: $("#thresholdHint"),
  topk: $("#topk"), topkOut: $("#topkOut"), exact: $("#exact"), nprobe: $("#nprobe"), nprobeOut: $("#nprobeOut"),
  nprobeField: $("#nprobeField"),
};

const fmt = (n) => n.toLocaleString("en-IN");
const ms = (v) => (v >= 10 ? `${Math.round(v)} ms` : `${v.toFixed(1)} ms`);
const threshold = () => parseFloat(el.threshold.value);

function verdict(score) {
  const t = threshold();
  if (score >= t + 0.12) return ["strong", "Strong match", "var(--strong)"];
  if (score >= t) return ["match", "Match", "var(--match)"];
  return ["weak", "Lookalike", "var(--weak)"];
}

function showError(msg) {
  el.error.textContent = msg;
  el.error.hidden = !msg;
}

// ------------------------------------------------------------------ setup
async function init() {
  try {
    const r = await fetch("/api/meta");
    const m = await r.json();
    if (!r.ok) throw new Error(m.error || "The service isn't ready yet.");
    state.meta = m;
  } catch (e) {
    showError(`${e.message} Try again in a minute.`);
    return;
  }
  const m = state.meta;
  $("#headline").textContent = `Find a face among ${fmt(m.n_images)} photos.`;
  $("#lede").textContent = `Drop in a photo of one person or a group. FaceFind locates every face and finds the closest of ${fmt(m.n_identities)} public figures in the LFW research gallery. It all runs on a plain CPU, and nothing you upload is saved.`;
  $("#sourceLink").href = m.source_url;
  for (const b of m.backbones) el.backbone.add(new Option(b.label, b.id));
  setThresholdForModel();
  renderBenchmarks(m.benchmarks);
  loadSamples();
}

function setThresholdForModel() {
  const b = state.meta.backbones.find((x) => x.id === el.backbone.value) || state.meta.backbones[0];
  el.threshold.value = b.threshold;
  el.thresholdHint.textContent = `Default ${b.threshold.toFixed(2)}: about 1 in 1,000 pairs of different people in LFW score above it.`;
  el.thresholdOut.textContent = b.threshold.toFixed(2);
}

async function loadSamples() {
  el.samples.innerHTML = "";
  const r = await fetch(`/api/samples?n=6&backbone=${encodeURIComponent(el.backbone.value)}`);
  if (!r.ok) return;
  for (const s of await r.json()) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "sample";
    b.setAttribute("aria-label", `Search with a photo of ${s.name}`);
    b.innerHTML = `<img src="${s.url}" alt="" loading="lazy"><span></span>`;
    b.querySelector("span").textContent = s.name;
    b.addEventListener("click", () => run({ sample: s }));
    el.samples.append(b);
  }
}

// ------------------------------------------------------------------ search
async function run(source = state.source) {
  if (!source || state.busy) return;
  state.source = source;
  state.busy = true;
  showError("");

  const url = source.file ? URL.createObjectURL(source.file) : source.sample.url;
  if (el.photo.dataset.src !== url) {
    el.photo.src = url;
    el.photo.dataset.src = url;
    el.overlay.innerHTML = "";
  }
  el.drop.hidden = true;
  el.frame.hidden = false;
  el.intro.hidden = true;
  el.scan.hidden = false;
  el.frameNote.textContent = source.sample ? "Gallery photo, left out of its own results" : "Your photo, kept in memory only";

  const fd = new FormData();
  if (source.file) fd.append("file", source.file);
  else fd.append("sample_id", source.sample.file_id);
  fd.append("backbone", el.backbone.value);
  fd.append("top_k", "8"); // fetch the maximum once; the slider only trims what's shown
  fd.append("exact", el.exact.checked);
  fd.append("nprobe", el.nprobe.value);

  try {
    const r = await fetch("/api/search", { method: "POST", body: fd });
    const data = await r.json();
    if (!r.ok) throw new Error(data.error || "Something went wrong. Try again.");
    state.last = data;
    render();
  } catch (e) {
    showError(e.message);
  } finally {
    el.scan.hidden = true;
    state.busy = false;
  }
}

// ------------------------------------------------------------------ render
function render() {
  const d = state.last;
  if (!d) return;
  drawBrackets(d);
  const t = threshold();
  const matched = d.faces.filter((f) => f.matches.some((m) => m.score >= t)).length;
  el.summary.hidden = false;
  el.summaryText.textContent = d.faces.length
    ? `${d.faces.length} face${d.faces.length > 1 ? "s" : ""} found, ${matched} matched`
    : "No face found";

  const parts = [
    ["Finding faces", d.timings_ms.detect || 0, "#17202A"],
    ["Reading faces", d.timings_ms.embed || 0, "#5E6B78"],
    [`Searching ${fmt(d.gallery_size)} photos`, d.timings_ms.search || 0, "#2747D9"],
  ];
  const total = parts.reduce((a, p) => a + p[1], 0) || 1;
  el.timing.innerHTML = parts.map(([, v, c]) => `<span style="flex:${Math.max(v / total, 0.012)};background:${c}"></span>`).join("");
  el.legend.innerHTML = parts.map(([l, v, c]) => `<li><i style="background:${c}"></i>${l} ${ms(v)}</li>`).join("");

  el.results.innerHTML = "";
  if (!d.faces.length) {
    showError("No face found. Try a sharper photo where faces are front-on and at least 40 pixels wide.");
    return;
  }
  const k = parseInt(el.topk.value, 10);
  d.faces.forEach((f, i) => el.results.append(faceRow(f, i, k, t)));
}

function faceRow(f, i, k, t) {
  const node = $("#faceTpl").content.firstElementChild.cloneNode(true);
  const c = COLOURS[i % COLOURS.length];
  node.style.setProperty("--c", c);
  node.id = `face-${i + 1}`;
  node.dataset.i = i;
  node.querySelector(".probe img").src = f.crop;
  node.querySelector(".probe img").alt = `Face ${i + 1}`;
  node.querySelector(".probe-tag").textContent = `Face ${i + 1}`;
  const hits = f.matches.filter((m) => m.score >= t).slice(0, k);
  const shown = hits.length ? hits : f.matches.slice(0, 3);
  node.querySelector(".face-none").hidden = hits.length > 0;
  const strip = node.querySelector(".strip");
  shown.forEach((m, j) => strip.append(print(m, j === 0 && hits.length > 0)));
  node.addEventListener("mouseenter", () => highlight(i));
  node.addEventListener("mouseleave", () => highlight(null));
  return node;
}

function print(m, best) {
  const [kind, label, colour] = verdict(m.score);
  const li = document.createElement("li");
  li.className = `print${best ? " best" : ""}`;
  li.innerHTML = `<img alt="" loading="lazy"><div class="cap"><p class="name"></p>
    <p class="verdict ${kind}">${label}</p>
    <div class="meter"><span style="width:${Math.max(0, Math.min(100, m.score * 100))}%;background:${colour}"></span></div>
    <p class="score">similarity ${m.score.toFixed(2)}</p></div>`;
  li.querySelector("img").src = m.url;
  li.querySelector("img").alt = m.identity;
  li.querySelector(".name").textContent = m.identity;
  return li;
}

function drawBrackets(d) {
  const svg = el.overlay;
  svg.setAttribute("viewBox", `0 0 ${d.width} ${d.height}`);
  svg.setAttribute("preserveAspectRatio", "xMidYMid meet");
  const fresh = !svg.childElementCount;
  svg.innerHTML = "";
    d.faces.forEach((f, i) => {
    const c = COLOURS[i % COLOURS.length];
    const [x1, y1, x2, y2] = f.box;
    const L = 0.26 * Math.min(x2 - x1, y2 - y1);
    const tagH = Math.max(d.height / 22, (y2 - y1) * 0.16);
    const g = document.createElementNS("http://www.w3.org/2000/svg", "g");
    g.setAttribute("class", "face-g");
    g.dataset.i = i;
    const corners = [[x1, y1, 1, 1], [x2, y1, -1, 1], [x1, y2, 1, -1], [x2, y2, -1, -1]];
    for (const [x, y, dx, dy] of corners) {
      const p = document.createElementNS("http://www.w3.org/2000/svg", "path");
      p.setAttribute("d", `M${x} ${y + dy * L}V${y}H${x + dx * L}`);
      p.setAttribute("class", "bracket");
      p.setAttribute("stroke", c);
      p.style.setProperty("--len", `${2 * L}`);
      p.style.animationDelay = `${fresh ? i * 90 : 0}ms`;
      if (!fresh) p.style.animation = "none";
      g.append(p);
    }
    const tagY = y1 - tagH - 4 > 0 ? y1 - tagH - 4 : y2 + 4;
    const tag = document.createElementNS("http://www.w3.org/2000/svg", "g");
    tag.setAttribute("class", "tag");
    tag.innerHTML = `<rect x="${x1}" y="${tagY}" width="${tagH * 1.25}" height="${tagH}" fill="${c}"></rect>
      <text x="${x1 + tagH * 0.62}" y="${tagY + tagH * 0.72}" text-anchor="middle" style="font-size:${tagH * 0.7}px">${i + 1}</text>`;
    g.append(tag);
    svg.append(g);
  });
}

function highlight(i) {
  el.overlay.classList.toggle("dim", i !== null);
  el.overlay.querySelectorAll(".face-g").forEach((g) => g.classList.toggle("on", String(i) === g.dataset.i));
  document.querySelectorAll(".face").forEach((f) => f.classList.toggle("on", String(i) === f.dataset.i));
}

function renderBenchmarks(b) {
  if (!b || !b.accuracy) return;
  const pct = (x) => `${(x * 100).toFixed(1)}%`;
  const acc = Object.entries(b.accuracy).map(([k, v]) => `<tr><td>${k}</td><td>${pct(v.retrieval["recall@1"])}</td>
    <td>${pct(v.retrieval.mAP)}</td><td>${v.verification.roc_auc.toFixed(3)}</td></tr>`).join("");
  const sp = (b.speed || []).map((r) => `<tr><td>${fmt(r.gallery)}</td><td>${r.flat_ms.toFixed(2)}</td>
    <td>${r.ivf16_ms.toFixed(2)}</td><td>${pct(r["ivf16_recall@10"])}</td></tr>`).join("");
  $("#benchBody").innerHTML = `<div class="bench-grid">
    <div class="stat"><h3>Accuracy on LFW</h3><table><thead><tr><th>Model</th><th>Recall@1</th><th>mAP</th><th>ROC AUC</th></tr></thead><tbody>${acc}</tbody></table>
      <p class="note">Every photo of a person with 2+ photos is used as a query against the rest of the gallery.</p></div>
    <div class="stat"><h3>Search time per query</h3><table><thead><tr><th>Gallery</th><th>Exact, ms</th><th>Clustered, ms</th><th>Recall@10</th></tr></thead><tbody>${sp}</tbody></table>
      <p class="note">Clustered search checks 16 clusters. Recall@10 is the share of the exact top 10 it also finds.${b.original_disk_scan_ms ? ` The first prototype took ${Math.round(b.original_disk_scan_ms)} ms per query.` : ""}</p></div>
  </div>`;
}

// ------------------------------------------------------------------ input
function takeFile(file) {
  if (!file) return;
  if (!file.type.startsWith("image/")) return showError("That file isn't an image. Try a JPG or PNG.");
  if (file.size > 10 * 1024 * 1024) return showError("That photo is over 10 MB. Try a smaller one.");
  run({ file });
}

el.file.addEventListener("change", () => takeFile(el.file.files[0]));
["dragenter", "dragover"].forEach((t) => el.drop.addEventListener(t, (e) => { e.preventDefault(); el.drop.classList.add("over"); }));
["dragleave", "drop"].forEach((t) => el.drop.addEventListener(t, (e) => { e.preventDefault(); el.drop.classList.remove("over"); }));
el.drop.addEventListener("drop", (e) => takeFile(e.dataTransfer.files[0]));
window.addEventListener("paste", (e) => {
  const item = [...(e.clipboardData?.items || [])].find((x) => x.type.startsWith("image/"));
  if (item) takeFile(item.getAsFile());
});
el.reset.addEventListener("click", () => {
  state.source = state.last = null;
  el.frame.hidden = true; el.drop.hidden = false; el.intro.hidden = false; el.summary.hidden = true;
  el.results.innerHTML = ""; el.overlay.innerHTML = ""; el.photo.dataset.src = ""; el.file.value = "";
  showError("");
  loadSamples();
  el.drop.scrollIntoView({ block: "center" });
});
el.shuffle.addEventListener("click", loadSamples);
el.threshold.addEventListener("input", () => { el.thresholdOut.textContent = threshold().toFixed(2); render(); });
el.topk.addEventListener("input", () => { el.topkOut.textContent = el.topk.value; render(); });
el.backbone.addEventListener("change", () => { setThresholdForModel(); run(); });
el.exact.addEventListener("change", () => { el.nprobeField.hidden = el.exact.checked; run(); });
el.nprobe.addEventListener("input", () => { el.nprobeOut.textContent = el.nprobe.value; });
el.nprobe.addEventListener("change", () => run());

init();
