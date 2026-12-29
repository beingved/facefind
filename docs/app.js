// FaceFind front end. No framework, no build step. Everything runs in the browser (see engine.js).
import { Engine } from "./engine.js";
const engine = new Engine();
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

const fmt = (n) => n.toLocaleString("en-US");
const ms = (v) => (v >= 10 ? `${Math.round(v)} ms` : `${v.toFixed(1)} ms`);
const threshold = () => parseFloat(el.threshold.value);

// Only the best-scoring person can be a match. With 5,749 people, a few lookalikes will always clear the
// 1-in-1,000 threshold, so calling them "matches" would be wrong.
function verdict(score, best) {
  const t = threshold();
  if (best && score >= t + 0.12) return ["strong", "Strong match", "var(--strong)"];
  if (best && score >= t) return ["match", "Match", "var(--match)"];
  return ["weak", "Lookalike", "var(--weak)"];
}

function showError(msg) {
  el.error.textContent = msg;
  el.error.hidden = !msg;
}

// ------------------------------------------------------------------ setup
async function init() {
  try {
    state.meta = await engine.loadGallery((got, total) => {
      el.frameNote.textContent = `Loading the gallery: ${Math.round((100 * got) / total)}%`;
    });
  } catch (e) {
    showError(`The face gallery didn't load (${e.message}). Refresh the page to try again.`);
    return;
  }
  const m = state.meta, b = m.benchmarks;
  $("#headline").textContent = `Find a face among ${fmt(b.faces)} photos.`;
  $("#lede").textContent = `Drop in a photo of one person or a group. FaceFind locates every face and finds the closest of ${fmt(b.people)} public figures in the LFW research gallery. Everything runs on your device: your photo never leaves this page.`;
  el.backbone.add(new Option("FaceNet · VGGFace2", "vggface2"));
  setThresholdForModel();
  renderBenchmarks(b);
  loadSamples();
}

function setThresholdForModel() {
  const t = state.meta.threshold;
  el.threshold.value = t;
  el.thresholdHint.textContent = `Default ${t.toFixed(2)}: about 1 in 1,000 pairs of different people in LFW score above it.`;
  el.thresholdOut.textContent = t.toFixed(2);
}

function loadSamples() {
  el.samples.innerHTML = "";
  const all = [...state.meta.samples].sort(() => Math.random() - 0.5).slice(0, 6);
  for (const smp of all) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "sample";
    b.setAttribute("aria-label", `Search with a photo of ${smp.name}`);
    b.innerHTML = `<img src="gallery/${smp.file}" alt="" loading="lazy"><span></span>`;
    b.querySelector("span").textContent = smp.name;
    b.addEventListener("click", () => run({ sample: smp }));
    el.samples.append(b);
  }
}

// ------------------------------------------------------------------ search
async function run(source = state.source) {
  if (!source || state.busy) return;
  state.source = source;
  state.busy = true;
  showError("");

  const url = source.file ? (source.url ||= URL.createObjectURL(source.file)) : `gallery/${source.sample.file}`;
  if (el.photo.dataset.src !== url) {
    el.photo.src = url;
    el.photo.dataset.src = url;
    el.overlay.innerHTML = "";
  }
  el.drop.hidden = true;
  el.frame.hidden = false;
  el.intro.hidden = true;
  el.scan.hidden = false;
  el.frameNote.textContent = source.sample
    ? "This photo isn't in the gallery, so any match is a different photo of the same person"
    : "Your photo stays on this device";

  try {
    await el.photo.decode();
    let analysed;
    if (source.sample) {
      // Sample photos come with their face box and embedding, so they work before the models load.
      const smp = source.sample;
      analysed = { faces: [{ box: smp.box, embedding: Float32Array.from(smp.embedding), crop: cropFrom(el.photo, smp.box) }],
        timings: { detect: smp.timings.detect, embed: smp.timings.embed }, precomputed: true };
    } else {
      if (!engine.session) el.frameNote.textContent = "Loading the face models (about 75 MB, first time only)…";
      await engine.loadModels((got, total) => {
        el.frameNote.textContent = `Loading the face models: ${Math.round((100 * got) / total)}% (first time only)`;
      });
      el.frameNote.textContent = "Your photo stays on this device";
      analysed = await engine.analyse(el.photo);
    }
    state.analysed = analysed;
    search();
  } catch (e) {
    showError(e.message || "Something went wrong. Try again.");
  } finally {
    el.scan.hidden = true;
    state.busy = false;
  }
}

function cropFrom(img, [x1, y1, x2, y2]) {
  const cx = (x1 + x2) / 2, cy = (y1 + y2) / 2, s = Math.max(x2 - x1, y2 - y1) * 1.5;
  const c = document.createElement("canvas");
  c.width = c.height = 224;
  c.getContext("2d").drawImage(img, cx - s / 2, cy - s / 2, s, s, 0, 0, 224, 224);
  return c.toDataURL("image/jpeg", 0.88);
}

// Search the gallery again with the current settings; face finding and embedding aren't repeated.
function search() {
  const a = state.analysed;
  if (!a) return;
  let searchMs = 0;
  const faces = a.faces.map((f) => {
    const r = engine.search(f.embedding, { exact: el.exact.checked, nprobe: parseInt(el.nprobe.value, 10) });
    searchMs += r.ms;
    return { box: f.box, crop: f.crop, matches: r.matches };
  });
  state.last = {
    width: el.photo.naturalWidth, height: el.photo.naturalHeight, faces, gallery_size: engine.N,
    timings_ms: { detect: a.timings.detect, embed: a.timings.embed, search: searchMs }, precomputed: a.precomputed,
  };
  render();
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
    ...(d.precomputed ? [] : [["Finding faces", d.timings_ms.detect || 0, "#17202A"],
      ["Reading faces", d.timings_ms.embed || 0, "#5E6B78"]]),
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
  const matched = f.matches.length && f.matches[0].score >= t;
  const shown = f.matches.slice(0, matched ? k : 3);
  const hits = matched ? shown : [];
  node.querySelector(".face-none").hidden = matched;
  const strip = node.querySelector(".strip");
  shown.forEach((m, j) => strip.append(print(m, j === 0 && hits.length > 0)));
  node.addEventListener("mouseenter", () => highlight(i));
  node.addEventListener("mouseleave", () => highlight(null));
  return node;
}

function print(m, best) {
  const [kind, label, colour] = verdict(m.score, best);
  const li = document.createElement("li");
  li.className = `print${best ? " best" : ""}`;
  li.innerHTML = `<img alt="" loading="lazy"><div class="cap"><p class="name"></p>
    <p class="verdict ${kind}">${label}</p>
    <div class="meter"><span style="width:${Math.max(0, Math.min(100, m.score * 100))}%;background:${colour}"></span></div>
    <p class="score">similarity ${m.score.toFixed(2)}</p></div>`;
  engine.thumb(m.index).then((u) => (li.querySelector("img").src = u));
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
  if (!b) return;
  const pct = (x) => `${(x * 100).toFixed(1)}%`;
  const ivf = Object.entries(b.ivf_top1_recall).map(([k, v]) => `<tr><td>${k} of ${b.ivf_clusters}</td><td>${pct(v)}</td></tr>`).join("");
  $("#benchBody").innerHTML = `<div class="bench-grid">
    <div class="stat"><h3>Finding the right person</h3><table><tbody>
      <tr><td>Recall@1</td><td>${pct(b.recall_at_1)}</td></tr>
      <tr><td>Recall@5</td><td>${pct(b.recall_at_5)}</td></tr>
      <tr><td>mAP</td><td>${b.mAP.toFixed(3)}</td></tr></tbody></table>
      <p class="note">Each of ${fmt(b.queries)} photos of people with 2+ photos searches the rest of the gallery. Recall@1: the top result is the same person.</p></div>
    <div class="stat"><h3>Telling people apart</h3><table><tbody>
      <tr><td>ROC AUC</td><td>${b.roc_auc.toFixed(4)}</td></tr>
      <tr><td>Threshold at 0.1% false accepts</td><td>${b.threshold_far_0_1pct.toFixed(3)}</td></tr>
      <tr><td>Same-person pairs above it</td><td>${pct(b.tar_at_far_0_1pct)}</td></tr></tbody></table>
      <p class="note">${fmt(b.genuine_pairs)} same-person and ${fmt(b.impostor_pairs)} different-person pairs.</p></div>
    <div class="stat"><h3>Clustered search</h3><table><thead><tr><th>Clusters searched</th><th>Same top match as exact search</th></tr></thead><tbody>${ivf}</tbody></table>
      <p class="note">Searching a few clusters instead of every photo. Your own search time shows above each result.</p></div>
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
  state.source = state.last = state.analysed = null;
  el.frame.hidden = true; el.drop.hidden = false; el.intro.hidden = false; el.summary.hidden = true;
  el.results.innerHTML = ""; el.overlay.innerHTML = ""; el.photo.dataset.src = ""; el.file.value = "";
  showError("");
  loadSamples();
  el.drop.scrollIntoView({ block: "center" });
});
el.shuffle.addEventListener("click", loadSamples);
el.threshold.addEventListener("input", () => { el.thresholdOut.textContent = threshold().toFixed(2); render(); });
el.topk.addEventListener("input", () => { el.topkOut.textContent = el.topk.value; render(); });

el.exact.addEventListener("change", () => { el.nprobeField.hidden = el.exact.checked; search(); });
el.nprobe.addEventListener("input", () => { el.nprobeOut.textContent = el.nprobe.value; });
el.nprobe.addEventListener("change", () => search());

init();
