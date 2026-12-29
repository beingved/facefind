// FaceFind in the browser: face detection, embedding and search all run on the visitor's device.
// Pipeline (identical to scripts/build_web_gallery.py, which built the gallery):
//   MediaPipe BlazeFace -> square box x1.2 -> 160x160 crop -> FaceNet (ONNX, VGGFace2) -> unit vector
//   -> IVF search over spherical k-means clusters -> best photo per person.
const ORT_URL = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.wasm.bundle.min.mjs";
const MP_URL = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.5.0/vision_bundle.mjs";
const MP_WASM = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.5.0/wasm";
const CROP_SCALE = 1.2;  // keep in sync with build_web_gallery.py
const SIZE = 160;

export class Engine {
  async loadGallery(onProgress) {
    this.meta = await (await fetch("gallery/meta.json")).json();
    const [emb, cent] = await Promise.all([
      fetchBytes("gallery/embeddings.f16", onProgress), fetchBytes("gallery/centroids.f32"),
    ]);
    this.E = halfToFloat(new Uint16Array(emb));
    this.C = new Float32Array(cent);
    this.dim = this.meta.dim;
    this.N = this.E.length / this.dim;
    this.K = this.C.length / this.dim;
    this.sheets = new Map();
    this.thumbCache = new Map();
    return this.meta;
  }

  // The two models are only needed for uploaded photos, so they load on first use.
  loadModels(onProgress) {
    if (!this.modelsReady) {
      this.modelsReady = (async () => {
        const [ort, mp] = await Promise.all([import(ORT_URL), import(MP_URL)]);
        ort.env.wasm.numThreads = 1; // GitHub Pages can't enable cross-origin isolation, so no threads
        const model = await fetchBytes("models/facenet.onnx", onProgress);
        this.ort = ort;
        this.session = await ort.InferenceSession.create(model, { executionProviders: ["wasm"] });
        const fileset = await mp.FilesetResolver.forVisionTasks(MP_WASM);
        this.detector = await mp.FaceDetector.createFromOptions(fileset, {
          baseOptions: { modelAssetPath: "models/blaze_face_short_range.tflite" },
          runningMode: "IMAGE", minDetectionConfidence: 0.7, // real faces score ~0.9; background blur ~0.5
        });
      })().catch((e) => { this.modelsReady = null; throw e; });
    }
    return this.modelsReady;
  }

  // Find every face in an image element and embed each one.
  async analyse(img) {
    await this.loadModels();
    const t0 = performance.now();
    const boxes = this.detectAll(img).sort((a, b) => a[0] - b[0]);
    const t1 = performance.now();
    const faces = [];
    for (const box of boxes) faces.push({ box, embedding: await this.embed(img, box), crop: cropURL(img, box, 1.5, 224) });
    return { faces, timings: { detect: t1 - t0, embed: performance.now() - t1 } };
  }

  // BlazeFace looks at a 128 x 128 copy of whatever it is given, so small faces in a group photo vanish.
  // Run it on the whole photo and on overlapping tiles at two zoom levels, then merge the boxes.
  detectAll(img) {
    const W = img.naturalWidth || img.width, H = img.naturalHeight || img.height;
    const found = [];
    const run = (sx, sy, size) => {
      const c = document.createElement("canvas");
      const side = Math.min(size, 640);
      c.width = c.height = side;
      const g = c.getContext("2d");
      g.fillStyle = "#000";
      g.fillRect(0, 0, side, side);
      g.drawImage(img, sx, sy, size, size, 0, 0, side, side);
      const k = size / side;
      for (const d of this.detector.detect(c).detections) {
        const b = d.boundingBox;
        const box = [sx + b.originX * k, sy + b.originY * k, sx + (b.originX + b.width) * k, sy + (b.originY + b.height) * k];
        // A face cut by an inner tile edge is only part of a face; the neighbouring tile sees it whole.
        const m = 0.02 * size;
        const cut = (box[0] < sx + m && sx > 0) || (box[1] < sy + m && sy > 0) ||
          (box[2] > sx + size - m && sx + size < W) || (box[3] > sy + size - m && sy + size < H);
        if (!cut) found.push({ box, score: d.categories[0].score });
      }
    };
    const full = Math.max(W, H);
    run((W - full) / 2, (H - full) / 2, full); // whole photo, padded to a square
    for (const frac of [0.5, 0.25]) {
      const size = Math.round(Math.min(W, H) * frac * (W === H ? 1 : 1.0));
      if (size < 120) break;
      const step = size / 2;
      for (let y = 0; y + size <= H + 1; y += step)
        for (let x = 0; x + size <= W + 1; x += step) run(Math.min(x, W - size), Math.min(y, H - size), size);
    }
    // Merge: keep the most confident box and drop others that overlap it.
    found.sort((a, b) => b.score - a.score);
    const keep = [];
    for (const f of found) {
      if (keep.every((k) => overlap(k.box, f.box) < 0.4)) keep.push(f);
    }
    return keep.map((k) => k.box);
  }

  async embed(img, box) {
    const canvas = cropCanvas(img, box, CROP_SCALE, SIZE);
    const px = canvas.getContext("2d").getImageData(0, 0, SIZE, SIZE).data;
    const x = new Float32Array(3 * SIZE * SIZE);
    for (let i = 0, n = SIZE * SIZE; i < n; i++) {
      x[i] = (px[4 * i] - 127.5) / 128;
      x[n + i] = (px[4 * i + 1] - 127.5) / 128;
      x[2 * n + i] = (px[4 * i + 2] - 127.5) / 128;
    }
    const out = await this.session.run({ input: new this.ort.Tensor("float32", x, [1, 3, SIZE, SIZE]) });
    return normalise(Float32Array.from(out.embedding.data));
  }

  // Returns the best photo for each of the top people, plus how long the search took.
  search(q, { exact = false, nprobe = 16, people = 8 } = {}) {
    const t = performance.now();
    const d = this.dim, E = this.E, off = this.meta.offsets;
    let ranges;
    if (exact) ranges = [[0, this.N]];
    else {
      const cs = new Float32Array(this.K);
      for (let k = 0; k < this.K; k++) cs[k] = dot(this.C, k * d, q, d);
      ranges = [...cs.keys()].sort((a, b) => cs[b] - cs[a]).slice(0, nprobe).map((k) => [off[k], off[k + 1]]);
    }
    const best = new Map(); // person -> [score, index]
    let scanned = 0;
    for (const [a, b] of ranges) {
      scanned += b - a;
      for (let i = a; i < b; i++) {
        const s = dot(E, i * d, q, d), p = this.meta.person[i], cur = best.get(p);
        if (!cur || s > cur[0]) best.set(p, [s, i]);
      }
    }
    const matches = [...best.entries()].sort((a, b) => b[1][0] - a[1][0]).slice(0, people)
      .map(([p, [score, i]]) => ({ identity: this.meta.names[p], score, index: i }));
    return { matches, ms: performance.now() - t, scanned };
  }

  // Gallery thumbnails are packed 100 to a sprite sheet; cut one out on demand.
  async thumb(i) {
    if (this.thumbCache.has(i)) return this.thumbCache.get(i);
    const per = this.meta.sheet * this.meta.sheet, s = Math.floor(i / per), k = i % per, T = this.meta.thumb;
    if (!this.sheets.has(s)) this.sheets.set(s, loadImage(`gallery/thumbs/sheet_${String(s).padStart(3, "0")}.jpg`));
    const sheet = await this.sheets.get(s);
    const c = document.createElement("canvas");
    c.width = c.height = T;
    c.getContext("2d").drawImage(sheet, (k % this.meta.sheet) * T, Math.floor(k / this.meta.sheet) * T, T, T, 0, 0, T, T);
    const url = c.toDataURL("image/jpeg", 0.9);
    this.thumbCache.set(i, url);
    return url;
  }
}

// ------------------------------------------------------------------ helpers
// Intersection over the smaller box, so a box inside another counts as the same face.
function overlap(a, b) {
  const iw = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0]));
  const ih = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
  const area = (r) => (r[2] - r[0]) * (r[3] - r[1]);
  return (iw * ih) / Math.min(area(a), area(b));
}
function dot(A, o, q, d) {
  let s = 0;
  for (let j = 0; j < d; j++) s += A[o + j] * q[j];
  return s;
}

function normalise(v) {
  let n = 0;
  for (const x of v) n += x * x;
  n = Math.sqrt(n) || 1;
  return v.map((x) => x / n);
}

function squareBox([x1, y1, x2, y2], scale) {
  const cx = (x1 + x2) / 2, cy = (y1 + y2) / 2, s = Math.max(x2 - x1, y2 - y1) * scale;
  return [cx - s / 2, cy - s / 2, s];
}

// Same as PIL's crop + bilinear resize in the build script: areas outside the photo are black.
function cropCanvas(img, box, scale, size) {
  const [x, y, s] = squareBox(box, scale);
  const rx = Math.round(x), ry = Math.round(y), rs = Math.round(x + s) - rx;
  const c = document.createElement("canvas");
  c.width = c.height = size;
  const g = c.getContext("2d", { willReadFrequently: true });
  g.fillStyle = "#000";
  g.fillRect(0, 0, size, size);
  g.imageSmoothingQuality = "medium";
  g.drawImage(img, rx, ry, rs, rs, 0, 0, size, size);
  return c;
}

function cropURL(img, box, scale, size) {
  return cropCanvas(img, box, scale, size).toDataURL("image/jpeg", 0.88);
}

function loadImage(src) {
  return new Promise((res, rej) => {
    const i = new Image();
    i.onload = () => res(i);
    i.onerror = () => rej(new Error(`Couldn't load ${src}`));
    i.src = src;
  });
}

async function fetchBytes(url, onProgress) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`Couldn't load ${url} (${r.status})`);
  const total = Number(r.headers.get("content-length")) || 0;
  if (!onProgress || !r.body || !total) return r.arrayBuffer();
  const reader = r.body.getReader(), parts = [];
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value);
    got += value.length;
    onProgress(got, total);
  }
  const out = new Uint8Array(got);
  let o = 0;
  for (const p of parts) { out.set(p, o); o += p.length; }
  return out.buffer;
}

function halfToFloat(h) {
  const f = new Float32Array(h.length);
  for (let i = 0; i < h.length; i++) {
    const x = h[i], s = x & 0x8000 ? -1 : 1, e = (x >> 10) & 0x1f, m = x & 0x3ff;
    f[i] = e === 0 ? s * m * 2 ** -24 : e === 31 ? (m ? NaN : s * Infinity) : s * (1 + m / 1024) * 2 ** (e - 15);
  }
  return f;
}
