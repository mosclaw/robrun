/* Offline screen-text reader for the Rob Run calculator.
   PaddleOCR models (Apache-2.0) run with ONNX Runtime Web (MIT). Text boxes are found with a
   simple connected-components pass over the detection map, then each box is read by the
   English recognition model. Exposes self.PaddleRead = {load(onProg), read(canvas)}. */
(function () {
  const DICT = ('0123456789:;<=>?@ABCDEFGHIJKLMNOPQRSTUVWXYZ[\\]^_`abcdefghijklmnopqrstuvwxyz{|}~!"#$%&\'()*+,-./').split('').concat([' ']);
  const here = document.currentScript ? new URL('.', document.currentScript.src).href : new URL('ocr/', location.href).href;
  let ready = null, det = null, rec = null;

  function addScript(src) {
    return new Promise((res, rej) => {
      const s = document.createElement('script');
      s.src = src; s.onload = res; s.onerror = () => rej(new Error('The reader didn’t load.'));
      document.head.appendChild(s);
    });
  }
  async function fetchWithProgress(url, onProg, label, from, to) {
    const r = await fetch(url);
    if (!r.ok) throw new Error('The reader didn’t load.');
    const total = +r.headers.get('content-length') || 0;
    if (!r.body || !total) { const b = await r.arrayBuffer(); onProg(label, to); return b; }
    const rd = r.body.getReader(), parts = []; let got = 0;
    for (;;) {
      const { done, value } = await rd.read(); if (done) break;
      parts.push(value); got += value.length;
      onProg(label + ' ' + (got / 1048576).toFixed(1) + ' of ' + (total / 1048576).toFixed(1) + ' MB', from + (to - from) * got / total);
    }
    const out = new Uint8Array(got); let o = 0; parts.forEach(p => { out.set(p, o); o += p.length; }); return out.buffer;
  }
  function b64bytes(s) { const b = atob(s), u = new Uint8Array(b.length); for (let i = 0; i < b.length; i++) u[i] = b.charCodeAt(i); return u; }

  function load(onProg) {
    onProg = onProg || (() => {});
    if (ready) return ready;
    ready = (async () => {
      onProg('Loading the reader (first time only)', 0.02);
      await addScript(here + 'ort.wasm.min.js');
      const ort = self.ort;
      ort.env.wasm.wasmPaths = here;
      ort.env.wasm.numThreads = 1;
      // Warm the browser cache with progress, then let ONNX Runtime and the script tags reuse it.
      await fetchWithProgress(here + 'ort-wasm-simd-threaded.wasm', onProg, 'Loading the reader (first time only):', 0.02, 0.45);
      await fetchWithProgress(here + 'pp-det.js', onProg, 'Loading the text finder:', 0.45, 0.55);
      await fetchWithProgress(here + 'pp-rec.js', onProg, 'Loading the text reader:', 0.55, 0.8);
      await addScript(here + 'pp-det.js'); await addScript(here + 'pp-rec.js');
      onProg('Starting the reader', 0.85);
      det = await ort.InferenceSession.create(b64bytes(self.PP_DET), { executionProviders: ['wasm'] }); self.PP_DET = null;
      rec = await ort.InferenceSession.create(b64bytes(self.PP_REC), { executionProviders: ['wasm'] }); self.PP_REC = null;
      return true;
    })();
    ready.catch(() => { ready = null; });
    return ready;
  }

  // canvas -> planar BGR float tensor scaled to 0..1
  function toTensor(ctx, w, h) {
    const px = ctx.getImageData(0, 0, w, h).data, n = w * h, f = new Float32Array(3 * n);
    for (let i = 0; i < n; i++) { f[i] = px[i * 4 + 2] / 255; f[n + i] = px[i * 4 + 1] / 255; f[2 * n + i] = px[i * 4] / 255; }
    return new self.ort.Tensor('float32', f, [1, 3, h, w]);
  }

  async function findBoxes(src) {
    const maxSide = 1600, sc = Math.min(1, maxSide / Math.max(src.width, src.height));
    const W = Math.max(32, Math.ceil(src.width * sc / 32) * 32), H = Math.max(32, Math.ceil(src.height * sc / 32) * 32);
    const c = document.createElement('canvas'); c.width = W; c.height = H;
    const x = c.getContext('2d', { willReadFrequently: true }); x.drawImage(src, 0, 0, W, H);
    const out = await det.run({ [det.inputNames[0]]: toTensor(x, W, H) });
    const map = out[det.outputNames[0]], mw = map.dims[3], mh = map.dims[2], p = map.data;
    const on = new Uint8Array(mw * mh); for (let i = 0; i < on.length; i++) on[i] = p[i] > 0.3 ? 1 : 0;
    const seen = new Int32Array(mw * mh), boxes = [], stack = [];
    for (let i = 0; i < on.length; i++) {
      if (!on[i] || seen[i]) continue;
      let x0 = mw, y0 = mh, x1 = 0, y1 = 0, cnt = 0, sum = 0; stack.push(i); seen[i] = 1;
      while (stack.length) {
        const k = stack.pop(), kx = k % mw, ky = (k / mw) | 0; cnt++; sum += p[k];
        if (kx < x0) x0 = kx; if (kx > x1) x1 = kx; if (ky < y0) y0 = ky; if (ky > y1) y1 = ky;
        const nb = [k - 1, k + 1, k - mw, k + mw];
        for (let j = 0; j < 4; j++) { const q = nb[j]; if (q < 0 || q >= on.length) continue; if ((j === 0 && kx === 0) || (j === 1 && kx === mw - 1)) continue; if (on[q] && !seen[q]) { seen[q] = 1; stack.push(q); } }
      }
      const bw = x1 - x0 + 1, bh = y1 - y0 + 1;
      if (Math.min(bw, bh) < 3 || sum / cnt < 0.5) continue;
      const d = (bw * bh * 1.5) / (2 * (bw + bh)); // expand the shrunk text kernel back out
      const sx = src.width / mw, sy = src.height / mh;
      boxes.push({ x: Math.max(0, (x0 - d) * sx), y: Math.max(0, (y0 - d) * sy), w: Math.min(src.width, (x1 + 1 + d) * sx) - Math.max(0, (x0 - d) * sx), h: Math.min(src.height, (y1 + 1 + d) * sy) - Math.max(0, (y0 - d) * sy) });
    }
    return boxes;
  }

  async function readBox(src, b) {
    const H = 48, W = Math.max(16, Math.min(1600, Math.round(H * b.w / b.h)));
    const c = document.createElement('canvas'); c.width = W; c.height = H;
    const x = c.getContext('2d', { willReadFrequently: true }); x.imageSmoothingQuality = 'high';
    x.drawImage(src, b.x, b.y, b.w, b.h, 0, 0, W, H);
    const out = await rec.run({ [rec.inputNames[0]]: toTensor(x, W, H) });
    const o = out[rec.outputNames[0]], T = o.dims[1], C = o.dims[2], d = o.data;
    let text = '', last = 0, conf = 0, n = 0;
    for (let t = 0; t < T; t++) {
      let bi = 0, bv = -Infinity; for (let k = 0; k < C; k++) { const v = d[t * C + k]; if (v > bv) { bv = v; bi = k; } }
      if (bi !== 0 && bi !== last) { text += DICT[bi - 1] || ''; conf += bv; n++; }
      last = bi;
    }
    return { text: text.trim(), score: n ? conf / n : 0 };
  }

  // Read every text box on the image. Small screenshots are enlarged first: it helps tiny UI text.
  async function read(img, onProg) {
    onProg = onProg || (() => {});
    await load(onProg);
    const scale = img.width < 1300 ? 2 : 1, src = document.createElement('canvas');
    src.width = Math.round(img.width * scale); src.height = Math.round(img.height * scale);
    const sx = src.getContext('2d'); sx.imageSmoothingQuality = 'high'; sx.drawImage(img, 0, 0, src.width, src.height);
    onProg('Finding text on the screen', 0.88);
    const boxes = await findBoxes(src), out = [];
    for (let i = 0; i < boxes.length; i++) {
      if (i % 4 === 0) onProg('Reading text ' + (i + 1) + ' of ' + boxes.length, 0.9 + 0.1 * i / boxes.length);
      const r = await readBox(src, boxes[i]);
      if (r.text) out.push({ text: r.text, score: r.score, x: boxes[i].x / scale, y: boxes[i].y / scale, w: boxes[i].w / scale, h: boxes[i].h / scale });
    }
    return out;
  }
  // Read the text inside a box the player drew (source pixels): enlarge it, find the text in it, read each piece.
  async function readLine(img, sx, sy, sw, sh, onProg) {
    await load(onProg || (() => {}));
    const pad = Math.max(4, sh * 0.25), f = Math.max(1, Math.min(8, 160 / (sh + pad * 2))), c = document.createElement('canvas');
    c.width = Math.round((sw + pad * 2) * f); c.height = Math.round((sh + pad * 2) * f);
    const x = c.getContext('2d'); x.imageSmoothingQuality = 'high';
    x.drawImage(img, sx - pad, sy - pad, sw + pad * 2, sh + pad * 2, 0, 0, c.width, c.height);
    const boxes = (await findBoxes(c)).sort((a, b) => a.x - b.x), parts = [];
    for (const bx of boxes) { const r = await readBox(c, bx); if (r.text) parts.push(r); }
    const whole = await readBox(c, { x: 0, y: 0, w: c.width, h: c.height });
    return { parts, whole, text: parts.length ? parts.map(p => p.text).join(' ') : whole.text };
  }
  self.PaddleRead = { load, read, readLine };
})();
