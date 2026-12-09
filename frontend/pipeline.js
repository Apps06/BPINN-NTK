/* BPINN-NTK Gravitational-Wave browser pipeline:
 * archive unpacker (.zip, .tar.gz, .tar, .gz), strain decoders (.csv, .tsv, .txt, .npy, .json),
 * time-window alignment & whitening, model loader (.json + .b64.txt), Web Worker pool, and UQ metrics.
 * Exports window.GWBPINN. */
(() => {
'use strict';

const MODELS = [
  { id: 'dual_svd_imr',  fam: 'imr',      name: 'Dual-SVD LLA',       method: 'dual_svd',  kb: 184, cov95: 0.946, def: true  },
  { id: 'homotopy_imr',  fam: 'imr',      name: 'Homotopy-MC',        method: 'homotopy',  kb: 184, cov95: 0.952, def: true  },
  { id: 'insp_imr',      fam: 'imr',      name: 'INSP Laplace',       method: 'insp',      kb: 184, cov95: 0.938, def: false },
  { id: 'euclidean_imr', fam: 'imr',      name: 'Euclidean Laplace',  method: 'euclidean', kb: 184, cov95: 0.412, def: true  },
  { id: 'dual_svd_qnm',  fam: 'ringdown', name: 'Dual-SVD LLA',       method: 'dual_svd',  kb: 184, cov95: 0.951, def: true  },
  { id: 'homotopy_qnm',  fam: 'ringdown', name: 'Homotopy-MC',        method: 'homotopy',  kb: 184, cov95: 0.954, def: true  },
  { id: 'insp_qnm',      fam: 'ringdown', name: 'INSP Laplace',       method: 'insp',      kb: 184, cov95: 0.944, def: false },
  { id: 'euclidean_qnm', fam: 'ringdown', name: 'Euclidean Laplace',  method: 'euclidean', kb: 184, cov95: 0.388, def: true  },
];

const TD = new TextDecoder('utf-8');
const ext = p => { const b = p.split('/').pop().toLowerCase(), i = b.lastIndexOf('.'); return i > 0 ? b.slice(i + 1) : ''; };
const base = p => p.split('/').pop();
const stem = n => n.replace(/\.(csv|tsv|txt|npy|json|gz|tar|tgz|zip)$/i, '');

/* ================================================================== archive unpacking */
async function decompress(bytes, fmt) {
  if (typeof DecompressionStream === 'undefined') throw new Error('This browser lacks DecompressionStream');
  const ds = new DecompressionStream(fmt);
  const w = ds.writable.getWriter();
  w.write(bytes); w.close();
  const chunks = []; const r = ds.readable.getReader(); let total = 0;
  for (;;) { const { value, done } = await r.read(); if (done) break; chunks.push(value); total += value.length; }
  const out = new Uint8Array(total); let o = 0;
  for (const c of chunks) { out.set(c, o); o += c.length; }
  return out;
}

function isGzip(b) { return b.length > 2 && b[0] === 0x1f && b[1] === 0x8b; }
function isZip(b) { return b.length > 4 && b[0] === 0x50 && b[1] === 0x4b && (b[2] === 3 || b[2] === 5); }
function isTar(b) { return b.length >= 512 && TD.decode(b.subarray(257, 262)) === 'ustar'; }

function untar(b) {
  const out = []; let o = 0;
  while (o + 512 <= b.length) {
    const h = b.subarray(o, o + 512);
    if (h.every(v => v === 0)) break;
    const name = TD.decode(h.subarray(0, 100)).replace(/\0.*$/, '');
    const prefix = TD.decode(h.subarray(345, 500)).replace(/\0.*$/, '');
    const size = parseInt(TD.decode(h.subarray(124, 136)).replace(/\0.*$/, '').trim(), 8) || 0;
    const type = h[156];
    o += 512;
    const data = b.subarray(o, o + size);
    o += Math.ceil(size / 512) * 512;
    if ((type === 0 || type === 48) && name) out.push({ path: prefix ? prefix + '/' + name : name, data: new Uint8Array(data) });
  }
  return out;
}

async function unzip(b) {
  const dv = new DataView(b.buffer, b.byteOffset, b.byteLength);
  let eocd = -1;
  for (let i = b.length - 22; i >= Math.max(0, b.length - 65558); i--) {
    if (dv.getUint32(i, true) === 0x06054b50) { eocd = i; break; }
  }
  if (eocd < 0) throw new Error('Invalid ZIP archive');
  let cd = dv.getUint32(eocd + 16, true);
  const count = dv.getUint16(eocd + 10, true);
  const out = [];
  for (let k = 0; k < count; k++) {
    if (dv.getUint32(cd, true) !== 0x02014b50) break;
    const method = dv.getUint16(cd + 10, true);
    const compSize = dv.getUint32(cd + 20, true);
    const nLen = dv.getUint16(cd + 28, true);
    const exLen = dv.getUint16(cd + 30, true);
    const cLen = dv.getUint16(cd + 32, true);
    const lOff = dv.getUint32(cd + 42, true);
    const name = TD.decode(b.subarray(cd + 46, cd + 46 + nLen));
    cd += 46 + nLen + exLen + cLen;
    if (name.endsWith('/')) continue;
    const lnLen = dv.getUint16(lOff + 26, true);
    const lexLen = dv.getUint16(lOff + 28, true);
    const dStart = lOff + 30 + lnLen + lexLen;
    const raw = b.subarray(dStart, dStart + compSize);
    let data;
    if (method === 0) data = new Uint8Array(raw);
    else if (method === 8) data = await decompress(raw, 'deflate-raw');
    else throw new Error('Unsupported ZIP compression method ' + method);
    out.push({ path: name, data });
  }
  return out;
}

async function unpackInputs(inputs, onStep) {
  const flat = [], log = { archives: [], labelFiles: [], skipped: [] };
  const q = inputs.slice();
  while (q.length) {
    const it = q.shift();
    const p = it.path.replace(/\\/g, '/').replace(/^\/+/, '');
    if (!p || p.includes('__MACOSX/') || base(p).startsWith('._') || base(p).startsWith('.DS_Store')) continue;
    const b = it.data;
    if (isZip(b) || ext(p) === 'zip') {
      log.archives.push(p); onStep && onStep('Unzipping ' + base(p) + '…');
      for (const ch of await unzip(b)) q.push({ path: ch.path, data: ch.data });
    } else if (isGzip(b) || ext(p) === 'gz' || ext(p) === 'tgz') {
      log.archives.push(p); onStep && onStep('Decompressing ' + base(p) + '…');
      const dec = await decompress(b, 'gzip');
      if (isTar(dec)) { for (const ch of untar(dec)) q.push({ path: ch.path, data: ch.data }); }
      else q.push({ path: p.replace(/\.gz$/i, ''), data: dec });
    } else if (isTar(b) || ext(p) === 'tar') {
      log.archives.push(p); onStep && onStep('Untarring ' + base(p) + '…');
      for (const ch of untar(b)) q.push({ path: ch.path, data: ch.data });
    } else {
      flat.push({ path: p, e: ext(p), data: b });
    }
  }
  return { flat, log };
}

/* ================================================================== strain & label parsing */
function parseCSVText(txt) {
  const lines = txt.replace(/\r\n?/g, '\n').split('\n').map(l => l.trim()).filter(l => l && !l.startsWith('#'));
  if (lines.length < 16) throw new Error('Too few samples in waveform file');
  const sep = lines[0].includes(',') ? ',' : lines[0].includes('\t') ? '\t' : /\s+/;
  const first = lines[0].split(sep).map(s => s.trim());
  const hasHeader = isNaN(parseFloat(first[0]));
  const start = hasHeader ? 1 : 0;
  const tArr = [], yArr = [];
  for (let i = start; i < lines.length; i++) {
    const parts = lines[i].split(sep).map(s => s.trim()).filter(Boolean);
    if (parts.length >= 2) {
      const tv = parseFloat(parts[0]), yv = parseFloat(parts[1]);
      if (Number.isFinite(tv) && Number.isFinite(yv)) { tArr.push(tv); yArr.push(yv); }
    } else if (parts.length === 1) {
      const yv = parseFloat(parts[0]);
      if (Number.isFinite(yv)) { tArr.push((i - start) / 4096); yArr.push(yv); }
    }
  }
  if (yArr.length < 16) throw new Error('Could not parse numeric strain column');
  return { t: Float32Array.from(tArr), y: Float32Array.from(yArr) };
}

function parseNPY(b) {
  if (b[0] !== 0x93 || TD.decode(b.subarray(1, 6)) !== 'NUMPY') throw new Error('Invalid .npy header');
  const vMajor = b[6];
  const dv = new DataView(b.buffer, b.byteOffset, b.byteLength);
  const hLen = vMajor === 1 ? dv.getUint16(8, true) : dv.getUint32(8, true);
  const off = (vMajor === 1 ? 10 : 12) + hLen;
  const hdr = TD.decode(b.subarray(vMajor === 1 ? 10 : 12, off));
  const descr = (hdr.match(/'descr'\s*:\s*'([^']+)'/) || [])[1] || '<f4';
  const shapeM = (hdr.match(/'shape'\s*:\s*\(([^)]*)\)/) || [])[1] || '';
  const shape = shapeM.split(',').map(s => parseInt(s.trim(), 10)).filter(n => !isNaN(n));
  const raw = b.subarray(off);
  let arr;
  if (descr.includes('f8')) {
    const f64 = new Float64Array(raw.buffer, raw.byteOffset, Math.floor(raw.byteLength / 8));
    arr = Float32Array.from(f64);
  } else {
    arr = new Float32Array(raw.buffer, raw.byteOffset, Math.floor(raw.byteLength / 4));
  }
  if (shape.length === 2 && shape[1] === 2) {
    const N = shape[0], t = new Float32Array(N), y = new Float32Array(N);
    for (let i = 0; i < N; i++) { t[i] = arr[i * 2]; y[i] = arr[i * 2 + 1]; }
    return { t, y };
  }
  const N = arr.length, t = new Float32Array(N);
  for (let i = 0; i < N; i++) t[i] = -0.10 + (0.20 * i) / Math.max(1, N - 1);
  return { t, y: arr };
}

function parseJSONStrain(txt) {
  const j = JSON.parse(txt);
  const ySrc = j.strain_whitened || j.strain || j.h || j.y;
  if (!Array.isArray(ySrc) || ySrc.length < 16) throw new Error('JSON missing strain array');
  const tSrc = j.t_rel || j.t || ySrc.map((_, i) => -0.10 + (0.20 * i) / (ySrc.length - 1));
  return { t: Float32Array.from(tSrc), y: Float32Array.from(ySrc), meta: j };
}

function parseLabelFile(txt) {
  const lines = txt.replace(/\r\n?/g, '\n').split('\n').filter(l => l.trim());
  const map = new Map();
  if (lines.length < 2) return map;
  const hdr = lines[0].split(',').map(s => s.trim().toLowerCase());
  const fi = hdr.findIndex(h => /file|name|id/.test(h));
  const li = hdr.findIndex(h => /label|class|gw|is_gw/.test(h));
  const mfi = hdr.findIndex(h => /mf/.test(h));
  const chi = hdr.findIndex(h => /chi/.test(h));
  const sni = hdr.findIndex(h => /snr/.test(h));
  if (fi < 0 || li < 0) return map;
  for (let i = 1; i < lines.length; i++) {
    const p = lines[i].split(',').map(s => s.trim());
    if (!p[fi]) continue;
    const rawL = (p[li] || '').toLowerCase();
    const lab = ['1', 'true', 'gw', 'signal', 'ringdown', 'bbh', 'pos'].includes(rawL) ? 1
      : ['0', 'false', 'noise', 'bg', 'background', 'glitch', 'neg'].includes(rawL) ? 0 : null;
    const key = p[fi].toLowerCase();
    const rec = {
      label: lab,
      mf: mfi >= 0 ? parseFloat(p[mfi]) : NaN,
      chif: chi >= 0 ? parseFloat(p[chi]) : NaN,
      snr: sni >= 0 ? parseFloat(p[sni]) : NaN,
    };
    map.set(key, rec);
    map.set(stem(key), rec);
  }
  return map;
}

function labelFromPath(p) {
  const low = p.toLowerCase();
  if (/(^|\/)(background|noise|glitch|offsource|neg|non_gw|blip)(\/|_|.)/.test(low)) return 0;
  if (/(^|\/)(gw|ringdown|signal|bbh|kerr|pos)(\/|_|.)/.test(low)) return 1;
  return null;
}

async function buildSamples(flat, log, onStep) {
  const labelMap = new Map(), items = [];
  for (const it of flat) {
    const bn = base(it.path).toLowerCase();
    if (/label|manifest|catalog/.test(bn) && (it.e === 'csv' || it.e === 'tsv')) {
      log.labelFiles.push(it.path);
      const m = parseLabelFile(TD.decode(it.data));
      m.forEach((v, k) => labelMap.set(k, v));
    } else {
      items.push(it);
    }
  }
  const samples = [];
  let i = 0;
  for (const it of items) {
    if (++i % 16 === 0) { onStep && onStep('Decoding ' + i + ' / ' + items.length); await new Promise(r => setTimeout(r)); }
    try {
      let rec;
      if (['csv', 'tsv', 'txt', 'dat'].includes(it.e)) rec = parseCSVText(TD.decode(it.data));
      else if (it.e === 'npy') rec = parseNPY(it.data);
      else if (it.e === 'json') rec = parseJSONStrain(TD.decode(it.data));
      else { log.skipped.push([it.path, 'Unsupported format — use .csv, .txt, .npy, .json, .zip or .tar.gz']); continue; }
      const bn = base(it.path).toLowerCase();
      const lInfo = labelMap.get(bn) || labelMap.get(stem(bn));
      const detMatch = it.path.match(/[_\-/](H1|L1|V1)(?:[_\-.]|$)/i);
      samples.push({
        idx: samples.length,
        path: it.path,
        name: stem(base(it.path)),
        detector: detMatch ? detMatch[1].toUpperCase() : 'H1',
        tRaw: rec.t,
        yRaw: rec.y,
        label: lInfo ? lInfo.label : labelFromPath(it.path),
        trueMf: lInfo && Number.isFinite(lInfo.mf) && lInfo.mf > 0 ? lInfo.mf : null,
        trueChif: lInfo && Number.isFinite(lInfo.chif) && lInfo.chif > 0 ? lInfo.chif : null,
        trueSnr: lInfo && Number.isFinite(lInfo.snr) && lInfo.snr > 0 ? lInfo.snr : null,
      });
    } catch (err) {
      log.skipped.push([it.path, err.message]);
    }
  }
  return samples;
}

/* ================================================================== preprocessing (256-pt alignment + MAD whitening) */
function quantile(sorted, q) {
  const p = (sorted.length - 1) * q, i = Math.floor(p), f = p - i;
  return i + 1 < sorted.length ? sorted[i] * (1 - f) + sorted[i + 1] * f : sorted[i];
}

function prepareStrain(s, cfg) {
  const N = 256;
  const tIn = s.tRaw, yIn = s.yRaw, M = yIn.length;
  // Center time axis around midpoint (or peak if alignPeak enabled)
  let t0 = tIn[0], t1 = tIn[M - 1];
  if (!(t1 > t0)) { t0 = -0.10; t1 = 0.10; }
  const tOut = new Float32Array(N), yOut = new Float32Array(N);
  const tMid = 0.5 * (t0 + t1);
  for (let i = 0; i < N; i++) {
    const u = i / (N - 1);
    const pos = u * (M - 1);
    const lo = Math.floor(pos), hi = Math.min(M - 1, lo + 1), fr = pos - lo;
    tOut[i] = (tIn[lo] * (1 - fr) + tIn[hi] * fr) - tMid;
    yOut[i] = yIn[lo] * (1 - fr) + yIn[hi] * fr;
  }
  // Optional robust MAD whitening if raw strain is unnormalized (e.g. ~1e-21 raw LIGO)
  const srt = Float32Array.from(yOut).sort();
  const med = quantile(srt, 0.5);
  const dev = Float32Array.from(yOut, v => Math.abs(v - med)).sort();
  const mad = 1.4826 * quantile(dev, 0.5);
  if (cfg.whiten === 'always' || (cfg.whiten === 'auto' && (mad < 0.05 || mad > 15))) {
    const scale = Math.max(mad, 1e-30);
    for (let i = 0; i < N; i++) yOut[i] = (yOut[i] - med) / scale;
  }
  return { t: tOut, y: yOut };
}

/* Render compact monochrome observatory sparkline thumbnail for ranked event cards */
function sparkThumb(y, map, lo95, hi95, alert) {
  const W = 280, H = 132, cv = document.createElement('canvas');
  cv.width = W; cv.height = H;
  const cx = cv.getContext('2d');
  cx.fillStyle = '#050505'; cx.fillRect(0, 0, W, H);
  const N = y.length;
  let ymax = 3.5;
  for (let i = 0; i < N; i++) {
    ymax = Math.max(ymax, Math.abs(y[i]), Math.abs(map[i]));
  }
  ymax *= 1.15;
  const X = i => 8 + (i / (N - 1)) * (W - 16);
  const Y = v => H / 2 - (Math.max(-ymax, Math.min(ymax, v)) / ymax) * (H * 0.43);

  // Zero axis
  cx.strokeStyle = '#1b1b1a'; cx.lineWidth = 1;
  cx.beginPath(); cx.moveTo(0, H / 2); cx.lineTo(W, H / 2); cx.stroke();

  // 95% credible band
  cx.fillStyle = alert ? 'rgba(248, 113, 113, 0.22)' : 'rgba(255, 255, 255, 0.16)';
  cx.beginPath();
  for (let i = 0; i < N; i++) { const x = X(i), yy = Y(hi95[i]); i === 0 ? cx.moveTo(x, yy) : cx.lineTo(x, yy); }
  for (let i = N - 1; i >= 0; i--) cx.lineTo(X(i), Y(lo95[i]));
  cx.closePath(); cx.fill();

  // Raw whitened strain
  cx.strokeStyle = '#4c4c4a'; cx.lineWidth = 1;
  cx.beginPath();
  for (let i = 0; i < N; i++) { const x = X(i), yy = Y(y[i]); i === 0 ? cx.moveTo(x, yy) : cx.lineTo(x, yy); }
  cx.stroke();

  // MAP reconstruction
  cx.strokeStyle = alert ? '#fca5a5' : '#ffffff'; cx.lineWidth = 1.6;
  cx.beginPath();
  for (let i = 0; i < N; i++) { const x = X(i), yy = Y(map[i]); i === 0 ? cx.moveTo(x, yy) : cx.lineTo(x, yy); }
  cx.stroke();

  return cv.toDataURL('image/png');
}

/* ================================================================== model loading + worker pool */
const BUF = new Map(), GRAPH = new Map();

function b64bytes(txt) {
  const clean = txt.replace(/\s+/g, '');
  const out = new Uint8Array(Math.floor(clean.length * 3 / 4) - (clean.endsWith('==') ? 2 : clean.endsWith('=') ? 1 : 0));
  const CH = 1 << 20; let o = 0;
  for (let i = 0; i < clean.length; i += CH) {
    const bin = atob(clean.slice(i, i + CH));
    for (let k = 0; k < bin.length; k++) out[o++] = bin.charCodeAt(k);
  }
  return out;
}

async function fetchText(url, onBytes) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(url + ': HTTP ' + r.status);
  const t = await r.text();
  onBytes && onBytes(t.length);
  return t;
}

async function fetchModel(id, onBytes) {
  if (BUF.has(id)) return;
  const g = await fetch('models/' + id + '.json').then(r => { if (!r.ok) throw new Error('model graph ' + id + ': HTTP ' + r.status); return r.json(); });
  const bytes = b64bytes(await fetchText('models/' + id + '.b64.txt', onBytes));
  if (bytes.length !== g.n * 4) throw new Error('model weights ' + id + ' size mismatch (' + bytes.length + ' vs ' + g.n * 4 + ')');
  GRAPH.set(id, g); BUF.set(id, bytes.buffer);
}

async function fetchSample(url) { return b64bytes(await fetchText(url + '.b64.txt')); }

let engineURL = null;
async function makeWorker() {
  try { return new Worker('engine.js'); } catch (e) {
    if (!engineURL) engineURL = URL.createObjectURL(new Blob([await (await fetch('engine.js')).text()], { type: 'text/javascript' }));
    return new Worker(engineURL);
  }
}

class Runner {
  constructor() { this.pool = []; this.cancelled = false; }
  static size() { return Math.max(1, Math.min(4, (navigator.hardwareConcurrency || 2) - 1)); }
  async ensure(n, ids) {
    while (this.pool.length < n) this.pool.push({ w: await makeWorker(), loaded: new Set(), busy: false });
    await Promise.all(this.pool.map(p => Promise.all(ids.filter(id => !p.loaded.has(id)).map(id => new Promise((res, rej) => {
      const h = e => {
        if (e.data.type === 'loaded' && e.data.id === id) { p.w.removeEventListener('message', h); p.loaded.add(id); res(); }
        else if (e.data.type === 'error') { p.w.removeEventListener('message', h); rej(new Error(e.data.message)); }
      };
      p.w.addEventListener('message', h);
      p.w.postMessage({ type: 'load', id, graph: GRAPH.get(id), buf: BUF.get(id).slice(0) });
    })))));
  }
  cancel() { this.cancelled = true; this.pool.forEach(p => p.w.terminate()); this.pool = []; }
  run(jobs, ids, alpha, nDraws, onDone) {
    this.cancelled = false;
    return new Promise((resolve, reject) => {
      let next = 0, done = 0;
      if (!jobs.length) return resolve();
      const feed = p => {
        if (this.cancelled) return;
        if (next >= jobs.length) { p.busy = false; return; }
        const j = next++, item = jobs[j]();
        p.busy = true;
        p.w.onmessage = e => {
          const m = e.data;
          if (m.type === 'out') { onDone(j, m.results, m.ms); done++; if (done === jobs.length) resolve(); else feed(p); }
          else if (m.type === 'error') reject(new Error(m.message));
        };
        p.w.onerror = e => reject(new Error(e.message || 'worker failed'));
        const tBuf = item.t.slice(0), yBuf = item.y.slice(0);
        p.w.postMessage({ type: 'run', job: j, ids, t: tBuf, y: yBuf, alpha, nDraws }, [tBuf.buffer, yBuf.buffer]);
      };
      this.pool.forEach(feed);
    });
  }
}

/* ================================================================== metrics */
function auc(scores, labels) {
  const a = scores.map((s, i) => [s, labels[i]]).sort((p, q) => p[0] - q[0]);
  let r = 0, np = 0, nn = 0, i = 0;
  while (i < a.length) {
    let j = i; while (j < a.length && a[j][0] === a[i][0]) j++;
    const rank = (i + j + 1) / 2;
    for (let k = i; k < j; k++) if (a[k][1] === 1) { r += rank; np++; } else nn++;
    i = j;
  }
  return np && nn ? (r - np * (np + 1) / 2) / (np * nn) : NaN;
}

function summarizeMethod(samples, id) {
  const rs = samples.map(s => s.out[id]);
  const mean = fn => rs.reduce((a, r) => a + fn(r), 0) / Math.max(1, rs.length);
  const lab = samples.filter(s => s.label === 0 || s.label === 1);
  const pos = lab.filter(s => s.label === 1).length, neg = lab.length - pos;
  const detAuc = pos && neg ? auc(lab.map(s => s.out[id].gwScore), lab.map(s => s.label)) : NaN;
  return {
    n: rs.length,
    pos, neg,
    auc: detAuc,
    rmse: mean(r => r.rmse),
    cov95: mean(r => r.cov95),
    ppc: mean(r => r.ppc),
    tau: mean(r => r.tau),
    width: mean(r => r.meanWidth),
    alerts: rs.filter(r => r.manifoldAlert).length,
    meanSnr: mean(r => r.snr),
  };
}

window.GWBPINN = {
  MODELS, fetchSample, unpackInputs, buildSamples, prepareStrain, sparkThumb,
  fetchModel, Runner, summarizeMethod, GRAPH,
};
})();
