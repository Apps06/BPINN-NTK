/**
 * Zero-dependency automated integration test suite for the Gravitational Waves
 * BPINN-NTK frontend (pipeline.js, engine.js, models/*, samples/*, index.html).
 *
 * Run: node scripts/test_frontend.mjs
 */
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { fileURLToPath } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const FRONT = path.join(ROOT, 'frontend');

let passed = 0;
function check(name, fn) {
  try {
    fn();
    console.log('PASS ', name);
    passed++;
  } catch (err) {
    console.error('FAIL ', name, '\n  ', err.message);
    process.exitCode = 1;
  }
}

async function checkAsync(name, fn) {
  try {
    await fn();
    console.log('PASS ', name);
    passed++;
  } catch (err) {
    console.error('FAIL ', name, '\n  ', err.message);
    process.exitCode = 1;
  }
}

// ---------------------------------------------------------------------------
// 1. Load pipeline.js in a minimal browser-like VM context
// ---------------------------------------------------------------------------
const pipeCtx = {
  window: {},
  TextDecoder,
  DecompressionStream,
  Uint8Array, Float32Array, Float64Array, DataView, ArrayBuffer, Map, Set, Math, Number, JSON,
  atob: s => Buffer.from(s, 'base64').toString('binary'),
  setTimeout,
  console,
  navigator: { hardwareConcurrency: 4 },
};
vm.runInNewContext(fs.readFileSync(path.join(FRONT, 'pipeline.js'), 'utf8'), pipeCtx, { filename: 'pipeline.js' });
const GW = pipeCtx.window.GWBPINN;

// ---------------------------------------------------------------------------
// 2. Load engine.js in a minimal Web Worker VM context
// ---------------------------------------------------------------------------
function makeEngineHarness() {
  const messages = [];
  const ctx = {
    self: {},
    performance: { now: () => performance.now() },
    console,
  };
  ctx.self.postMessage = msg => messages.push(msg);
  vm.runInNewContext(fs.readFileSync(path.join(FRONT, 'engine.js'), 'utf8'), ctx, { filename: 'engine.js' });
  return {
    send(msg) {
      messages.length = 0;
      ctx.self.onmessage({ data: msg });
      const res = messages[messages.length - 1];
      if (!res) throw new Error('No response from engine.js');
      if (res.type === 'error') throw new Error('Worker error: ' + res.message);
      return res;
    },
  };
}

// ---------------------------------------------------------------------------
// 3. Test Archive Unpacking & Sample Building
// ---------------------------------------------------------------------------
let ligoSamples = [], kerrSamples = [];

await checkAsync('Unpack real LIGO/Virgo GWOSC .zip archive (18 windows + labels)', async () => {
  const b64 = fs.readFileSync(path.join(FRONT, 'samples', 'ligo_gwosc_events.zip.b64.txt'), 'utf8');
  const bytes = new Uint8Array(Buffer.from(b64.replace(/\s+/g, ''), 'base64'));
  const { flat, log } = await GW.unpackInputs([{ path: 'ligo_gwosc_events.zip', data: bytes }]);
  ligoSamples = await GW.buildSamples(flat, log);
  assert.equal(ligoSamples.length, 18, `Expected 18 LIGO/Virgo windows, got ${ligoSamples.length}`);
  assert.equal(log.skipped.length, 0, `Unexpected skipped files: ${JSON.stringify(log.skipped)}`);
  const v1 = ligoSamples.find(s => s.detector === 'V1');
  assert.ok(v1, 'Expected Virgo V1 window for GW170814');
  const gw150914 = ligoSamples.find(s => s.name === 'GW150914_H1');
  assert.ok(gw150914 && gw150914.trueMf === 63.1 && gw150914.trueChif === 0.69, 'Expected parsed LVK catalog labels');
});

await checkAsync('Unpack Kerr Ringdown Suite .tar.gz archive (24 waveforms)', async () => {
  const b64 = fs.readFileSync(path.join(FRONT, 'samples', 'kerr_ringdown_suite.tar.gz.b64.txt'), 'utf8');
  const bytes = new Uint8Array(Buffer.from(b64.replace(/\s+/g, ''), 'base64'));
  const { flat, log } = await GW.unpackInputs([{ path: 'kerr_ringdown_suite.tar.gz', data: bytes }]);
  kerrSamples = await GW.buildSamples(flat, log);
  assert.equal(kerrSamples.length, 24, `Expected 24 Kerr waveforms, got ${kerrSamples.length}`);
  assert.equal(kerrSamples.filter(s => s.label === 1).length, 16);
  assert.equal(kerrSamples.filter(s => s.label === 0).length, 8);
});

// ---------------------------------------------------------------------------
// 4. Test FFT Spectral Whitening + Bandpass & alignPeak
// ---------------------------------------------------------------------------
check('Radix-2 FFT whitening removes seismic drift and recovers 150 Hz GW signal', () => {
  const N = 1024, fsHz = 4096;
  const t = new Float32Array(N), y = new Float32Array(N);
  for (let i = 0; i < N; i++) {
    t[i] = i / fsHz;
    // Huge 4 Hz seismic noise (~1e-19) + faint 150 Hz GW burst (~2e-21)
    const burst = Math.exp(-Math.pow((t[i] - 0.125) / 0.015, 2)) * Math.cos(2 * Math.PI * 150 * t[i]);
    y[i] = 1e-19 * Math.sin(2 * Math.PI * 4 * t[i]) + 2e-21 * burst;
  }
  const prep = GW.prepareStrain({ tRaw: t, yRaw: y }, { whiten: 'auto', alignPeak: true });
  assert.equal(prep.t.length, 256);
  assert.equal(prep.y.length, 256);
  assert.ok(prep.y.every(Number.isFinite), 'FFT whitened strain has non-finite values');
  // Peak should be centered near index 128 (t ≈ 0) after alignPeak
  let pkI = 0, pkV = 0;
  for (let i = 0; i < 256; i++) { if (Math.abs(prep.y[i]) > pkV) { pkV = Math.abs(prep.y[i]); pkI = i; } }
  assert.ok(Math.abs(pkI - 128) <= 12, `Expected peak near center 128, got ${pkI}`);
  assert.ok(pkV > 3.0, `Expected high whitened peak SNR > 3, got ${pkV}`);
});

// ---------------------------------------------------------------------------
// 5. Load all 8 Exported Model Bundles & Verify Distinct INSP Weights + Inference
// ---------------------------------------------------------------------------
const engine = makeEngineHarness();
const modelIds = GW.MODELS.map(m => m.id);
const rawWeights = new Map();

check('All 8 exported model bundles match byte sizes and INSP has distinct weights', () => {
  for (const id of modelIds) {
    const graph = JSON.parse(fs.readFileSync(path.join(FRONT, 'models', `${id}.json`), 'utf8'));
    const b64 = fs.readFileSync(path.join(FRONT, 'models', `${id}.b64.txt`), 'utf8');
    const bytes = new Uint8Array(Buffer.from(b64.replace(/\s+/g, ''), 'base64'));
    assert.equal(bytes.length, graph.n * 4, `Byte length mismatch for ${id}`);
    const f32 = new Float32Array(bytes.buffer, bytes.byteOffset, graph.n);
    assert.ok(f32.every(Number.isFinite), `Non-finite weight in ${id}`);
    rawWeights.set(id, { graph, f32 });
    const resp = engine.send({ type: 'load', id, graph, buf: bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) });
    assert.equal(resp.type, 'loaded');
  }
  // Confirm INSP genuinely differs from Dual-SVD weights & has smaller kappa
  for (const fam of ['imr', 'qnm']) {
    const a = rawWeights.get(`dual_svd_${fam}`);
    const b = rawWeights.get(`insp_${fam}`);
    let diff2 = 0;
    for (let i = 0; i < 1000; i++) { const d = a.f32[i] - b.f32[i]; diff2 += d * d; }
    assert.ok(Math.sqrt(diff2) > 0.1, `INSP ${fam} weights should differ from base`);
    assert.ok(b.graph.kappa < a.graph.kappa, `INSP ${fam} kappa (${b.graph.kappa}) should be < base (${a.graph.kappa})`);
    assert.ok(a.graph.kappa > 1.0 && a.graph.alpha_star < 1.0, `Base ${fam} should have unclamped kappa > 1`);
  }
});

check('Real LIGO/Virgo GWOSC inference: off-manifold Euclidean alarm at alpha=1, on-manifold at alpha=0.001', () => {
  const imrIds = ['dual_svd_imr', 'homotopy_imr', 'insp_imr', 'euclidean_imr'];
  for (const s of ligoSamples) {
    s.prep = GW.prepareStrain(s, { whiten: 'none', alignPeak: false });
    const outNom = engine.send({ type: 'run', job: s.idx, ids: imrIds, t: s.prep.t, y: s.prep.y, alpha: 1.0, nDraws: 20 });
    s.out = outNom.results;
    for (const id of imrIds) {
      const r = s.out[id];
      assert.equal(r.draws.length, 5, 'Should return 5 sample trajectories');
      assert.ok(Number.isFinite(r.ppc) && Number.isFinite(r.cov95) && Number.isFinite(r.mf) && Number.isFinite(r.mfErr));
    }
  }
  const sumDual = GW.summarizeMethod(ligoSamples, 'dual_svd_imr');
  const sumHomo = GW.summarizeMethod(ligoSamples, 'homotopy_imr');
  const sumInsp = GW.summarizeMethod(ligoSamples, 'insp_imr');
  const sumEuc = GW.summarizeMethod(ligoSamples, 'euclidean_imr');
  console.log(`    LIGO @ α=1.0 | Dual-SVD: cov95=${sumDual.cov95.toFixed(3)} ppc=${sumDual.ppc.toFixed(2)}x auc=${sumDual.auc.toFixed(3)} | Homo ppc=${sumHomo.ppc.toFixed(2)}x | INSP ppc=${sumInsp.ppc.toFixed(2)}x | Euc ppc=${sumEuc.ppc.toFixed(2)}x`);
  assert.ok(sumEuc.ppc > 3.0 * sumDual.ppc, `Expected Euclidean PPC (${sumEuc.ppc}) >> Dual-SVD (${sumDual.ppc})`);
  assert.ok(sumHomo.ppc < sumEuc.ppc * 0.5, `Expected Homotopy-MC PPC (${sumHomo.ppc}) << Euclidean (${sumEuc.ppc})`);
  assert.ok(sumInsp.ppc < sumEuc.ppc, `Expected INSP PPC (${sumInsp.ppc}) < Euclidean (${sumEuc.ppc})`);
  assert.ok(sumDual.cov95 > 0.88 && sumDual.cov95 <= 0.99, `Expected calibrated cov95, got ${sumDual.cov95}`);
  assert.ok(sumDual.auc >= 0.80, `Expected real LIGO GW ROC-AUC >= 0.80, got ${sumDual.auc}`);

  // Inside validity radius alpha = 0.001 (tau < 1): Euclidean should stay on M_phys
  const gw0 = ligoSamples.find(s => s.name === 'GW150914_H1');
  const outLin = engine.send({ type: 'run', job: 0, ids: ['dual_svd_imr', 'euclidean_imr'], t: gw0.prep.t, y: gw0.prep.y, alpha: 0.001, nDraws: 20 });
  assert.ok(outLin.results.euclidean_imr.tau < 1.0, 'At alpha=0.001, tau must be < 1');
  assert.ok(outLin.results.euclidean_imr.ppc < 2.2, `At alpha=0.001, Euclidean PPC (${outLin.results.euclidean_imr.ppc}) should stay below alarm`);
});

check('Kerr Ringdown Suite inference: separates Kerr (2,2,0) ringdowns from blip glitches', () => {
  const qnmIds = ['dual_svd_qnm', 'homotopy_qnm', 'insp_qnm', 'euclidean_qnm'];
  for (const s of kerrSamples) {
    s.prep = GW.prepareStrain(s, { whiten: 'none', alignPeak: false });
    const outNom = engine.send({ type: 'run', job: s.idx, ids: qnmIds, t: s.prep.t, y: s.prep.y, alpha: 1.0, nDraws: 20 });
    s.out = outNom.results;
  }
  const sumDual = GW.summarizeMethod(kerrSamples, 'dual_svd_qnm');
  const sumHomo = GW.summarizeMethod(kerrSamples, 'homotopy_qnm');
  const sumInsp = GW.summarizeMethod(kerrSamples, 'insp_qnm');
  const sumEuc = GW.summarizeMethod(kerrSamples, 'euclidean_qnm');
  console.log(`    Kerr @ α=1.0 | Dual-SVD: cov95=${sumDual.cov95.toFixed(3)} ppc=${sumDual.ppc.toFixed(2)}x auc=${sumDual.auc.toFixed(3)} | Homo ppc=${sumHomo.ppc.toFixed(2)}x | INSP ppc=${sumInsp.ppc.toFixed(2)}x | Euc ppc=${sumEuc.ppc.toFixed(2)}x`);
  assert.ok(sumEuc.ppc > 3.0 * sumDual.ppc, `Expected Kerr Euclidean PPC (${sumEuc.ppc}) >> Dual-SVD (${sumDual.ppc})`);
  assert.ok(sumInsp.ppc < sumEuc.ppc, `Expected Kerr INSP PPC (${sumInsp.ppc}) < Euclidean (${sumEuc.ppc})`);
  assert.ok(sumDual.auc >= 0.80, `Expected Kerr ringdown vs glitch ROC-AUC >= 0.80, got ${sumDual.auc}`);
});

// ---------------------------------------------------------------------------
// 6. HTML Integrity & No Stale Paths / Duplicate IDs
// ---------------------------------------------------------------------------
check('frontend/index.html has zero duplicate IDs and zero stale script paths or terminology', () => {
  const html = fs.readFileSync(path.join(FRONT, 'index.html'), 'utf8');
  const ids = [...html.matchAll(/\bid="([^"]+)"/g)].map(m => m[1]);
  const seen = new Set(), dupes = [];
  for (const id of ids) { if (seen.has(id)) dupes.push(id); seen.add(id); }
  assert.deepEqual(dupes, [], `Duplicate HTML IDs found: ${dupes.join(', ')}`);
  for (const forbidden of ['bpinn/laplace.py', 'q1_q2_contraction.py', 'q4_ppc_diagnostic.py', 'Implicit Null-Space Prior']) {
    assert.ok(!html.includes(forbidden), `Forbidden stale string found in index.html: ${forbidden}`);
  }
});

console.log(`\n${passed} frontend integration checks completed.`);
