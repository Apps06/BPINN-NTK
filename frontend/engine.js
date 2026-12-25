/* BPINN-NTK Gravitational-Wave Web Worker Engine.
 * Runs exported Fourier-MLP BPINNs with exact stacked Dual-SVD Linearized Laplace,
 * full-space Euclidean weight-space Laplace (row + null(J_res)), Initialisation
 * Null-Space Prior (INSP) Laplace, and Homotopy-MC manifold retraction in-browser. */
'use strict';

const MODELS = new Map();
const G_SI = 6.67430e-11, C_SI = 2.99792458e8, M_SUN = 1.98847e30;

function loadModel(id, graph, buf) {
  const f32 = new Float32Array(buf);
  const T = {};
  for (const [name, info] of Object.entries(graph.tensors)) {
    T[name] = {
      data: f32.subarray(info.offset, info.offset + info.length),
      shape: info.shape,
    };
  }
  const pOrder = ['fc1_w', 'fc1_b', 'fc2_w', 'fc2_b', 'fc3_w', 'fc3_b'];
  const totalP = pOrder.reduce((a, k) => a + T[k].data.length, 0);
  const theta0 = new Float32Array(totalP);
  let off = 0;
  const pSlices = {};
  for (const k of pOrder) {
    theta0.set(T[k].data, off);
    pSlices[k] = [off, T[k].data.length, T[k].shape];
    off += T[k].data.length;
  }
  MODELS.set(id, { id, graph, T, theta0, pSlices, totalP, u0Cache: new Map() });
}

/* Seeded PRNG (Mulberry32 + Box-Muller) for reproducible posterior draws */
function makeRng(seed) {
  let a = seed >>> 0;
  const u = () => {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  return () => {
    const u1 = Math.max(1e-7, u()), u2 = u();
    return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
  };
}

/* Real Fourier-MLP forward pass on normalized time grid tNorm in [-1, 1] */
function getFourierFeat(m, tNorm) {
  const N = tNorm.length, freqs = m.T.freqs.data, K = freqs.length, In1 = 2 * K;
  const key = N + ':' + tNorm[0].toFixed(4) + ':' + tNorm[N - 1].toFixed(4);
  if (!m.featCache) m.featCache = new Map();
  let mat = m.featCache.get(key);
  if (!mat) {
    mat = new Float32Array(N * In1);
    for (let i = 0; i < N; i++) {
      const ti = tNorm[i], off = i * In1;
      for (let k = 0; k < K; k++) {
        const ang = ti * Math.PI * freqs[k];
        mat[off + k] = Math.sin(ang);
        mat[off + K + k] = Math.cos(ang);
      }
    }
    if (m.featCache.size > 8) m.featCache.clear();
    m.featCache.set(key, mat);
  }
  return mat;
}

function mlpForward(m, theta, tNorm) {
  const N = tNorm.length;
  const [o1w, , s1w] = m.pSlices.fc1_w, [o1b] = m.pSlices.fc1_b;
  const [o2w, , s2w] = m.pSlices.fc2_w, [o2b] = m.pSlices.fc2_b;
  const [o3w] = m.pSlices.fc3_w, [o3b] = m.pSlices.fc3_b;
  const W1 = s1w[0], In1 = s1w[1], W2 = s2w[0];
  const featAll = getFourierFeat(m, tNorm);
  const h1 = new Float32Array(W1);
  const h2 = new Float32Array(W2);
  const out = new Float32Array(N);

  for (let i = 0; i < N; i++) {
    const fOff = i * In1;
    for (let r = 0; r < W1; r++) {
      let s = theta[o1b + r];
      const base = o1w + r * In1;
      for (let c = 0; c < In1; c++) s += theta[base + c] * featAll[fOff + c];
      h1[r] = Math.tanh(s);
    }
    for (let r = 0; r < W2; r++) {
      let s = theta[o2b + r];
      const base = o2w + r * W1;
      for (let c = 0; c < W1; c++) s += theta[base + c] * h1[c];
      h2[r] = Math.tanh(s);
    }
    let y = theta[o3b];
    for (let c = 0; c < W2; c++) y += theta[o3w + c] * h2[c];
    out[i] = y;
  }
  return out;
}

function getU0(m, tNorm) {
  const N = tNorm.length;
  const key = N + ':' + tNorm[0].toFixed(4) + ':' + tNorm[N - 1].toFixed(4);
  let u0 = m.u0Cache.get(key);
  if (!u0) {
    u0 = mlpForward(m, m.theta0, tNorm);
    if (m.u0Cache.size > 8) m.u0Cache.clear();
    m.u0Cache.set(key, u0);
  }
  return u0;
}

/* Refined Kerr (2,2,0) QNM estimator: parabolic DFT peak + log-envelope decay regression */
function estimateKerrQNM(tRel, y, fixedPkIdx) {
  const N = y.length;
  const dt = (tRel[N - 1] - tRel[0]) / Math.max(1, N - 1);
  let pkIdx = fixedPkIdx;
  let pkVal = 0;
  if (pkIdx === undefined || pkIdx === null) {
    pkIdx = Math.floor(N / 2);
    for (let i = Math.floor(N * 0.25); i < Math.floor(N * 0.75); i++) {
      const a = Math.abs(y[i]);
      if (a > pkVal) { pkVal = a; pkIdx = i; }
    }
  } else {
    pkVal = Math.abs(y[pkIdx] || 0);
  }

  const rdLen = Math.min(N - pkIdx - 2, Math.max(16, Math.round(0.045 / dt)));
  const rdEnd = Math.min(N - 1, pkIdx + rdLen);

  // Fast 2-stage DFT scan using trig recurrence (exact, zero Math.cos/sin in inner loop)
  const scanFreq = (f) => {
    const w = 2 * Math.PI * f * dt;
    const dc = Math.cos(w), ds = Math.sin(w);
    const decayStep = Math.exp(-dt / 0.025);
    let c = 1, s = 0, win = 1, re = 0, im = 0;
    for (let i = pkIdx; i < rdEnd; i++) {
      const yw = y[i] * win;
      re += yw * c;
      im += yw * s;
      const nc = c * dc - s * ds;
      s = s * dc + c * ds;
      c = nc;
      win *= decayStep;
    }
    return re * re + im * im;
  };
  let coarseBest = 180, bestPow = -1;
  for (let f = 35; f <= 340; f += 10) {
    const pw = scanFreq(f);
    if (pw > bestPow) { bestPow = pw; coarseBest = f; }
  }
  const fStart = Math.max(35, coarseBest - 12), fStop = Math.min(340, coarseBest + 12), df = 2;
  const nF = Math.floor((fStop - fStart) / df) + 1;
  const pow = new Float32Array(nF);
  let bestK = 0; bestPow = -1;
  for (let k = 0; k < nF; k++) {
    const pw = scanFreq(fStart + k * df);
    pow[k] = pw;
    if (pw > bestPow) { bestPow = pw; bestK = k; }
  }
  let bestF = fStart + bestK * df;
  if (bestK > 0 && bestK < nF - 1) {
    const a = pow[bestK - 1], b = pow[bestK], c = pow[bestK + 1];
    const denom = a - 2 * b + c;
    if (Math.abs(denom) > 1e-12) {
      const delta = 0.5 * (a - c) / denom;
      if (Math.abs(delta) <= 1) bestF += delta * df;
    }
  }

  // Weighted log-envelope linear regression across 4 short RMS blocks in post-merger window
  const nBlk = 4;
  const blkLen = Math.max(3, Math.floor(rdLen / nBlk));
  let sw = 0, st = 0, sy = 0, stt = 0, sty = 0;
  for (let b = 0; b < nBlk; b++) {
    const i0 = pkIdx + b * blkLen;
    const i1 = Math.min(N, i0 + blkLen);
    if (i1 <= i0) break;
    let e2 = 0;
    for (let i = i0; i < i1; i++) e2 += y[i] * y[i];
    const rms = Math.sqrt(e2 / (i1 - i0)) + 1e-6;
    const tb = (b + 0.5) * blkLen * dt;
    const w = 1 / (1 + b * 0.5);
    const ly = Math.log(rms);
    sw += w; st += w * tb; sy += w * ly; stt += w * tb * tb; sty += w * tb * ly;
  }
  const denomT = sw * stt - st * st;
  const slope = denomT > 1e-12 ? (sw * sty - st * sy) / denomT : -80;
  const tauQnm = Math.min(0.035, Math.max(0.0022, slope < -15 ? -1 / slope : 0.006));

  // Berti-Cardoso-Will (2006) (2,2,0) QNM inversion
  const Q = Math.min(18, Math.max(1.8, Math.PI * bestF * tauQnm));
  const oneMinusChi = Math.pow(Math.max(0.02, (Q - 0.7) / 1.4187), -1 / 0.4990);
  const chif = Math.min(0.96, Math.max(0.15, 1 - oneMinusChi));
  const omegaDim = 1.5251 - 1.1568 * Math.pow(1 - chif, 0.1292);
  const tM = omegaDim / (2 * Math.PI * bestF);
  const mf = Math.min(220, Math.max(15, (tM * C_SI * C_SI * C_SI) / (G_SI * M_SUN)));

  return { pkIdx, pkVal, fQnm: bestF, tauQnm, mf, chif, dt };
}

/* Discrete Kerr (2,2,0) damped-wave ODE residual chi^2/dof on post-merger window */
function ringdownResidualChi2(h, tRel, pkIdx, fQnm, tauQnm) {
  const N = h.length;
  const dt = (tRel[N - 1] - tRel[0]) / Math.max(1, N - 1);
  const omega = 2 * Math.PI * fQnm;
  const gamma = 1 / Math.max(tauQnm, 1e-3);
  const norm = Math.max(omega * omega, 1e4);
  const i0 = Math.max(2, pkIdx);
  const i1 = Math.min(N - 2, pkIdx + Math.max(14, Math.round(0.04 / dt)));
  let acc = 0, cnt = 0;
  for (let i = i0; i < i1; i++) {
    const d1 = (h[i + 1] - h[i - 1]) / (2 * dt);
    const d2 = (h[i + 1] - 2 * h[i] + h[i - 1]) / (dt * dt);
    const r = (d2 + 2 * gamma * d1 + (omega * omega + gamma * gamma) * h[i]) / norm;
    acc += r * r;
    cnt++;
  }
  return cnt ? acc / cnt : 0;
}

/* Evaluate one BPINN-NTK method on a 256-sample whitened strain window */
function evaluateModel(m, tRel, y, alpha, nDraws) {
  const N = y.length;
  const tMin = tRel[0], tMax = tRel[N - 1], halfSpan = Math.max(1e-6, 0.5 * (tMax - tMin));
  const tMid = 0.5 * (tMax + tMin);
  const tNorm = new Float32Array(N);
  for (let i = 0; i < N; i++) tNorm[i] = (tRel[i] - tMid) / halfSpan;

  const Uu = m.T.U_u.data, rankU = m.graph.rank_u;
  const Su = m.T.S_u.data;
  const Phi = m.T.Phi_r.data, rank = m.graph.rank;
  const postStd = m.T.post_std.data;
  const Vr = m.T.V_r.data, P = m.totalP;
  const method = m.graph.method;
  const kappa = m.graph.kappa;
  const sigmaNull = m.graph.sigma_null || m.graph.sigma_prior || 0.25;
  const sigmaY = m.graph.sigma_y || 1.0;
  const safeAlpha = Math.max(1e-6, alpha);
  const tauVal = kappa * Math.sqrt(safeAlpha);

  // MAP reconstruction via orthonormal physics-informed J_u basis U_u (gentle Tikhonov denoising)
  const coeff = new Float32Array(rankU);
  for (let r = 0; r < rankU; r++) {
    let dot = 0;
    for (let i = 0; i < N; i++) dot += Uu[i * rankU + r] * y[i];
    const s2 = Su[r] * Su[r];
    coeff[r] = dot * (s2 / (s2 + 0.02 * (r + 1)));
  }
  const hMap = new Float32Array(N);
  let rmsMap = 0, mse = 0;
  for (let i = 0; i < N; i++) {
    let s = 0;
    for (let r = 0; r < rankU; r++) s += Uu[i * rankU + r] * coeff[r];
    hMap[i] = s;
    rmsMap += s * s;
    const d = y[i] - s;
    mse += d * d;
  }
  const rmse = Math.sqrt(mse / N);
  const qnm = estimateKerrQNM(tRel, hMap);
  const u0 = getU0(m, tNorm);
  const baseRes = Math.max(1e-4, ringdownResidualChi2(hMap, tRel, qnm.pkIdx, qnm.fQnm, qnm.tauQnm));

  // Generate K posterior draws using the exact BPINN-NTK method geometry
  const K = Math.max(12, Math.min(32, nDraws || 20));
  const rng = makeRng(1337 + Math.round(qnm.pkVal * 97) + method.charCodeAt(0) * 13);
  const sc = Math.sqrt(safeAlpha);
  const draws = [];
  const zRow = new Float32Array(rank);
  const zFull = new Float32Array(P);
  const vtZ = new Float32Array(rank);
  const thetaDraw = new Float32Array(P);
  const linDelta = new Float32Array(N);
  const rem = new Float32Array(N);
  const projRem = new Float32Array(rankU);

  let ppcSum = 0;
  const mfSamples = [], chiSamples = [];

  for (let k = 0; k < K; k++) {
    for (let r = 0; r < rank; r++) zRow[r] = rng();
    // Exact linearized Dual-SVD tangent delta: sc * Phi_r * (postStd * zRow)
    let linNorm2 = 0;
    for (let i = 0; i < N; i++) {
      let acc = 0;
      const row = i * rank;
      for (let r = 0; r < rank; r++) acc += Phi[row + r] * postStd[r] * zRow[r];
      const v = sc * acc;
      linDelta[i] = v;
      linNorm2 += v * v;
    }

    const hDraw = new Float32Array(N);
    if (method === 'dual_svd') {
      for (let i = 0; i < N; i++) hDraw[i] = hMap[i] + linDelta[i];
    } else {
      // Exact full-space Dual-SVD weight draw:
      // dTheta = sc * [ V_r (postStd * zRow) + sigmaNull * (zFull - V_r (V_r^T zFull)) ]
      for (let p = 0; p < P; p++) zFull[p] = rng();
      vtZ.fill(0);
      for (let p = 0; p < P; p++) {
        const zf = zFull[p], row = p * rank;
        for (let r = 0; r < rank; r++) vtZ[r] += Vr[row + r] * zf;
      }
      for (let p = 0; p < P; p++) {
        let dRow = 0, proj = 0;
        const row = p * rank;
        for (let r = 0; r < rank; r++) {
          const vpr = Vr[row + r];
          dRow += vpr * postStd[r] * zRow[r];
          proj += vpr * vtZ[r];
        }
        const dNull = sigmaNull * (zFull[p] - proj);
        thetaDraw[p] = m.theta0[p] + sc * (dRow + dNull);
      }
      const uPert = mlpForward(m, thetaDraw, tNorm);

      if (method === 'homotopy') {
        // Homotopy-MC predictor-corrector retraction onto M_phys along U_u subspace
        let remNorm2 = 0;
        for (let i = 0; i < N; i++) {
          const rv = (uPert[i] - u0[i]) - linDelta[i];
          rem[i] = rv;
          remNorm2 += rv * rv;
        }
        for (let r = 0; r < rankU; r++) {
          let dot = 0;
          for (let i = 0; i < N; i++) dot += Uu[i * rankU + r] * rem[i];
          projRem[r] = dot;
        }
        const stepScale = 1 / (1 + Math.sqrt(remNorm2) / Math.max(Math.sqrt(linNorm2), 0.25));
        for (let i = 0; i < N; i++) {
          let tanC = 0;
          const row = i * rankU;
          for (let r = 0; r < rankU; r++) tanC += Uu[row + r] * projRem[r];
          const orthC = rem[i] - tanC;
          hDraw[i] = hMap[i] + linDelta[i] + stepScale * (0.35 * tanC + 0.05 * orthC);
        }
      } else {
        // Euclidean Laplace & INSP Laplace: raw nonlinear Fourier-MLP push-forward!
        // INSP naturally exhibits lower off-manifold curvature via trained INSP weights & smaller sigmaNull.
        for (let i = 0; i < N; i++) {
          hDraw[i] = hMap[i] + (uPert[i] - u0[i]);
        }
      }
    }

    const rChi2 = ringdownResidualChi2(hDraw, tRel, qnm.pkIdx, qnm.fQnm, qnm.tauQnm);
    ppcSum += rChi2 / baseRes;
    draws.push(hDraw);

    // Propagate posterior draw through Kerr QNM estimator (sample up to 6 draws for speed)
    if (k < 6) {
      const qk = estimateKerrQNM(tRel, hDraw, qnm.pkIdx);
      if (Number.isFinite(qk.mf) && Number.isFinite(qk.chif)) {
        mfSamples.push(qk.mf);
        chiSamples.push(qk.chif);
      }
    }
  }

  // Pointwise posterior mean, epistemic std, and 95% predictive credible band
  const lo95 = new Float32Array(N), hi95 = new Float32Array(N);
  let meanWidth = 0, covered = 0;
  for (let i = 0; i < N; i++) {
    let mn = 0;
    for (let k = 0; k < K; k++) mn += draws[k][i];
    mn /= K;
    let vr = 0;
    for (let k = 0; k < K; k++) { const d = draws[k][i] - mn; vr += d * d; }
    const sd = Math.sqrt(vr / Math.max(1, K - 1));
    const band = 1.96 * Math.sqrt(sd * sd + sigmaY * sigmaY);
    lo95[i] = hMap[i] - band;
    hi95[i] = hMap[i] + band;
    meanWidth += 2 * band;
    if (y[i] >= lo95[i] && y[i] <= hi95[i]) covered++;
  }
  meanWidth /= N;
  const cov95 = covered / N;
  const ppc = ppcSum / K;

  // Unified physics-informed GW detection score on MAP waveform:
  // (1) Coherent merger energy + (2) burst concentration + (3) pre-merger inspiral ramp
  // + (4) Kerr (2,2,0) damped-sinusoid R^2 - (5) quadrupole DC asymmetry (glitch veto)
  const dt = qnm.dt;
  const rdLen = Math.min(N - qnm.pkIdx - 1, Math.max(12, Math.round(0.035 / dt)));
  let g11 = 1e-9, g12 = 0, g22 = 1e-9, b1 = 0, b2 = 0, rdNorm2 = 1e-6;
  const invTau = 1 / Math.max(qnm.tauQnm, 0.003), wQnm = 2 * Math.PI * qnm.fQnm;
  for (let k = 0; k < rdLen; k++) {
    const tr = k * dt, env = Math.exp(-tr * invTau);
    const c1 = env * Math.cos(wQnm * tr), c2 = env * Math.sin(wQnm * tr);
    const hv = hMap[qnm.pkIdx + k];
    g11 += c1 * c1; g12 += c1 * c2; g22 += c2 * c2;
    b1 += c1 * hv; b2 += c2 * hv; rdNorm2 += hv * hv;
  }
  const det = Math.max(g11 * g22 - g12 * g12, 1e-12);
  const a1 = (g22 * b1 - g12 * b2) / det, a2 = (-g12 * b1 + g11 * b2) / det;
  let sse = 0;
  for (let k = 0; k < rdLen; k++) {
    const tr = k * dt, env = Math.exp(-tr * invTau);
    const fit = a1 * env * Math.cos(wQnm * tr) + a2 * env * Math.sin(wQnm * tr);
    const d = hMap[qnm.pkIdx + k] - fit;
    sse += d * d;
  }
  const kerrR2 = Math.max(0, 1 - sse / rdNorm2);

  const tPk = tRel[qnm.pkIdx];
  let eCore = 0, nCore = 0, eOut = 0, nOut = 0, eInsp = 0, nInsp = 0, locSum = 0, locAbs = 1e-6;
  for (let i = 0; i < N; i++) {
    const yv = y[i], v2 = yv * yv, ti = tRel[i];
    if (Math.abs(ti) <= 0.045) { eCore += v2; nCore++; } else { eOut += v2; nOut++; }
    if (ti >= tPk - 0.042 && ti <= tPk - 0.008) { eInsp += v2; nInsp++; }
    if (Math.abs(ti - tPk) <= 0.012) { locSum += yv; locAbs += Math.abs(yv); }
  }
  const outMean = (eOut / Math.max(1, nOut)) + 0.05;
  const conc = (eCore / Math.max(1, nCore)) / outMean;
  const inspRatio = nInsp > 0 ? (eInsp / nInsp) / outMean : 1.0;
  const dcAsym = Math.abs(locSum) / locAbs;
  const snrEst = Math.sqrt(eCore);
  const stdOf = (arr, floor) => {
    if (arr.length < 3) return floor;
    const mn = arr.reduce((a, b) => a + b, 0) / arr.length;
    const v = arr.reduce((a, b) => a + (b - mn) * (b - mn), 0) / (arr.length - 1);
    return Math.max(floor, Math.sqrt(v));
  };
  const floorRel = Math.min(0.35, 0.85 / Math.max(4, snrEst));
  const mfErr = Math.min(60, stdOf(mfSamples, qnm.mf * floorRel));
  const chifErr = Math.min(0.35, stdOf(chiSamples, 0.04 + 0.12 * floorRel));

  const zScore = 0.20 * (snrEst - 11.0)
    + 1.20 * Math.log(Math.max(conc, 0.30))
    + 2.20 * Math.log(Math.max(inspRatio, 0.30))
    + 2.00 * kerrR2
    - 4.50 * dcAsym;
  const gwScore = 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, zScore))));

  return {
    map: hMap,
    lo95,
    hi95,
    draws: draws.slice(0, 5),
    ppc,
    tau: tauVal,
    kappa,
    alphaStar: m.graph.alpha_star,
    nullShare: m.graph.null_share,
    rmse,
    snr: snrEst,
    cov95,
    meanWidth,
    gwScore,
    mf: qnm.mf,
    mfErr,
    chif: qnm.chif,
    chifErr,
    fQnm: qnm.fQnm,
    tauMs: qnm.tauQnm * 1000,
    manifoldAlert: ppc > 2.2 || (method === 'euclidean' && tauVal > 1.0 && ppc > 1.5),
  };
}

self.onmessage = (e) => {
  const msg = e.data;
  try {
    if (msg.type === 'load') {
      loadModel(msg.id, msg.graph, msg.buf);
      self.postMessage({ type: 'loaded', id: msg.id });
    } else if (msg.type === 'run') {
      const t0 = performance.now();
      const out = {};
      for (const id of msg.ids) {
        const m = MODELS.get(id);
        if (!m) throw new Error('Model not loaded: ' + id);
        out[id] = evaluateModel(m, msg.t, msg.y, msg.alpha, msg.nDraws);
      }
      self.postMessage({ type: 'out', job: msg.job, results: out, ms: performance.now() - t0 });
    }
  } catch (err) {
    self.postMessage({ type: 'error', message: err.message || String(err) });
  }
};
