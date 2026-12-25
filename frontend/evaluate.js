/* BPINN-NTK Gravitational-Wave evaluation UI. Uses window.GWBPINN from pipeline.js. */
{
const G = window.GWBPINN, $ = s => document.querySelector(s), $$ = s => [...document.querySelectorAll(s)];
const esc = s => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const f2 = v => Number.isFinite(v) ? v.toFixed(2) : '—', f3 = v => Number.isFinite(v) ? v.toFixed(3) : '—';
const pct = v => Number.isFinite(v) ? (v * 100).toFixed(1) + '%' : '—';
const fmtAlpha = a => a < 0.01 ? a.toFixed(4) : a < 0.1 ? a.toFixed(3) : a.toFixed(2);

const st = {
  fam: 'imr',
  samples: [],
  log: null,
  sel: new Set(),
  runner: null,
  res: null,
  alpha: 1.0,
  pendingAlpha: null,
  hl: null,
  activeEv: 0,
  filter: 'all',
  showDraws: true,
  shown: 0,
  busy: false,
};

/* ---------- file:// protocol guard ---------- */
if (location.protocol === 'file:') {
  const fw = $('#file-warn');
  if (fw) fw.hidden = false;
}

/* ---------- 5-step progress rail ---------- */
function rail(k, ok) {
  const order = ['upload', 'unpack', 'prep', 'infer', 'eval'], i = order.indexOf(k);
  $$('#rail li').forEach((li, j) => {
    li.classList.toggle('ok', j < i || (j === i && ok));
    li.classList.toggle('on', j === i && !ok);
  });
}
const status = (t, err) => { const s = $('#status'); s.textContent = t; s.classList.toggle('err', !!err); };
const prog = v => { $('#prog').classList.toggle('on', v !== null); if (v !== null) $('#prog i').style.width = (v * 100).toFixed(1) + '%'; };

/* ---------- method checklist ---------- */
function renderModels() {
  $$('[data-fam]').forEach(b => b.setAttribute('aria-pressed', b.dataset.fam === st.fam));
  const ms = G.MODELS.filter(m => m.fam === st.fam);
  if (![...st.sel].some(id => ms.find(m => m.id === id))) {
    st.sel = new Set(ms.filter(m => m.def).map(m => m.id));
  }
  $('#mlist').innerHTML = ms.map(m => {
    const covTxt = Number.isFinite(m.cov95) ? ` · 95% cov ${pct(m.cov95)}` : '';
    const kapTxt = Number.isFinite(m.kappa) ? ` · κ=${m.kappa.toFixed(1)}` : '';
    return `<label><input type="checkbox" value="${m.id}" ${st.sel.has(m.id) ? 'checked' : ''}><span>${esc(m.name)}${m.method === 'euclidean' ? ' <small style="text-align:left;display:inline">· control</small>' : ''}</span><small>${m.kb} KB${kapTxt}${covTxt}</small></label>`;
  }).join('');
  $$('#mlist input').forEach(i => i.addEventListener('change', () => {
    i.checked ? st.sel.add(i.value) : st.sel.delete(i.value);
    canRun();
  }));
  canRun();
}
$$('[data-fam]').forEach(b => b.addEventListener('click', () => {
  st.fam = b.dataset.fam; st.sel = new Set(); renderModels();
}));
function canRun() {
  $('#run').disabled = st.busy || !st.samples.length || !G.MODELS.some(m => m.fam === st.fam && st.sel.has(m.id));
}

/* Hydrate model metadata from tiny .json headers on load (no .b64 download yet) */
async function hydrateModelMeta() {
  if (location.protocol === 'file:') return;
  await Promise.all(G.MODELS.map(async m => {
    try {
      const r = await fetch('models/' + m.id + '.json');
      if (!r.ok) return;
      const g = await r.json();
      if (Number.isFinite(g.kb)) m.kb = Math.round(g.kb);
      if (g.meta && Number.isFinite(g.meta.cov95)) m.cov95 = g.meta.cov95;
      if (Number.isFinite(g.kappa)) m.kappa = g.kappa;
      if (Number.isFinite(g.alpha_star)) m.alphaStar = g.alpha_star;
    } catch (_) {}
  }));
  renderModels();
}

/* ---------- gathering inputs ---------- */
async function readFile(f, path) {
  return { path: path || f.webkitRelativePath || f.name, data: new Uint8Array(await f.arrayBuffer()) };
}
async function walkEntry(entry, prefix, out) {
  if (entry.isFile) {
    const f = await new Promise((r, j) => entry.file(r, j));
    out.push(await readFile(f, prefix + f.name));
  } else if (entry.isDirectory) {
    const rd = entry.createReader(); let batch;
    do {
      batch = await new Promise((r, j) => rd.readEntries(r, j));
      for (const e of batch) await walkEntry(e, prefix + entry.name + '/', out);
    } while (batch.length);
  }
}

async function stage(inputs, autoFam) {
  if (st.busy || !inputs.length) return;
  st.busy = true; canRun(); rail('unpack'); status('Unpacking strain archive…'); prog(null);
  try {
    const { flat, log } = await G.unpackInputs(inputs, t => status(t));
    const samples = await G.buildSamples(flat, log, t => status(t));
    st.samples = samples; st.log = log;
    if (autoFam) { st.fam = autoFam; st.sel = new Set(); renderModels(); }
    renderStaged(); rail('prep');
    status(samples.length ? samples.length + ' strain windows ready. Choose posterior methods and run.' : 'No readable strain files found.', !samples.length);
  } catch (e) {
    status('Could not read the upload: ' + e.message, true);
    rail('upload');
  }
  st.busy = false; canRun();
}

function renderStaged() {
  const s = st.samples, L = st.log;
  const pos = s.filter(x => x.label === 1).length, neg = s.filter(x => x.label === 0).length;
  $('#staged').classList.add('on');
  $('#staged').innerHTML = `<div class="nums"><span><b>${s.length}</b>windows</span><span><b>${pos}</b>GW events</span><span><b>${neg}</b>controls / glitches</span><span><b>${s.length - pos - neg}</b>unlabelled</span></div>
    <div>${L.archives.length ? 'From ' + L.archives.map(a => esc(a.split('/').pop())).join(', ') : 'Direct file upload'}${L.labelFiles.length ? ' · labels from ' + L.labelFiles.map(esc).join(', ') : ''}</div>
    ${L.skipped.length ? `<details><summary>${L.skipped.length} file${L.skipped.length === 1 ? '' : 's'} skipped</summary><ul>${L.skipped.slice(0, 100).map(([p, r]) => `<li>${esc(p)} — ${esc(r)}</li>`).join('')}</ul></details>` : ''}`;
}

$('#pick').addEventListener('click', () => $('#fin').click());
$('#drop').addEventListener('keydown', e => { if ((e.key === 'Enter' || e.key === ' ') && e.target.id === 'drop') { e.preventDefault(); $('#fin').click(); } });
$('#pickdir').addEventListener('click', () => $('#din').click());
$('#fin').addEventListener('change', async e => { const fs = [...e.target.files]; rail('upload'); await stage(await Promise.all(fs.map(f => readFile(f)))); e.target.value = ''; });
$('#din').addEventListener('change', async e => { const fs = [...e.target.files]; rail('upload'); await stage(await Promise.all(fs.map(f => readFile(f)))); e.target.value = ''; });

const drop = $('#drop');
['dragenter', 'dragover'].forEach(t => drop.addEventListener(t, e => { e.preventDefault(); drop.classList.add('over'); }));
['dragleave', 'drop'].forEach(t => drop.addEventListener(t, e => { e.preventDefault(); if (t === 'dragleave' && drop.contains(e.relatedTarget)) return; drop.classList.remove('over'); }));
drop.addEventListener('drop', async e => {
  rail('upload'); status('Reading dropped files…');
  const out = [], items = [...(e.dataTransfer.items || [])];
  const entries = items.map(i => i.webkitGetAsEntry && i.webkitGetAsEntry()).filter(Boolean);
  try {
    if (entries.length) for (const en of entries) await walkEntry(en, '', out);
    else for (const f of e.dataTransfer.files) out.push(await readFile(f));
    await stage(out);
  } catch (err) { status('Could not read dropped files: ' + err.message, true); }
});

$$('[data-sample]').forEach(b => b.addEventListener('click', async () => {
  rail('upload'); status('Loading bundled LIGO / Kerr archive…');
  try {
    const fam = b.dataset.famHint || null;
    await stage([{ path: b.dataset.sample.split('/').pop(), data: await G.fetchSample(b.dataset.sample) }], fam);
  } catch (e) { status('Sample could not be loaded: ' + e.message, true); }
}));

/* ---------- inference runner ---------- */
$('#cancel').addEventListener('click', () => {
  if (st.runner) st.runner.cancel();
  st.runner = null; st.busy = false; st.pendingAlpha = null; $('#cancel').hidden = true; prog(null); status('Cancelled.'); rail('prep'); canRun();
});

async function runInference(scrollToResults = true) {
  const ids = G.MODELS.filter(m => m.fam === st.fam && st.sel.has(m.id)).map(m => m.id);
  const S = st.samples;
  if (!ids.length || !S.length) return;
  st.busy = true; canRun(); $('#cancel').hidden = false;
  const t0 = performance.now();
  try {
    rail('infer');
    status('Loading BPINN weights & Dual-SVD factors…'); prog(0.15);
    await Promise.all(ids.map(id => G.fetchModel(id)));
    renderModels();

    const alignEl = $('#alignPeak');
    const cfg = { whiten: $('#whiten').value, alignPeak: alignEl ? alignEl.checked : false };
    const prepKey = cfg.whiten + ':' + (cfg.alignPeak ? '1' : '0');
    const nDraws = parseInt($('#ndraws').value, 10) || 20;
    const nWorkers = G.Runner.size();
    status('Starting ' + nWorkers + ' Web Worker' + (nWorkers > 1 ? 's' : '') + '…');
    st.runner = st.runner || new G.Runner();
    await st.runner.ensure(nWorkers, ids);

    let done = 0;
    status('Running ' + ids.length + ' Laplace methods on ' + S.length + ' strain windows…'); prog(0);
    await st.runner.run(
      S.map(s => () => {
        if (!s.prep || s.prepKey !== prepKey) { s.prep = G.prepareStrain(s, cfg); s.prepKey = prepKey; }
        return s.prep;
      }),
      ids, st.alpha, nDraws,
      (j, results) => {
        S[j].out = results;
        done++;
        prog(done / S.length);
        status(done + ' / ' + S.length + ' strain windows diagnosed');
      }
    );
    if (!st.runner) return;

    rail('eval');
    st.res = { ids, alpha: st.alpha, nDraws, ms: performance.now() - t0, fam: st.fam };
    if (!st.hl || !ids.includes(st.hl)) st.hl = ids[0];
    let bestIdx = 0, bestSnr = -1;
    S.forEach((s, i) => {
      const snr = s.out[st.hl].snr + (s.label === 1 ? 5 : 0);
      if (snr > bestSnr) { bestSnr = snr; bestIdx = i; }
    });
    if (scrollToResults) st.activeEv = bestIdx;

    S.forEach(s => {
      const r = s.out[st.hl];
      s.thumb = G.sparkThumb(s.prep.y, r.map, r.lo95, r.hi95, r.manifoldAlert);
    });

    rail('eval', true); prog(null);
    status('Done in ' + (st.res.ms < 1000 ? Math.round(st.res.ms) + ' ms' : (st.res.ms / 1000).toFixed(2) + ' s') + '. Results below.');
    renderResults();
    if (scrollToResults) {
      $('#results-live').scrollIntoView({ behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth' });
    }
  } catch (e) {
    console.error(e);
    status('Run failed: ' + e.message, true); prog(null); rail('prep');
  }
  st.busy = false; $('#cancel').hidden = true; canRun();
  if (st.pendingAlpha !== null) {
    st.alpha = st.pendingAlpha;
    st.pendingAlpha = null;
    runInference(false);
  }
}

$('#run').addEventListener('click', () => runInference(true));

/* ---------- live results drawer ---------- */
const nameOf = id => (G.MODELS.find(m => m.id === id) || { name: id }).name;

function renderResults() {
  const R = st.res, S = st.samples;
  if (!R || !S.length) return;
  const M = {};
  for (const id of R.ids) M[id] = G.summarizeMethod(S, id);
  const hlM = M[st.hl] || M[R.ids[0]];
  const ev = S[st.activeEv] || S[0];
  const evOut = ev.out[st.hl];

  $('#results-live').classList.add('on');
  const famN = R.fam === 'imr' ? 'LIGO IMR Strain' : 'Kerr QNM Ringdown';
  $('#r-sub').textContent = `${S.length} strain windows evaluated across ${R.ids.length} ${famN} posterior methods at posterior scale α = ${fmtAlpha(st.alpha)} (τ = ${evOut.tau.toFixed(2)}, α* = ${fmtAlpha(evOut.alphaStar)}). Click any event card below to inspect its waveform and remnant mass/spin posterior.`;

  const tauBadge = $('#alphaBadge');
  if (tauBadge) {
    tauBadge.textContent = `τ(α) = ${evOut.tau.toFixed(2)} · α* = ${fmtAlpha(evOut.alphaStar)}`;
    tauBadge.style.color = evOut.tau > 1 ? '#fca5a5' : '#a7f3d0';
  }

  const eucId = R.ids.find(id => id.startsWith('euclidean'));
  const eucPpc = eucId ? M[eucId].ppc : hlM.ppc;
  $('#kpis').innerHTML = [
    [S.length.toString(), 'strain windows diagnosed'],
    [pct(hlM.cov95), `95% empirical coverage · ${esc(nameOf(st.hl))}`],
    [f2(hlM.ppc) + '×', hlM.ppc > 2.2 ? 'PPC χ²/dof ALARM (off-manifold)' : 'oracle-free PDE PPC χ²/dof (on-manifold)'],
    [eucId && st.hl !== eucId ? f2(eucPpc / Math.max(hlM.ppc, 0.01)) + '×' : (R.ms < 1000 ? Math.round(R.ms) + ' ms' : (R.ms / 1000).toFixed(2) + ' s'),
      eucId && st.hl !== eucId ? 'lower PPC residual than Euclidean' : 'browser inference time'],
  ].map(([b, s]) => `<div><b>${b}</b><span>${s}</span></div>`).join('');

  const cols = [
    ['95% Cov.', 'cov95', 'hi'],
    ['PPC χ²/dof ↓', 'ppc', 'lo'],
    ['Strain RMSE ↓', 'rmse', 'lo'],
    ['Band width', 'width', 'none'],
    ['τ(α)', 'tau', 'none'],
    ['PPC alarms', 'alerts', 'lo'],
  ];
  const hasAuc = Number.isFinite(hlM.auc);
  if (hasAuc) cols.unshift(['GW ROC-AUC', 'auc', 'hi']);
  const bestOf = {};
  cols.forEach(([, k, dir]) => {
    if (dir === 'none') return;
    const vs = R.ids.map(id => M[id][k]).filter(Number.isFinite);
    if (vs.length) bestOf[k] = dir === 'lo' ? Math.min(...vs) : Math.max(...vs);
  });
  const fmt = (k, v) => !Number.isFinite(v) ? '—' : k === 'cov95' ? pct(v) : k === 'alerts' ? `${v} / ${S.length}` : k === 'ppc' ? f2(v) + '×' : f3(v);

  $('#lbt').innerHTML = `<thead><tr><th>Posterior method</th>${cols.map(c => `<th>${c[0]}</th>`).join('')}<th>Status at α = ${fmtAlpha(st.alpha)}</th></tr></thead>
    <tbody>${R.ids.map(id => {
      const m = M[id], alarm = m.ppc > 2.2 || (id.startsWith('euclidean') && m.tau > 1.0 && m.ppc > 1.5);
      return `<tr class="${id === st.hl ? 'hl' : ''}"><td><button data-hl="${id}">${esc(nameOf(id))}</button></td>${cols.map(([, c]) => {
        const v = m[c];
        return `<td class="${Number.isFinite(v) && v === bestOf[c] && R.ids.length > 1 ? 'best' : ''}">${fmt(c, v)}</td>`;
      }).join('')}<td><span class="tagl ${alarm ? '' : 'l1'}">${alarm ? 'Off-manifold (PPC alarm)' : 'On M_phys'}</span></td></tr>`;
    }).join('')}</tbody>`;

  $$('#lbt [data-hl]').forEach(b => b.addEventListener('click', () => {
    st.hl = b.dataset.hl;
    S.forEach(s => { const r = s.out[st.hl]; s.thumb = G.sparkThumb(s.prep.y, r.map, r.lo95, r.hi95, r.manifoldAlert); });
    renderResults();
  }));

  const trueTxt = ev.trueMf ? ` (catalog: M_f = ${ev.trueMf} M☉, χ_f = ${ev.trueChif})` : '';
  $('#lbcap').textContent = `Featured waveform: ${ev.name} (${ev.detector}) · f_QNM ≈ ${evOut.fQnm.toFixed(0)} Hz, τ_QNM ≈ ${evOut.tauMs.toFixed(1)} ms → M_f = ${evOut.mf.toFixed(1)} ± ${evOut.mfErr.toFixed(1)} M☉, χ_f = ${evOut.chif.toFixed(2)} ± ${evOut.chifErr.toFixed(2)}${trueTxt}.`;

  $('#leg').innerHTML = R.ids.map((id, i) =>
    `<button data-hl="${id}" aria-pressed="${id === st.hl}"><i style="border-top-style:${['solid', 'dashed', 'dotted', 'solid'][i % 4]}"></i>${esc(nameOf(id))}</button>`
  ).join('') + `<button id="toggleDraws" aria-pressed="${st.showDraws}" style="margin-left:auto"><i style="border-top-style:dotted"></i>Show posterior draws</button>`;

  $$('#leg [data-hl]').forEach(b => b.addEventListener('click', () => {
    st.hl = b.dataset.hl;
    S.forEach(s => { const r = s.out[st.hl]; s.thumb = G.sparkThumb(s.prep.y, r.map, r.lo95, r.hi95, r.manifoldAlert); });
    renderResults();
  }));
  const td = $('#toggleDraws');
  if (td) td.addEventListener('click', () => { st.showDraws = !st.showDraws; renderResults(); });

  $('#wfsub').textContent = `${ev.name} · ${nameOf(st.hl)} 95% credible band${st.showDraws ? ' + 5 draws' : ''}`;
  drawWaveformChart($('#fWF'), ev.prep.t, ev.prep.y, evOut);
  drawPPCChart($('#fPPC'), R.ids, M, evOut.alphaStar);
  drawRemnantChart($('#fRem'), S, st.hl, st.activeEv);

  $('#notes').innerHTML = [
    `Nonlinearity index τ(α) = κ√α = ${evOut.tau.toFixed(2)} (κ = ${evOut.kappa.toFixed(2)}, validity boundary α* = κ⁻² = ${fmtAlpha(evOut.alphaStar)}, null-space variance share = ${(evOut.nullShare * 100).toFixed(1)}%).`,
    'Dual-SVD LLA stays on the tangent space and Homotopy-MC retracts finite-step weight draws back onto M_phys; Euclidean Laplace pushes full-space (row + null(J_res)) Gaussian draws through the nonlinear Fourier-MLP; INSP uses the distinct Initialisation Null-Space Prior checkpoint.',
    'All inference ran locally in your browser Web Worker pool with zero bytes uploaded.'
  ].map(t => `<li>${esc(t)}</li>`).join('');

  st.shown = 0; renderCands(true);
}

function drawWaveformChart(el, t, y, out) {
  const draw = () => {
    const W = el.clientWidth || 340, H = el.clientHeight || 280, m = { l: 38, r: 10, t: 10, b: 30 }, w = W - m.l - m.r, h = H - m.t - m.b;
    const N = y.length;
    let ymax = 3.5;
    for (let i = 0; i < N; i++) ymax = Math.max(ymax, Math.abs(y[i]), Math.abs(out.hi95[i]), Math.abs(out.lo95[i]));
    ymax = Math.min(22, ymax * 1.12);
    const X = i => m.l + (i / (N - 1)) * w;
    const Y = v => m.t + (0.5 - Math.max(-ymax, Math.min(ymax, v)) / (2 * ymax)) * h;
    let s = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="img" aria-label="Whitened strain and 95 percent posterior band">`;
    [-1, 0, 1].forEach(k => {
      const val = k * ymax * 0.75;
<<<<<<< HEAD
      s += `<line x1="${m.l}" x2="${W - m.r}" y1="${Y(val)}" y2="${Y(val)}" stroke="#173446"/><text x="${m.l - 6}" y="${Y(val) + 4}" fill="#688fa1" font-size="10" text-anchor="end">${val.toFixed(1)}σ</text>`;
=======
      s += `<line x1="${m.l}" x2="${W - m.r}" y1="${Y(val)}" y2="${Y(val)}" stroke="#162e38"/><text x="${m.l - 6}" y="${Y(val) + 4}" fill="#6e939e" font-size="10" text-anchor="end">${val.toFixed(1)}σ</text>`;
>>>>>>> 1d433ea6dbc7cdfc2d844b95c306ec62197a6563
    });
    let poly = '';
    for (let i = 0; i < N; i++) poly += `${X(i).toFixed(1)},${Y(out.hi95[i]).toFixed(1)} `;
    for (let i = N - 1; i >= 0; i--) poly += `${X(i).toFixed(1)},${Y(out.lo95[i]).toFixed(1)} `;
<<<<<<< HEAD
    s += `<polygon points="${poly}" fill="${out.manifoldAlert ? 'rgba(248,113,113,0.20)' : 'rgba(56,201,219,0.18)'}"/>`;
    const ptsY = Array.from(y, (v, i) => `${X(i).toFixed(1)},${Y(v).toFixed(1)}`).join(' ');
    s += `<polyline points="${ptsY}" fill="none" stroke="#537687" stroke-width="1"/>`;
    // Render individual posterior sample trajectories (out.draws)
    if (st.showDraws && out.draws && out.draws.length) {
      const dCol = out.manifoldAlert ? 'rgba(248,113,113,0.48)' : 'rgba(56,201,219,0.42)';
=======
    s += `<polygon points="${poly}" fill="${out.manifoldAlert ? 'rgba(248,113,113,0.20)' : 'rgba(124,232,230,0.18)'}"/>`;
    const ptsY = Array.from(y, (v, i) => `${X(i).toFixed(1)},${Y(v).toFixed(1)}`).join(' ');
    s += `<polyline points="${ptsY}" fill="none" stroke="#4f7480" stroke-width="1"/>`;
    // Render individual posterior sample trajectories (out.draws)
    if (st.showDraws && out.draws && out.draws.length) {
      const dCol = out.manifoldAlert ? 'rgba(248,113,113,0.48)' : 'rgba(124,232,230,0.42)';
>>>>>>> 1d433ea6dbc7cdfc2d844b95c306ec62197a6563
      for (const tr of out.draws) {
        const ptsD = Array.from(tr, (v, i) => `${X(i).toFixed(1)},${Y(v).toFixed(1)}`).join(' ');
        s += `<polyline points="${ptsD}" fill="none" stroke="${dCol}" stroke-width="0.9"/>`;
      }
    }
    const ptsM = Array.from(out.map, (v, i) => `${X(i).toFixed(1)},${Y(v).toFixed(1)}`).join(' ');
    s += `<polyline points="${ptsM}" fill="none" stroke="${out.manifoldAlert ? '#fca5a5' : '#fff'}" stroke-width="1.8"/>`;
    s += `<text x="${m.l}" y="${H - 6}" fill="#6d6d6a" font-size="10">${(t[0] * 1000).toFixed(0)} ms</text><text x="${W - m.r}" y="${H - 6}" fill="#6d6d6a" font-size="10" text-anchor="end">+${(t[N - 1] * 1000).toFixed(0)} ms</text>`;
    el.innerHTML = s + '</svg>';
  };
  if (el._ro) el._ro.disconnect(); el._ro = new ResizeObserver(draw); el._ro.observe(el); draw();
}

function drawPPCChart(el, ids, M, alphaStar) {
  const draw = () => {
    const W = el.clientWidth || 340, H = el.clientHeight || 280, m = { l: 44, r: 14, t: 16, b: 32 }, w = W - m.l - m.r, h = H - m.t - m.b;
    // Log-compressed scale if Euclidean PPC blows up (> 15x) so all bars remain legible
    const rawMax = Math.max(3.5, ...ids.map(id => M[id].ppc * 1.15));
    const useLog = rawMax > 15;
    const mapY = v => useLog ? Math.log10(1 + Math.max(0, v)) / Math.log10(1 + rawMax) : Math.min(rawMax, v) / rawMax;
    const Y = v => m.t + h - mapY(v) * h;
    const bw = w / Math.max(1, ids.length);
    let s = `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="img" aria-label="Oracle-free PDE residual PPC across posterior methods">`;
    const ticks = useLog ? [0, 1, 2.2, 10, Math.round(rawMax)] : [0, 1, 2.2, Math.round(rawMax)];
    ticks.forEach(t => {
      if (t > rawMax) return;
      s += `<line x1="${m.l}" x2="${W - m.r}" y1="${Y(t)}" y2="${Y(t)}" stroke="${t === 2.2 ? '#6a4040' : '#1e1e1d'}" ${t === 2.2 ? 'stroke-dasharray="3 3"' : ''}/><text x="${m.l - 6}" y="${Y(t) + 4}" fill="${t === 2.2 ? '#fca5a5' : '#6d6d6a'}" font-size="10" text-anchor="end">${t >= 10 ? Math.round(t) : t.toFixed(1)}×</text>`;
    });
    ids.forEach((id, i) => {
      const v = M[id].ppc, x = m.l + i * bw + bw * 0.2, barW = bw * 0.6, hl = id === st.hl;
<<<<<<< HEAD
      const fill = v > 2.2 ? '#ef4444' : hl ? '#baeef6' : '#4b7a8f';
=======
      const fill = v > 2.2 ? '#ef4444' : hl ? '#d8fbf9' : '#4a7a85';
>>>>>>> 1d433ea6dbc7cdfc2d844b95c306ec62197a6563
      const yTop = Y(v);
      s += `<rect x="${x.toFixed(1)}" y="${yTop.toFixed(1)}" width="${barW.toFixed(1)}" height="${Math.max(2, m.t + h - yTop).toFixed(1)}" rx="3" fill="${fill}" opacity="${hl ? 1 : 0.72}"/>`;
      s += `<text x="${(x + barW / 2).toFixed(1)}" y="${(yTop - 4).toFixed(1)}" fill="#e5e5e2" font-size="10" text-anchor="middle">${v >= 10 ? v.toFixed(1) : v.toFixed(2)}×</text>`;
      const short = nameOf(id).replace(' Laplace', '').replace(' LLA', '');
      s += `<text x="${(x + barW / 2).toFixed(1)}" y="${H - 12}" fill="${hl ? '#fff' : '#8d8d8a'}" font-size="10" text-anchor="middle">${esc(short)}</text>`;
    });
    s += `<text x="${W - m.r}" y="${m.t + 10}" fill="#8d8d8a" font-size="10" text-anchor="end">${useLog ? 'log scale · ' : ''}α* = ${fmtAlpha(alphaStar)}</text>`;
    el.innerHTML = s + '</svg>';
  };
  if (el._ro) el._ro.disconnect(); el._ro = new ResizeObserver(draw); el._ro.observe(el); draw();
}

function drawRemnantChart(el, S, hlId, activeIdx) {
  const draw = () => {
    const W = el.clientWidth || 340, H = el.clientHeight || 280, m = { l: 40, r: 14, t: 16, b: 32 }, w = W - m.l - m.r, h = H - m.t - m.b;
    const X = mf => m.l + (Math.min(180, Math.max(20, mf)) - 20) / 160 * w;
    const Y = chi => m.t + (1 - Math.min(1, Math.max(0.1, chi)) / 1.0) * h;
    let s = `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="img" aria-label="Inferred Kerr remnant mass and spin vs catalog reference">`;
    [40, 80, 120, 160].forEach(mv => { s += `<line x1="${X(mv)}" x2="${X(mv)}" y1="${m.t}" y2="${m.t + h}" stroke="#191918"/><text x="${X(mv)}" y="${H - 12}" fill="#6d6d6a" font-size="10" text-anchor="middle">${mv} M☉</text>`; });
    [0.3, 0.6, 0.9].forEach(cv => { s += `<line x1="${m.l}" x2="${W - m.r}" y1="${Y(cv)}" y2="${Y(cv)}" stroke="#191918"/><text x="${m.l - 6}" y="${Y(cv) + 4}" fill="#6d6d6a" font-size="10" text-anchor="end">${cv.toFixed(1)}</text>`; });
    let hasCatalog = false;
    S.forEach((ev, idx) => {
      const r = ev.out[hlId];
      if (ev.label === 0) return;
      const cx = X(r.mf), cy = Y(r.chif), rx = Math.max(4, (r.mfErr / 160) * w), ry = Math.max(4, r.chifErr * h);
      const act = idx === activeIdx;
      s += `<ellipse cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" rx="${rx.toFixed(1)}" ry="${ry.toFixed(1)}" fill="${act ? 'rgba(255,255,255,0.22)' : 'rgba(255,255,255,0.06)'}" stroke="${act ? '#fff' : '#6d6d6a'}" stroke-width="${act ? 1.6 : 1}"/>`;
      s += `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${act ? 3.5 : 2}" fill="${act ? '#fff' : '#8d8d8a'}"/>`;
      if (ev.trueMf && ev.trueChif) {
        hasCatalog = true;
        const tx = X(ev.trueMf), ty = Y(ev.trueChif), sz = act ? 5 : 3.5;
<<<<<<< HEAD
        s += `<line x1="${cx.toFixed(1)}" y1="${cy.toFixed(1)}" x2="${tx.toFixed(1)}" y2="${ty.toFixed(1)}" stroke="${act ? '#38c9db' : 'rgba(56,201,219,0.38)'}" stroke-dasharray="2 2" stroke-width="1"/>`;
        s += `<path d="M${(tx - sz).toFixed(1)},${ty.toFixed(1)}h${(2 * sz).toFixed(1)}M${tx.toFixed(1)},${(ty - sz).toFixed(1)}v${(2 * sz).toFixed(1)}" stroke="${act ? '#7ddae8' : '#0ea5c6'}" stroke-width="${act ? 1.8 : 1.1}"/>`;
      }
    });
    if (hasCatalog) s += `<text x="${W - m.r}" y="${m.t + 8}" fill="#7ddae8" font-size="10" text-anchor="end">+ LVK / true reference</text>`;
=======
        s += `<line x1="${cx.toFixed(1)}" y1="${cy.toFixed(1)}" x2="${tx.toFixed(1)}" y2="${ty.toFixed(1)}" stroke="${act ? '#7ce8e6' : 'rgba(124,232,230,0.38)'}" stroke-dasharray="2 2" stroke-width="1"/>`;
        s += `<path d="M${(tx - sz).toFixed(1)},${ty.toFixed(1)}h${(2 * sz).toFixed(1)}M${tx.toFixed(1)},${(ty - sz).toFixed(1)}v${(2 * sz).toFixed(1)}" stroke="${act ? '#a7f3d0' : '#38d6d0'}" stroke-width="${act ? 1.8 : 1.1}"/>`;
      }
    });
    if (hasCatalog) s += `<text x="${W - m.r}" y="${m.t + 8}" fill="#a7f3d0" font-size="10" text-anchor="end">+ LVK / true reference</text>`;
>>>>>>> 1d433ea6dbc7cdfc2d844b95c306ec62197a6563
    s += `<text x="${W - m.r}" y="${H - 1}" fill="#6d6d6a" font-size="10" text-anchor="end">Remnant mass M_f vs spin χ_f</text>`;
    el.innerHTML = s + '</svg>';
  };
  if (el._ro) el._ro.disconnect(); el._ro = new ResizeObserver(draw); el._ro.observe(el); draw();
}

/* ---------- ranked event cards ---------- */
function filtered() {
  let L = st.samples.map((s, idx) => ({ s, idx })).sort((a, b) => b.s.out[st.hl].gwScore - a.s.out[st.hl].gwScore);
  if (st.filter === 'gw') L = L.filter(x => x.s.out[st.hl].gwScore >= 0.5);
  if (st.filter === 'alarm') L = L.filter(x => x.s.out[st.hl].manifoldAlert);
  if (st.filter === 'bg') L = L.filter(x => x.s.label === 0 || x.s.out[st.hl].gwScore < 0.5);
  return L;
}

function renderCands(reset) {
  const L = filtered(), step = 24;
  if (reset) { st.shown = 0; $('#cands').innerHTML = ''; }
  const part = L.slice(st.shown, st.shown + step);
  $('#cands').insertAdjacentHTML('beforeend', part.map(({ s, idx }) => {
    const r = s.out[st.hl];
    const tag = s.label === 1 ? '<span class="tagl l1">GW</span>' : s.label === 0 ? '<span class="tagl">control</span>' : '<span class="tagl">unlabelled</span>';
    const actCls = idx === st.activeEv ? 'active-ev' : '';
    const alCls = r.manifoldAlert ? 'fp' : '';
    return `<div class="cand ${alCls} ${actCls}" data-ev="${idx}" tabindex="0" role="button" aria-label="Inspect ${esc(s.name)}">
      <img src="${s.thumb}" alt="${esc(s.name)} waveform" style="aspect-ratio:280/132">
      <div class="meta">
        <div class="nm" title="${esc(s.path)}">${esc(s.name)}</div>
        <div class="pp"><span>${tag}${r.manifoldAlert ? ' · PPC!' : ''}</span><b>SNR ${r.snr.toFixed(1)}</b></div>
        <div style="color:var(--dim);font-size:11px;display:flex;justify-content:space-between">
          <span>PPC ${r.ppc.toFixed(2)}×</span><span>M_f ${r.mf.toFixed(0)} M☉</span>
        </div>
      </div>
    </div>`;
  }).join(''));
  st.shown += part.length;
  if (!L.length) $('#cands').innerHTML = '<p style="color:var(--mute)">No strain windows match this filter.</p>';
  $('#more').hidden = st.shown >= L.length;
  $$('#cands [data-ev]').forEach(el => {
    const pick = () => { st.activeEv = +el.dataset.ev; renderResults(); };
    el.onclick = pick;
    el.onkeydown = e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); pick(); } };
  });
}

$('#more').addEventListener('click', () => renderCands(false));
$$('#cfil [data-f]').forEach(b => b.addEventListener('click', () => {
  st.filter = b.dataset.f;
  $$('#cfil [data-f]').forEach(x => x.setAttribute('aria-pressed', x === b));
  renderCands(true);
}));

/* Live Logarithmic Posterior Scale alpha slider (10^-3 .. 10^1) with pendingAlpha queue */
let alphaT;
$('#alphaR').addEventListener('input', e => {
  const nextAlpha = Math.pow(10, +e.target.value);
  $('#alphaO').textContent = 'α = ' + fmtAlpha(nextAlpha);
  clearTimeout(alphaT);
  alphaT = setTimeout(() => {
    if (!st.res) { st.alpha = nextAlpha; return; }
    if (st.busy) { st.pendingAlpha = nextAlpha; }
    else { st.alpha = nextAlpha; runInference(false); }
  }, 120);
});

/* ---------- clipboard & file export ---------- */
function buildCSV() {
  const rows = [['name', 'detector', 'label', 'method', 'alpha', 'tau', 'snr', 'rmse', 'cov95', 'ppc_chi2', 'mf_solar', 'mf_err', 'chif', 'chif_err', 'true_mf', 'true_chif'].join(',')];
  st.samples.forEach(s => {
    for (const id of st.res.ids) {
      const r = s.out[id];
      rows.push([
        `"${s.name}"`, s.detector, s.label ?? '', id, fmtAlpha(st.alpha), r.tau.toFixed(3),
        r.snr.toFixed(3), r.rmse.toFixed(4), r.cov95.toFixed(4), r.ppc.toFixed(4),
        r.mf.toFixed(2), r.mfErr.toFixed(2), r.chif.toFixed(3), r.chifErr.toFixed(3),
        s.trueMf ?? '', s.trueChif ?? ''
      ].join(','));
    }
  });
  return rows.join('\n');
}
function buildJSON() {
  const out = { family: st.res.fam, alpha: st.alpha, n_windows: st.samples.length, methods: {} };
  for (const id of st.res.ids) out.methods[id] = G.summarizeMethod(st.samples, id);
  return JSON.stringify(out, null, 2);
}
function downloadBlob(name, text, mime) {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([text], { type: mime }));
  a.download = name;
  document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}
async function copy(btn, text) {
  try { await navigator.clipboard.writeText(text); btn.textContent = 'Copied'; }
  catch (e) { btn.textContent = 'Copy blocked — see console'; console.log(text); }
  setTimeout(() => btn.textContent = btn.dataset.t, 1800);
}
['#cpcsv', '#cpjson'].forEach(sel => { const b = $(sel); if (b) b.dataset.t = b.textContent; });
$('#cpcsv').addEventListener('click', e => { if (st.res) copy(e.currentTarget, buildCSV()); });
$('#cpjson').addEventListener('click', e => { if (st.res) copy(e.currentTarget, buildJSON()); });
if ($('#dlcsv')) $('#dlcsv').addEventListener('click', () => { if (st.res) downloadBlob(`bpinn_gw_${st.res.fam}_diagnostics.csv`, buildCSV(), 'text/csv'); });
if ($('#dljson')) $('#dljson').addEventListener('click', () => { if (st.res) downloadBlob(`bpinn_gw_${st.res.fam}_summary.json`, buildJSON(), 'application/json'); });
if ($('#dlsvg')) $('#dlsvg').addEventListener('click', () => {
  const svg = $('#fWF svg');
  if (svg) downloadBlob(`bpinn_gw_waveform.svg`, svg.outerHTML, 'image/svg+xml');
});

renderModels();
hydrateModelMeta();
rail('upload');
}
