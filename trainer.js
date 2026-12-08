// postai trainer: train a character-level text generator in plain JS (browser worker, Bun or Node)
// and export it in the postai file format. Same model and training recipe as train.py's `lm` kind:
// window MLP (C chars -> embed E -> H -> H -> vocab), float warm-up, then quantised training with a
// straight-through estimator. Weights have 27 levels (3 trits each, two weights per character): at the
// same post length that scores clearly better on held-out text than three times as many ternary weights.
// No dependencies.
import { ALPHABET } from './alphabet.js';
import { parse, sample } from './runtime.js';

const TRITS = 6;
// Sizes tuned for where the model will live: one 280-char post, a thread, or a 25,000-char long post.
// Small models are starved of gradient signal, not capacity: they want big batches and a high
// learning rate (measured on the example names: thread 2.12 -> 2.00 held-out, post 2.40 -> 2.26).
export const SIZES = {
  post:   { C: 3, E: 2,  H: 7,  batch: 128, lr: 1e-2 },
  thread: { C: 6, E: 6,  H: 22, batch: 128, lr: 1e-2 },
  long:   { C: 8, E: 10, H: 96, batch: 32,  lr: 3e-3 },
};
const D = 3, LEVELS = (3 ** D - 1) / 2;   // trits per weight; levels run -13..13

// ---------- small utilities ----------
export function rng(seed = 1) { // mulberry32: seeded so runs are reproducible
  return () => {
    seed = (seed + 0x6D2B79F5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const randn = r => Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(2 * Math.PI * r());

function param(rows, cols, std, r) {
  const n = rows * cols, w = new Float32Array(n);
  for (let i = 0; i < n; i++) w[i] = randn(r) * std;
  return { rows, cols, w, g: new Float32Array(n), m: new Float32Array(n), v: new Float32Array(n), eff: w };
}

// Same quantiser as train.py. D = 1: Ternary Weight Networks (threshold 0.7*mean|w|, scale = mean |w|
// of the kept weights). D > 1: uniform grid out to 3*mean|w| with a least-squares scale.
export function quantize(w, d = D) {
  let s = 0;
  for (let i = 0; i < w.length; i++) s += Math.abs(w[i]);
  const mean = s / w.length, q = new Int8Array(w.length);
  if (d === 1) {
    let kept = 0, mass = 0;
    for (let i = 0; i < w.length; i++) {
      q[i] = w[i] > 0.7 * mean ? 1 : w[i] < -0.7 * mean ? -1 : 0;
      if (q[i]) { kept++; mass += Math.abs(w[i]); }
    }
    return { q, a: mass / Math.max(kept, 1) };
  }
  const m = (3 ** d - 1) / 2, k = m / (3 * mean || 1);
  let wq = 0, qq = 0;
  for (let i = 0; i < w.length; i++) {
    q[i] = Math.max(-m, Math.min(m, Math.round(w[i] * k)));
    wq += w[i] * q[i]; qq += q[i] * q[i];
  }
  return { q, a: wq / Math.max(qq, 1e-9) };
}

// ---------- model ----------
export function makeModel(text, { C, E, H }, seed = 1) {
  const vocab = [...new Set(text)].sort();
  if (!vocab.includes('\n')) vocab.unshift('\n');
  const V = vocab.length, r = rng(seed), idx = new Map(vocab.map((c, i) => [c, i]));
  const ids = Int32Array.from([...'\n'.repeat(C) + text].map(c => idx.get(c)));
  const P = [param(V, E, 0.5, r), param(C * E + 1, H, (C * E) ** -0.5, r),
             param(H + 1, H, H ** -0.5, r), param(H + 1, V, H ** -0.5, r)];
  const buf = n => new Float32Array(n);
  return { C, E, H, V, vocab, ids, P,
    x: buf(C * E), z1: buf(H), h1: buf(H), z2: buf(H), h2: buf(H), lg: buf(V),
    dlg: buf(V), dh2: buf(H), dh1: buf(H), dx: buf(C * E) };
}

// Forward weights: latent floats, or a*q when training quantised (gradients still flow to the floats).
export function setQuantized(model, on) {
  for (const p of model.P) {
    if (!on) { p.eff = p.w; p.scale = 1; continue; }
    const { q, a } = quantize(p.w);
    p.eff = Float32Array.from(q, t => a * t); p.scale = a;
  }
}

// out[j] = sum_i [x,1][i] * W[i][j]
function dense(x, p, out) {
  const n = x.length, m = p.cols, W = p.eff;
  for (let j = 0; j < m; j++) out[j] = W[n * m + j];
  for (let i = 0; i < n; i++) {
    const v = x[i]; if (v === 0) continue;
    for (let j = 0, r = i * m; j < m; j++) out[j] += v * W[r + j];
  }
}
// grad: G += [x,1] (outer) dy ; dx = W[:n] @ dy (skipped when dx is null)
function denseBack(x, dy, p, dx) {
  const n = x.length, m = p.cols, W = p.eff, G = p.g;
  for (let i = 0; i <= n; i++) {
    const v = i < n ? x[i] : 1, r = i * m;
    if (v !== 0) for (let j = 0; j < m; j++) G[r + j] += v * dy[j];
    if (dx && i < n) { let s = 0; for (let j = 0; j < m; j++) s += W[r + j] * dy[j]; dx[i] = s; }
  }
}

// One example: context starting at ids[pos], target ids[pos + C]. Accumulates grads, returns loss.
export function example(M, pos) {
  const { C, E, ids, P: [emb, w1, w2, w3] } = M;
  for (let k = 0; k < C; k++) { const t = ids[pos + k]; for (let e = 0; e < E; e++) M.x[k * E + e] = emb.eff[t * E + e]; }
  dense(M.x, w1, M.z1); for (let j = 0; j < M.H; j++) M.h1[j] = Math.max(M.z1[j], 0);
  dense(M.h1, w2, M.z2); for (let j = 0; j < M.H; j++) M.h2[j] = Math.max(M.z2[j], 0);
  dense(M.h2, w3, M.lg);
  const y = ids[pos + C];
  let mx = -Infinity; for (const v of M.lg) mx = Math.max(mx, v);
  let z = 0; for (let j = 0; j < M.V; j++) { M.dlg[j] = Math.exp(M.lg[j] - mx); z += M.dlg[j]; }
  for (let j = 0; j < M.V; j++) M.dlg[j] /= z;
  const loss = -Math.log(M.dlg[y] + 1e-12);
  M.dlg[y] -= 1;
  denseBack(M.h2, M.dlg, w3, M.dh2); for (let j = 0; j < M.H; j++) if (M.z2[j] <= 0) M.dh2[j] = 0;
  denseBack(M.h1, M.dh2, w2, M.dh1); for (let j = 0; j < M.H; j++) if (M.z1[j] <= 0) M.dh1[j] = 0;
  denseBack(M.x, M.dh1, w1, M.dx);
  for (let k = 0; k < C; k++) { const t = ids[pos + k]; for (let e = 0; e < E; e++) emb.g[t * E + e] += M.dx[k * E + e]; }
  return loss;
}

function adam(p, lr, t, n) { // grads are summed over the batch: divide by n
  const b1 = 0.9, b2 = 0.999, c1 = 1 - b1 ** t, c2 = 1 - b2 ** t;
  for (let i = 0; i < p.w.length; i++) {
    const g = p.g[i] / n;
    p.m[i] = b1 * p.m[i] + (1 - b1) * g; p.v[i] = b2 * p.v[i] + (1 - b2) * g * g;
    p.w[i] -= lr * (p.m[i] / c1) / (Math.sqrt(p.v[i] / c2) + 1e-8);
    p.g[i] = 0;
  }
}

// ---------- export ----------
export function exportModel(M, stop) {
  const ex = M.P.map(p => quantize(p.w));
  const t = [];                                            // each weight -> D trits {0,1,2}, low trit first
  for (const { q } of ex) for (const v of q) for (let k = 0, u = v + LEVELS; k < D; k++, u = Math.floor(u / 3)) t.push(u % 3);
  while (t.length % TRITS) t.push(1);                      // pad with zeros
  let w = '';
  for (let i = 0; i < t.length; i += TRITS) {
    let v = 0; for (let k = TRITS - 1; k >= 0; k--) v = v * 3 + t[i + k];
    w += ALPHABET[v];
  }
  const head = `lm text ${M.C} ${M.E} ${M.H} ${stop} ` + ex.map(e => +e.a.toPrecision(4)).join(' ') + ` t${D}`;
  return `${head}\n${JSON.stringify(M.vocab.join(''))}\n${w}`;
}

// ---------- training ----------
// text: training data. Items separated by newlines (stop=1) or blank lines (stop=2, auto-detected).
// 5% of the items are held out; the model returned is the checkpoint that scored best on them, so a
// model that starts memorising a small dataset is not what you get.
// onProgress({step, total, loss, val?, phase, samples?}) is called every `every` steps.
export function trainLM(text, { size = 'thread', steps = 3000, batch, lr, seed = 1,
                                every = 100, onProgress = () => {} } = {}) {
  const cfg = SIZES[size] || size;
  batch ??= cfg.batch ?? 32; lr ??= cfg.lr ?? 3e-3;
  text = text.replace(/\r/g, '').trim();
  const stop = (text.match(/\n\n/g) || []).length > 3 ? 2 : 1, sep = '\n'.repeat(stop), r = rng(seed + 1);
  const items = text.split(sep).filter(Boolean);
  for (let i = items.length - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [items[i], items[j]] = [items[j], items[i]]; }
  // Every item is preceded by C newlines, so it is learned from the same blank context it is generated from.
  const pad = '\n'.repeat(cfg.C), M = makeModel(items.map((t, i) => (i ? pad : '') + t + sep).join(''), cfg, seed);
  const pos = [], first = [];                               // window starts whose target is a real character
  let o = 0;
  for (const t of items) { first.push(pos.length); const n = [...t].length + stop; for (let p = 0; p < n; p++) pos.push(o + p); o += M.C + n; }
  const heldItems = items.length >= 40 ? Math.floor(items.length / 20) : 0;
  const span = heldItems ? first[items.length - heldItems] : pos.length, held = Math.min(pos.length - span, 3000);
  if (span < 50) throw new Error('need more training text (at least a few hundred characters)');
  const valLoss = () => {                                   // example() also adds to the grads: clear them after
    let l = 0; for (let i = 0; i < held; i++) l += example(M, pos[span + i]);
    for (const p of M.P) p.g.fill(0);
    return l / held;
  };
  const phases = [[false, steps, lr], [true, steps, lr / 3]];  // float warm-up, then quantised
  let done = 0, avg = null, best = null;
  for (const [quant, n, base] of phases) {
    for (const p of M.P) { p.m.fill(0); p.v.fill(0); }
    for (let s = 0; s < n; s++, done++) {
      setQuantized(M, quant);
      let loss = 0;
      for (let b = 0; b < batch; b++) loss += example(M, pos[Math.floor(r() * span)]);
      const rate = base * 0.5 * (1 + Math.cos(Math.PI * s / n));
      for (const p of M.P) adam(p, rate, s + 1, batch);
      avg = avg === null ? loss / batch : 0.98 * avg + 0.02 * loss / batch;
      const last = done === 2 * steps - 1;
      if (done % every === 0 || last) {
        const info = { step: done + 1, total: 2 * steps, loss: avg, phase: quant ? 'quantised' : 'float' };
        if (done % (every * 10) === 0 || last) {
          setQuantized(M, quant);
          if (held) info.val = valLoss();
          if (quant) {
            const text = exportModel(M, stop), m = parse(text), sr = rng(done);
            info.samples = Array.from({ length: 6 }, () => sample(m, 0.8, 200, sr));
            if (!best || !held || info.val < best.val) best = { val: info.val, text };
          }
        }
        onProgress(info);
      }
    }
  }
  return best.text;
}

// Run as a module Web Worker: postMessage({text, opts}) -> {type:'progress'|'done'|'error'}.
if (typeof WorkerGlobalScope !== 'undefined' && self instanceof WorkerGlobalScope) {
  self.onmessage = ({ data }) => {
    try {
      const model = trainLM(data.text, { ...data.opts, onProgress: p => self.postMessage({ type: 'progress', ...p }) });
      self.postMessage({ type: 'done', model });
    } catch (e) { self.postMessage({ type: 'error', message: e.message }); }
  };
}
