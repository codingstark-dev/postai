// postai runtime: parse a model file (3 lines: header, labels/vocab, weight characters) and run it.
import { ALPHABET } from './alphabet.js';

const TRITS = 6;
const INDEX = new Map([...ALPHABET].map((c, i) => [c, i]));

// X's weighted length: letters below U+1100 count 1, everything else (emoji, CJK...) counts 2.
export function postLength(text) {
  let n = 0;
  for (const g of new Intl.Segmenter().segment(text)) n += g.segment.codePointAt(0) < 0x1100 && [...g.segment].length === 1 ? 1 : 2;
  return n;
}

// Weights line -> one Int8Array per shape. Each character holds 6 trits; a weight is D of them
// (balanced ternary, low trit first): D = 1 gives {-1, 0, 1}, D = 3 gives 27 levels, -13..13.
function weights(chars, shapes, D = 1) {
  const need = shapes.reduce((a, s) => a + s.reduce((x, y) => x * y, 1), 0) * D;
  const cs = [...chars];
  if (cs.length * TRITS < need) throw new Error(`weights line is too short: ${cs.length} characters, needs ${Math.ceil(need / TRITS)}`);
  const t = new Int8Array(cs.length * TRITS);
  cs.forEach((c, i) => {
    let v = INDEX.get(c);
    if (v === undefined) throw new Error(`"${c}" is not a weight character`);
    for (let k = 0; k < TRITS; k++, v = Math.floor(v / 3)) t[i * TRITS + k] = (v % 3) - 1;
  });
  const w = new Int8Array(need / D);
  for (let i = 0; i < w.length; i++) for (let k = D - 1; k >= 0; k--) w[i] = w[i] * 3 + t[i * D + k];
  let o = 0;
  return shapes.map(s => { const n = s.reduce((x, y) => x * y, 1); return w.subarray(o, o += n); });
}

export function parse(text) {
  const lines = text.replace(/\r/g, '').trim().split('\n');
  if (lines.length < 3) throw new Error('a model file has 3 lines: header, labels, weights');
  const head = lines[0].trim().split(/\s+/), line2 = lines[1].trim(), w = lines.slice(2).join('').trim();
  const kind = head[0], num = i => Number(head[i]);
  const D = /^t\d$/.test(head.at(-1)) ? Number(head.pop()[1]) : 1;   // trits per weight (older files: 1)
  if (kind === 'cnn') {
    // cnn <chans> <box> <centre> <opts>: conv widths; longest side of the drawing in the 28x28 frame;
    // centre 'mass' (MNIST) or 'box' (Quick, Draw!); opts 'd' = deskew the input, 'f' = also vote on its mirror image
    const chans = head[1].split('-').map(Number), box = num(2), centre = head[3] || 'mass', opts = head[4] || '';
    const labels = /\s/.test(line2) ? line2.split(/\s+/) : [...new Intl.Segmenter().segment(line2)].map(g => g.segment);
    const r = 28 >> chans.length, ins = [1, ...chans];
    const ws = weights(w, [...chans.map((o, i) => [o * 9 * ins[i]]), [r * r * chans.at(-1) * labels.length]], D);
    return { kind, chans, box, centre, opts, labels, ks: ws.slice(0, -1), fc: ws.at(-1) };
  }
  if (kind === 'lm') {
    const fmt = head[1], C = num(2), E = num(3), H = num(4), stop = num(5), scales = head.slice(6, 10).map(Number);
    const vocab = [...JSON.parse(line2)], V = vocab.length;
    const [emb, w1, w2, w3] = weights(w, [[V * E], [(C * E + 1) * H], [(H + 1) * H], [(H + 1) * V]], D);
    return { kind, fmt, C, E, H, V, stop, scales, vocab, emb, w1, w2, w3 };
  }
  if (kind === 'gen') {
    const Z = num(1), H = num(2), scales = head.slice(3, 6).map(Number), labels = line2.split(/\s+/), N = labels.length;
    const [d1, d2, d3] = weights(w, [[(N + Z + 1) * H], [(H + 1) * H], [(H + 1) * 784]], D);
    return { kind, Z, H, N, scales, labels, d1, d2, d3 };
  }
  throw new Error(`unknown model kind "${kind}"`);
}

// y = scale * ([x, 1] @ W), W is (n+1) x m ternary; optional ReLU.
function dense(x, W, m, scale, relu) {
  const n = x.length, y = new Float64Array(m);
  for (let i = 0; i <= n; i++) {
    const v = i < n ? x[i] : 1;
    if (v === 0) continue;
    for (let j = 0, r = i * m; j < m; j++) y[j] += v * W[r + j];
  }
  for (let j = 0; j < m; j++) { y[j] *= scale; if (relu && y[j] < 0) y[j] = 0; }
  return y;
}

// ---- cnn: x is 784 floats (28x28, 0..1 white-on-black). Returns logits. ----
function convReluPool(x, H, W, C, k, O) {
  const y = new Float32Array(H * W * O);
  for (let i = 0; i < H; i++) for (let j = 0; j < W; j++) for (let o = 0; o < O; o++) {
    let s = 0;
    for (let di = 0; di < 3; di++) for (let dj = 0; dj < 3; dj++) {
      const ii = i + di - 1, jj = j + dj - 1;
      if (ii < 0 || jj < 0 || ii >= H || jj >= W) continue;
      for (let c = 0; c < C; c++) s += x[(ii * W + jj) * C + c] * k[((o * 3 + di) * 3 + dj) * C + c];
    }
    y[(i * W + j) * O + o] = Math.max(s, 0);
  }
  const h = H >> 1, w = W >> 1, p = new Float32Array(h * w * O);
  for (let i = 0; i < h; i++) for (let j = 0; j < w; j++) for (let o = 0; o < O; o++)
    p[(i * w + j) * O + o] = Math.max(
      y[((2 * i) * W + 2 * j) * O + o], y[((2 * i) * W + 2 * j + 1) * O + o],
      y[((2 * i + 1) * W + 2 * j) * O + o], y[((2 * i + 1) * W + 2 * j + 1) * O + o]);
  return p;
}
function logits(m, x) {
  let h = x, side = 28, c = 1;
  m.chans.forEach((o, i) => { h = convReluPool(h, side, side, c, m.ks[i], o); side >>= 1; c = o; });
  const N = m.labels.length, out = new Array(N).fill(0);
  for (let i = 0; i < h.length; i++) for (let o = 0; o < N; o++) out[o] += h[i] * m.fc[i * N + o];
  return out;
}
// Vote over the 9 one-pixel shifts of the input (and their mirror images with opts 'f'): a few points
// of accuracy for zero extra characters. Each pass is scaled to unit RMS so the votes are comparable.
export function classify(m, x) {
  const tot = new Array(m.labels.length).fill(0), s = new Float32Array(784);
  for (const flip of m.opts.includes('f') ? [false, true] : [false])
    for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
      for (let i = 0; i < 28; i++) for (let j = 0; j < 28; j++) {
        const sj = (j - dx + 28) % 28;
        s[i * 28 + j] = x[((i - dy + 28) % 28) * 28 + (flip ? 27 - sj : sj)];
      }
      const l = logits(m, s), rms = Math.sqrt(l.reduce((a, v) => a + v * v, 0) / l.length) || 1;
      l.forEach((v, o) => tot[o] += v / rms);
    }
  return tot;
}
// Shear the rows about the centre of mass so the drawing's principal axis is vertical (same as train.py).
export function deskew(x) {
  let m = 1e-9, cx = 0, cy = 0;
  for (let i = 0; i < 28; i++) for (let j = 0; j < 28; j++) { const v = x[i * 28 + j]; m += v; cx += v * j; cy += v * i; }
  cx /= m; cy /= m;
  let xy = 0, yy = 1e-9;
  for (let i = 0; i < 28; i++) for (let j = 0; j < 28; j++) { const v = x[i * 28 + j]; xy += v * (j - cx) * (i - cy); yy += v * (i - cy) ** 2; }
  const a = xy / yy, out = new Float32Array(784), at = (i, j) => j >= 0 && j < 28 ? x[i * 28 + j] : 0;
  for (let i = 0; i < 28; i++) for (let j = 0; j < 28; j++) {
    const sx = j + a * (i - cy), j0 = Math.floor(sx), f = sx - j0;
    out[i * 28 + j] = at(i, j0) * (1 - f) + at(i, j0 + 1) * f;
  }
  return out;
}

// ---- lm ----
export function lmLogits(m, ctx) {
  const [se, s1, s2, s3] = m.scales, x = new Float64Array(m.C * m.E);
  ctx.forEach((id, k) => { for (let e = 0; e < m.E; e++) x[k * m.E + e] = se * m.emb[id * m.E + e]; });
  return dense(dense(dense(x, m.w1, m.H, s1, true), m.w2, m.H, s2, true), m.w3, m.V, s3, false);
}
export function sample(m, temperature = 0.8, maxLen = 800, rand = Math.random) {
  const nl = m.vocab.indexOf('\n'), ctx = new Array(m.C).fill(nl);
  let out = '', run = 0;
  while (out.length < maxLen) {
    const l = lmLogits(m, ctx), mx = Math.max(...l);
    const p = l.map(v => Math.exp((v - mx) / temperature)), z = p.reduce((a, b) => a + b);
    let r = rand() * z, id = 0;
    while ((r -= p[id]) > 0 && id < p.length - 1) id++;
    const ch = m.vocab[id];
    run = ch === '\n' ? run + 1 : 0;
    if (run >= m.stop) break;
    out += ch; ctx.shift(); ctx.push(id);
  }
  return out.trim();
}

// ---- gen: label index + latent z -> 784 pixel probabilities (28x28) ----
export function generate(m, label, z) {
  const x = new Float64Array(m.N + m.Z); x[label] = 1; z.forEach((v, i) => x[m.N + i] = v);
  const [s1, s2, s3] = m.scales;
  return dense(dense(dense(x, m.d1, m.H, s1, true), m.d2, m.H, s2, true), m.d3, 784, s3, false).map(v => 1 / (1 + Math.exp(-v)));
}
export const gaussian = (rand = Math.random) => Math.sqrt(-2 * Math.log(1 - rand())) * Math.cos(2 * Math.PI * rand());
