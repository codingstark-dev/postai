// Checks for trainer.js: analytic gradients match numeric ones, training lowers the loss,
// and the exported file parses and samples in the player runtime.   Run: bun trainer.test.mjs
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { makeModel, setQuantized, example, trainLM, quantize, exportModel } from './trainer.js';
import { parse, sample, postLength } from './runtime.js';

// 1. Gradient check on a tiny float model (float64 math would be tighter; float32 needs a loose tolerance).
const M = makeModel('hello world\nhola mundo\n', { C: 3, E: 2, H: 5 }, 7);
setQuantized(M, false);
const pos = 4;
example(M, pos);
const grads = M.P.map(p => Float32Array.from(p.g));   // snapshot: the perturbed calls below accumulate too
let worst = 0;
for (const [k, p] of M.P.entries()) for (let i = 0; i < p.w.length; i += 3) {
  const g = grads[k][i], o = p.w[i], h = 1e-2;
  p.w[i] = o + h; const lp = example(M, pos); p.w[i] = o - h; const lm = example(M, pos); p.w[i] = o;
  worst = Math.max(worst, Math.abs((lp - lm) / (2 * h) - g) / Math.max(1, Math.abs(g)));
}
for (const p of M.P) p.g.fill(0);
assert.ok(worst < 2e-2, `gradient mismatch ${worst}`);
console.log(`ok  gradients match (worst relative error ${worst.toExponential(1)})`);

// 2. Quantizer matches train.py semantics on a known vector.
const { q, a } = quantize(Float32Array.from([0.9, -0.1, 0.05, -0.8, 0.3]), 1);   // mean|w| = 0.43, d = 0.301
assert.deepEqual([...q], [1, 0, 0, -1, 0]); assert.ok(Math.abs(a - 0.85) < 1e-6);
console.log('ok  ternary quantizer');

// 2b. 27-level weights survive the trip through the text format: export -> parse gives back the same integers.
const R = makeModel('abcabcabc abc\n'.repeat(8), { C: 2, E: 2, H: 3 }, 3);
const back = parse(exportModel(R, 1)), want = R.P.map(p => quantize(p.w).q);
[back.emb, back.w1, back.w2, back.w3].forEach((w, i) => assert.deepEqual([...w], [...want[i]]));
assert.ok(want.some(w => w.some(v => Math.abs(v) > 1)), 'expected more than three levels');
console.log('ok  27-level weights round-trip through the file format');

// 3. Training lowers the loss, and the export runs in the player.
const text = readFileSync(new URL('./examples/names.txt', import.meta.url), 'utf8');
const losses = [], vals = [];
const t0 = performance.now();
const model = trainLM(text, { size: 'post', steps: 400, every: 50, onProgress: p => { losses.push(p.loss); if (p.val) vals.push(p.val); } });
const secs = ((performance.now() - t0) / 1000).toFixed(1);
assert.ok(losses.at(-1) < losses[0] - 0.5, `loss did not drop: ${losses[0]} -> ${losses.at(-1)}`);
assert.ok(vals.length && vals.at(-1) < vals[0], 'held-out loss should fall');
assert.ok(postLength(model) <= 280, `post size must fit one post, got ${postLength(model)}`);
const m = parse(model);
const names = Array.from({ length: 5 }, () => sample(m, 0.8, 30));
console.log(`ok  trained 'post' size in ${secs}s: loss ${losses[0].toFixed(2)} -> ${losses.at(-1).toFixed(2)}, ` +
            `held-out ${vals.at(-1).toFixed(2)}, ${postLength(model)} chars, samples: ${names.join(', ')}`);
