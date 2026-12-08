// Parity check: for every models/<name>.txt, the JS runtime must reproduce the MLX outputs in <name>.check.json.
import { readFileSync, readdirSync } from 'node:fs';
import { parse, classify, deskew, lmLogits, generate, postLength } from './runtime.js';

const dir = new URL('./models/', import.meta.url);
const maxDiff = (a, b) => Math.max(...a.map((v, i) => Math.abs(v - b[i])));
let failed = 0;
for (const f of readdirSync(dir).filter(f => f.endsWith('.txt'))) {
  const text = readFileSync(new URL(f, dir), 'utf8'), m = parse(text);
  const c = JSON.parse(readFileSync(new URL(f.replace('.txt', '.check.json'), dir), 'utf8'));
  let ok, info;
  if (m.kind === 'cnn') {
    const got = c.x.map(img => { const l = classify(m, img.flat()); return l.indexOf(Math.max(...l)); });
    const bad = got.filter((p, i) => p !== c.pred[i]).length;
    const dd = c.raw ? Math.max(...c.raw.map((img, i) => maxDiff([...deskew(img.flat())], c.deskewed[i].flat()))) : 0;
    ok = bad === 0 && dd < 1e-3; info = `${20 - bad}/20 predictions match` + (c.raw ? `, deskew diff ${dd.toExponential(0)}` : '');
  } else if (m.kind === 'lm') {
    const d = Math.max(...c.ctx.map((ctx, i) => maxDiff([...lmLogits(m, ctx)], c.logits[i])));
    ok = d < 1e-2; info = `max logit diff ${d.toExponential(1)}`;
  } else {
    const d = Math.max(...c.y.map((y, i) => maxDiff([...generate(m, y, c.z[i])], c.px[i])));
    ok = d < 1e-3; info = `max pixel diff ${d.toExponential(1)}`;
  }
  console.log(`${ok ? 'ok  ' : 'FAIL'} ${f.padEnd(15)} ${m.kind.padEnd(4)} ${info.padEnd(26)} post length ${postLength(text)}`);
  failed += !ok;
}
process.exit(failed ? 1 : 0);
