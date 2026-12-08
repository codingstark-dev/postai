#!/usr/bin/env bun
// Train a postai text generator from the terminal (Bun or Node).
//   bun train-cli.mjs examples/names.txt --size long --steps 4000 --out models/mynames.txt
// --size post | thread | long   (fits one post / a thread / a long post)
import { readFileSync, writeFileSync } from 'node:fs';
import { trainLM, SIZES } from './trainer.js';
import { postLength } from './runtime.js';

const args = process.argv.slice(2), flag = (k, d) => { const i = args.indexOf(`--${k}`); return i >= 0 ? args[i + 1] : d; };
const input = args.find((a, i) => !a.startsWith('--') && !args[i - 1]?.startsWith('--'));
const size = flag('size', 'thread'), steps = +flag('steps', 3000), out = flag('out');
if (!input || !SIZES[size]) {
  console.error('usage: bun train-cli.mjs <text-file> [--size post|thread|long] [--steps 3000] [--out model.txt]');
  process.exit(1);
}
const t0 = performance.now();
const model = trainLM(readFileSync(input, 'utf8'), {
  size, steps, every: 200,
  onProgress: p => {
    process.stderr.write(`\r${p.phase.padEnd(7)} ${String(p.step).padStart(6)}/${p.total}  loss ${p.loss.toFixed(3)}${p.val ? `  held-out ${p.val.toFixed(3)}` : ''}  ` +
      `${((performance.now() - t0) / 1000).toFixed(0)}s   `);
    if (p.samples) process.stderr.write(`\n  ${p.samples.join(' · ')}\n`);
  },
});
process.stderr.write(`\ndone in ${((performance.now() - t0) / 1000).toFixed(1)}s · ${postLength(model)} characters\n`);
if (out) writeFileSync(out, model); else process.stdout.write(model + '\n');
