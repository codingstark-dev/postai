# postai: models in a post

Neural networks stored as plain text, small enough to paste into an X post, run by ~200 lines of
dependency-free JavaScript (`runtime.js`).

| Model | Length (X characters) | Held-out result | Before this round |
|---|---|---|---|
| `digits.txt` handwritten digits | 265 (one post) | **98.1%** MNIST test | 94.9% |
| `doodles.txt` 10 Quick, Draw! classes | 274 (one post) | **90.2%** test | 84.2% |
| `names.txt` name generator | 18,560 (long post) | **2.01** nats/char | 2.17 |
| `tunes.txt` folk tunes in ABC | 16,758 (long post) | **1.22** nats/char | 1.49 |
| `doodlegen.txt` doodle generator | 20,912 (long post) | **0.302** nats/pixel (−ELBO) | 0.313* |

Text and image numbers are on items the model never saw (5% held out after shuffling; lower is better).
The "before" text numbers are the old settings retrained on the same unbiased split (the old split held out the most popular names, and the old name model had memorised its training set: 2.47 there).
\* Ternary version trained half as long; at equal training time the gain is 0.313 → 0.306.

## What moved accuracy (and what did not)

Measured with everything else fixed. Classifier numbers are MNIST test accuracy at the same post length.

| Change | Effect | Characters it costs |
|---|---|---|
| Full 28×28 input and a third conv layer (`4-6-8`) instead of 14×14 with two | 94.3% → 96.2% | 0 |
| Deskew the digit with image moments before classifying | +0.6 | 0 |
| Vote over the 9 one-pixel shifts of the input | +0.7 to +0.9 (digits), +1.3 (doodles) | 0 |
| Train with mirror images and vote on the mirror too (doodles) | 87.5% → 90.2% | 0 |
| 27-level weights, a third as many, for generators | names 2.29 → 2.17, tunes 1.49 → 1.27 | 0 |
| Dropout 0.2 and longer training on the long-post generators | names 2.05 → 2.03, tunes 1.27 → 1.23 | 0 |
| Start every item from a blank context in training, as in generation | names 2.03 → 2.01; browser long size 2.00 → 1.87 | 0 |
| Browser trainer: batch 128 and learning rate 0.01 for small sizes | thread 2.12 → 2.00 | 0 |

Tried and dropped because they stayed within run-to-run noise (about ±0.3 points): knowledge
distillation from a 99.3% teacher, a learning-rate ramp into quantisation, other ternary thresholds
(0.5, 1.0), weight decay, parameter-free normalisation layers, global average pooling (much worse),
multi-trit biases (worse), and 5/9/27-level weights for the classifiers (worse than ternary there).

## Where the ideas came from

- Deeper, narrower conv stacks win at tiny sizes: [Parameter-Efficient MNIST](https://github.com/JoshWarn/Parameter-Efficient-MNIST) (99% with 697 float parameters, 5 conv layers).
- Ternary thresholds and scales: Ternary Weight Networks; absmean vs. alternatives in [BitNet b1.58 Reloaded](https://arxiv.org/abs/2407.09527) and [When are 1.58 bits enough?](https://arxiv.org/abs/2411.05882).
- Distillation for ternary nets: [TernaryBERT](https://arxiv.org/abs/2009.12812), [FTerViT](https://arxiv.org/abs/2605.21171). It did not help at this size.
- Deskewing is the classic MNIST preprocessing step from LeCun's benchmark table.

## Data

- Digits: [MNIST](https://huggingface.co/datasets/ylecun/mnist) (LeCun, Cortes, Burges).
- Doodles: [Quick, Draw!](https://github.com/googlecreativelab/quickdraw-dataset) by Google, CC BY 4.0.
- Names: `names.txt` from [makemore](https://github.com/karpathy/makemore) (MIT); `examples/names.txt` is a 4,000-name sample of it.
- Tunes: the [Nottingham folk tune dataset](https://github.com/jukedeck/nottingham-dataset) in ABC notation.

## Use

```bash
python3 -m http.server 8000          # then open http://localhost:8000
node check.mjs                       # JS runtime reproduces the Python outputs for every model
bun trainer.test.mjs                 # JS trainer: gradients, quantiser, file round-trip
bun train-cli.mjs my.txt --size thread --out models/mine.txt     # train a text generator
python3 train.py digits DATA_DIR     # retrain a shipped model (needs MLX and the datasets)
```
