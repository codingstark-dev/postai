# postai: train tiny ternary models that live in plain text (an X post / a .txt file).
#
#   python3 train.py digits   DATA      MNIST classifier      -> models/digits.txt   (one 280-char post)
#   python3 train.py doodles  DATA      Quick, Draw! classifier -> models/doodles.txt (one 280-char post)
#   python3 train.py names    DATA      name generator        -> models/names.txt    (long post)
#   python3 train.py tunes    DATA      folk-tune generator   -> models/tunes.txt    (long post)
#   python3 train.py doodlegen DATA     doodle image generator -> models/doodlegen.txt (long post)
#
# File format (3 lines):
#   1: header   "<kind> <params...>"              e.g. "cnn 4-6-8 20 mass d"
#   2: labels / vocab (kind-specific, may be empty)
#   3: weights: each character of a fixed 729-letter alphabet carries 6 trits (3^6 = 729).
#      Classifiers use 1 trit per weight (ternary). Generators use 3 trits per weight (27 levels,
#      header ends in "t3"): at the same post length, a third as many 27-level weights score much
#      better on held-out text than ternary ones (measured, see README).
import io, os, sys, json, glob, re, unicodedata as u
import numpy as np
import mlx.core as mx, mlx.nn as nn, mlx.optimizers as optim

TRITS = 6
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models')

# ---------- codec ----------
def alphabet():
    # Letters below U+1100 (X counts each as 1 of 280), stable under NFC/NFKC, left-to-right.
    out = [chr(cp) for cp in range(0xA1, 0x1100)
           if u.category(chr(cp))[0] == 'L' and not u.combining(chr(cp))
           and u.normalize('NFKC', chr(cp)) == chr(cp) and u.bidirectional(chr(cp)) == 'L']
    return ''.join(out[:3 ** TRITS])

def encode(arrays, D=1):
    # each weight is an integer in [-m, m], m = (3^D - 1) / 2, written as D balanced trits, low trit first
    abc = alphabet(); m = (3 ** D - 1) // 2
    u = np.concatenate([a.ravel() for a in arrays]).astype(int) + m
    t = np.stack([(u // 3 ** k) % 3 for k in range(D)], 1).ravel()           # trits as {0,1,2}
    t = np.concatenate([t, np.ones((-len(t)) % TRITS, int)])                 # pad with zeros
    return ''.join(abc[sum(int(d) * 3 ** k for k, d in enumerate(g))] for g in t.reshape(-1, TRITS))

# ---------- quantised training ----------
def quant(w, D=1):  # -> (integer levels in [-m, m], layer scale); the stored weight is scale * level
    if D == 1:      # Ternary Weight Networks: threshold 0.7 * mean|w|, scale = mean |w| of the kept weights
        d = 0.7 * mx.mean(mx.abs(w))
        q = mx.where(w > d, 1.0, mx.where(w < -d, -1.0, 0.0))
        return q, mx.sum(mx.abs(w) * mx.abs(q)) / mx.maximum(mx.sum(mx.abs(q)), 1)
    m = (3 ** D - 1) // 2                                # uniform grid out to 3 * mean|w|, least-squares scale
    q = mx.clip(mx.round(w * m / (3 * mx.mean(mx.abs(w)))), -m, m)
    return q, mx.sum(w * q) / mx.maximum(mx.sum(q * q), 1e-9)

def ternary(w, D=1):
    q, a = quant(w, D)
    return w + mx.stop_gradient(a * q - w)            # straight-through estimator

def export(w, D=1):  # -> (levels int8, scale float). Same MLX float32 ops as training: a NumPy float64
    q, a = quant(w, D)   # threshold flips the odd weight sitting right on a boundary, and the JS output drifts.
    return np.array(q).astype(np.int8), a.item()

def one(x):  # append a constant-1 column: the next layer's ternary row acts as its bias
    return mx.concatenate([x, mx.ones((x.shape[0], 1))], 1)

def fit(net, loss, batches, phases):
    # phases: [(quantised?, steps, lr)]; float warm-up first, then ternary fine-tune.
    for q, steps, lr in phases:
        net.q = q
        opt = optim.Adam(learning_rate=lr)
        lg = nn.value_and_grad(net, loss)
        for s in range(steps):
            opt.learning_rate = lr * 0.5 * (1 + np.cos(np.pi * s / steps))
            l, g = lg(net, *next(batches)); opt.update(net, g); mx.eval(net.parameters())
            if s % 1000 == 0: print(f'  {"ternary" if q else "float  "} step {s:5d}  loss {l.item():.3f}', flush=True)
    net.q = True

def save(name, header, line2, trit_arrays, check, D=1):
    os.makedirs(OUT, exist_ok=True)
    body = f'{header}\n{line2}\n{encode(trit_arrays, D)}'
    open(f'{OUT}/{name}.txt', 'w').write(body)
    json.dump(check, open(f'{OUT}/{name}.check.json', 'w'))
    write_alphabet_js()
    print(f'\nwrote models/{name}.txt  ({len(body)} chars, {sum(a.size for a in trit_arrays)} weights)')

def write_alphabet_js():
    open(os.path.join(os.path.dirname(OUT), 'alphabet.js'), 'w').write(
        f'export const ALPHABET = {json.dumps(alphabet(), ensure_ascii=False)};\n')

def fmt(x, digits=6): return f'{x:.{digits}g}'

# ---------- data ----------
def mnist(d):
    import pyarrow.parquet as pq
    from PIL import Image
    def load(p):
        t = pq.read_table(p).to_pydict()
        x = np.stack([np.array(Image.open(io.BytesIO(i['bytes'])), np.float32) / 255 for i in t['image']])
        return x, np.array(t['label'], np.int32)
    return load(f'{d}/mnist/train.parquet'), load(f'{d}/mnist/test.parquet')

DOODLES = [('cat', '🐱'), ('house', '🏠'), ('tree', '🌳'), ('fish', '🐟'), ('star', '⭐'),
           ('car', '🚗'), ('apple', '🍎'), ('flower', '🌸'), ('sun', '🌞'), ('clock', '⏰')]

def quickdraw(d, n=12000):
    xs, ys = [], []
    for i, (c, _) in enumerate(DOODLES):
        raw = open(f'{d}/qd/{c}.npy.part', 'rb').read()
        hl = 10 + int.from_bytes(raw[8:10], 'little')               # .npy v1 header length
        a = np.frombuffer(raw[hl:hl + 784 * n], np.uint8).reshape(-1, 28, 28)
        xs.append(a.astype(np.float32) / 255); ys.append(np.full(len(a), i, np.int32))
    x, y = np.concatenate(xs), np.concatenate(ys)
    p = np.random.default_rng(1).permutation(len(x)); x, y = x[p], y[p]
    k = len(x) // 10
    return (x[k:], y[k:]), (x[:k], y[:k])

# ---------- kind: cnn (classifier) ----------
# 28x28 input -> [3x3 conv, ReLU, 2x2 max-pool] per entry of `chans` -> flatten -> linear. No biases and
# no scales: every op is positively homogeneous, so the predicted class does not depend on them.
# Two things cost zero characters and are worth ~2-4 points (measured, see README):
#   opts 'd'  deskew the input with image moments (classic MNIST preprocessing; digits only)
#   opts 'f'  the classes are mirror-symmetric: train with flips and also vote over the mirrored input
#   always    vote over the 9 one-pixel shifts of the input (test-time augmentation)
def maxpool(x):
    h, w = x.shape[1] // 2, x.shape[2] // 2
    return x[:, :2 * h, :2 * w].reshape(x.shape[0], h, 2, w, 2, x.shape[3]).max((2, 4))

def shift(x, rng, r):
    out = np.empty_like(x)
    for i, (dy, dx) in enumerate(rng.integers(-r, r + 1, (len(x), 2))):
        out[i] = np.roll(x[i], (dy, dx), (0, 1))
    return out

def deskew(x):  # (n,28,28): shear rows about the centre of mass so the principal axis is vertical
    n = len(x); ys, xs = np.mgrid[0:28, 0:28].astype(np.float32)
    m = x.sum((1, 2)) + 1e-9
    cx = (x * xs).sum((1, 2)) / m; cy = (x * ys).sum((1, 2)) / m
    dx = xs[None] - cx[:, None, None]; dy = ys[None] - cy[:, None, None]
    a = (x * dx * dy).sum((1, 2)) / ((x * dy * dy).sum((1, 2)) + 1e-9)
    sx = xs[None] + a[:, None, None] * dy                      # source column of each output pixel
    x0 = np.floor(sx).astype(int); f = sx - x0
    r = np.arange(28)[None, :, None]; i = np.arange(n)[:, None, None]
    g = lambda c: np.where((c >= 0) & (c < 28), x[i, r, np.clip(c, 0, 27)], 0)
    return (g(x0) * (1 - f) + g(x0 + 1) * f).astype(np.float32)

class CNN(nn.Module):
    def __init__(s, chans, N):
        super().__init__(); s.q = False
        s.k = [mx.random.normal((o, 3, 3, c)) * (9 * c) ** -0.5 for c, o in zip((1,) + chans, chans)]
        r = 28 >> len(chans)
        s.fc = mx.random.normal((r * r * chans[-1], N)) * (r * r * chans[-1]) ** -0.5
    def __call__(s, x):
        f = ternary if s.q else (lambda w: w)
        for k in s.k: x = maxpool(nn.relu(mx.conv2d(x, f(k), padding=1)))
        return x.reshape(x.shape[0], -1) @ f(s.fc)

def vote(net, x, flip):  # summed unit-RMS logits over 9 shifts (x2 mirrored); runtime.js does the same
    tot = 0
    for xf in ([x, x[:, :, ::-1]] if flip else [x]):
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                xs = np.roll(xf, (dy, dx), (1, 2)); out = []
                for i in range(0, len(xs), 2000):
                    lo = net(mx.array(xs[i:i + 2000, ..., None]))
                    out.append(np.array(lo / mx.sqrt(mx.mean(lo * lo, axis=1, keepdims=True))))
                tot = tot + np.concatenate(out)
    return tot

def train_cnn(name, train, test, labels, box, centre, opts, epochs, chans=(4, 6, 8), seeds=3):
    (xtr, ytr), (xte, yte) = train, test
    raw = xte[:3]
    if 'd' in opts: xtr, xte = deskew(xtr), deskew(xte)
    flip = 'f' in opts
    (xva, yva), (xtr, ytr) = (xtr[:5000], ytr[:5000]), (xtr[5000:], ytr[5000:])   # choose the seed on held-out data
    loss = lambda m, x, y: nn.losses.cross_entropy(m(x), y, reduction='mean')
    best = None
    for seed in range(seeds):
        rng = np.random.default_rng(seed); mx.random.seed(seed)
        net = CNN(chans, len(labels))
        def batches():
            while True:
                X = shift(xtr, rng, 1)
                if flip: m = rng.random(len(X)) < 0.5; X[m] = X[m, :, ::-1]
                p = rng.permutation(len(X))
                for i in range(0, len(X) - 127, 128): yield mx.array(X[p[i:i + 128], ..., None]), mx.array(ytr[p[i:i + 128]])
        epoch = len(xtr) // 128
        fit(net, loss, batches(), [(False, epochs[0] * epoch, 2e-3), (True, epochs[1] * epoch, 5e-4)])
        ts = [export(w)[0] for w in net.k + [net.fc]]
        net.k = [mx.array(t.astype(np.float32)) for t in ts[:-1]]; net.fc = mx.array(ts[-1].astype(np.float32)); net.q = False
        va = float((vote(net, xva, flip).argmax(1) == yva).mean())
        print(f'seed {seed}: held-out accuracy {va:.4f}', flush=True)
        if not best or va > best[0]: best = (va, net, ts)
    _, net, ts = best
    one_pass = float((np.concatenate([np.array(net(mx.array(xte[i:i + 2000, ..., None]))) for i in range(0, len(xte), 2000)]).argmax(1) == yte).mean())
    pred = vote(net, xte, flip).argmax(1)
    print(f'test accuracy {float((pred == yte).mean()):.4f}  (single pass, no voting: {one_pass:.4f})')
    check = {'x': xte[:20].round(6).tolist(), 'pred': pred[:20].tolist()}
    if 'd' in opts: check.update(raw=raw.round(6).tolist(), deskewed=deskew(raw).round(5).tolist())
    save(name, f'cnn {"-".join(map(str, chans))} {box} {centre} {opts or "-"}', ''.join(labels), ts, check)

# ---------- kind: lm (character-level, window MLP) ----------
class LM(nn.Module):
    def __init__(s, V, C, E, H, D):
        super().__init__(); s.q = False; s.C = C; s.D = D; s.drop = 0.0
        s.emb = mx.random.normal((V, E)) * 0.5
        s.w1 = mx.random.normal((C * E + 1, H)) * (C * E) ** -0.5
        s.w2 = mx.random.normal((H + 1, H)) * H ** -0.5
        s.w3 = mx.random.normal((H + 1, V)) * H ** -0.5
    def __call__(s, ctx):
        f = (lambda w: ternary(w, s.D)) if s.q else (lambda w: w)
        d = (lambda h: h * (mx.random.uniform(shape=h.shape) > s.drop) / (1 - s.drop)) if s.drop else (lambda h: h)
        x = f(s.emb)[ctx].reshape(ctx.shape[0], -1)
        h = d(nn.relu(one(x) @ f(s.w1)))
        h = d(nn.relu(one(h) @ f(s.w2)))
        return one(h) @ f(s.w3)

def train_lm(name, text, fmt_, stop, C, E, H, steps, D=3, drop=0.0):
    sep = '\n' * stop; items = [t for t in text.split(sep) if t]
    np.random.default_rng(0).shuffle(items)                  # unbiased split: hold out 5% of the items
    vocab = ''.join(sorted(set(text))); V = len(vocab)
    def windows(its):   # every item starts from a blank (all-newline) context, exactly as it is generated
        return np.concatenate([np.lib.stride_tricks.sliding_window_view(
            np.array([vocab.index(c) for c in '\n' * C + t + sep], np.int32), C + 1) for t in its])
    k = max(1, len(items) // 20); val, tr = windows(items[:k]), windows(items[k:])
    rng = np.random.default_rng(0); mx.random.seed(0)
    net = LM(V, C, E, H, D); net.drop = drop
    def batches():
        while True:
            b = tr[rng.integers(0, len(tr), 512)]; yield mx.array(b[:, :-1]), mx.array(b[:, -1])
    loss = lambda m, x, y: nn.losses.cross_entropy(m(x), y, reduction='mean')
    def held_out():
        net.drop, d = 0.0, net.drop
        v = sum(float(nn.losses.cross_entropy(net(mx.array(val[i:i + 4000, :-1])), mx.array(val[i:i + 4000, -1]), reduction='sum'))
                for i in range(0, len(val), 4000)) / len(val)
        net.drop = d; return v
    fit(net, loss, batches(), [(False, steps, 3e-3)]); net.q = False; fl = held_out()
    fit(net, loss, batches(), [(True, steps, 1e-3)]); net.drop = 0.0
    print(f'held-out loss: {held_out():.3f} nats/char quantised ({fl:.3f} before quantising)')
    ex = [export(w, D) for w in (net.emb, net.w1, net.w2, net.w3)]
    ctx = val[:5, :-1]
    check = {'ctx': ctx.tolist(), 'logits': np.array(net(mx.array(ctx))).round(5).tolist()}
    save(name, f'lm {fmt_} {C} {E} {H} {stop} ' + ' '.join(fmt(s) for _, s in ex) + f' t{D}',
         json.dumps(vocab, ensure_ascii=False), [t for t, _ in ex], check, D)

def tunes_text(d):
    keep = re.compile(r'^(M|L|K):')
    tunes = []
    for f in sorted(glob.glob(f'{d}/nottingham-dataset-master/ABC_cleaned/*.abc')):
        for t in open(f, encoding='latin-1').read().split('X:')[1:]:
            head, body = [], []
            for line in t.splitlines()[1:]:
                if re.match(r'^[A-Za-z]:', line):
                    if keep.match(line) and not body: head.append(line.strip())
                elif line.strip() and not line.startswith('%'):
                    body.append(re.sub(r'"[^"]*"', '', line).rstrip())      # drop chord symbols
            if body and any(h.startswith('K:') for h in head):
                tunes.append('\n'.join(head + body))
    return '\n\n'.join(tunes) + '\n\n'

# ---------- kind: gen (conditional VAE; only the decoder is exported) ----------
class CVAE(nn.Module):
    def __init__(s, N, Z, H, D):
        super().__init__(); s.q = False; s.N, s.Z, s.D = N, Z, D
        s.e1 = nn.Linear(784 + N, 256); s.e2 = nn.Linear(256, 2 * Z)          # float encoder, not exported
        s.d1 = mx.random.normal((N + Z + 1, H)) * (N + Z) ** -0.5
        s.d2 = mx.random.normal((H + 1, H)) * H ** -0.5
        s.d3 = mx.random.normal((H + 1, 784)) * H ** -0.5
    def decode(s, y1h, z):
        f = (lambda w: ternary(w, s.D)) if s.q else (lambda w: w)
        h = nn.relu(one(mx.concatenate([y1h, z], 1)) @ f(s.d1))
        h = nn.relu(one(h) @ f(s.d2))
        return one(h) @ f(s.d3)                                              # logits; sigmoid -> pixels

def train_gen(name, train, test, labels, Z=8, H=48, epochs=(8, 12), D=3):
    (x, y), N = train, len(labels)
    x = x.reshape(len(x), -1); Y = np.eye(N, dtype=np.float32)[y]
    xt = mx.array(test[0][:10000].reshape(-1, 784)); Yt = mx.array(np.eye(N, dtype=np.float32)[test[1][:10000]])
    rng = np.random.default_rng(0); mx.random.seed(0)
    net = CVAE(N, Z, H, D)
    def batches():
        while True:
            p = rng.permutation(len(x))
            for i in range(0, len(x) - 255, 256):
                b = p[i:i + 256]; yield mx.array(x[b]), mx.array(Y[b])
    def loss(m, xb, yb):
        mu, lv = mx.split(m.e2(nn.relu(m.e1(mx.concatenate([xb, yb], 1)))), 2, axis=1)
        z = mu + mx.exp(0.5 * lv) * mx.random.normal(mu.shape)
        rec = nn.losses.binary_cross_entropy(m.decode(yb, z), xb, with_logits=True, reduction='none').sum(1)
        kl = -0.5 * (1 + lv - mu ** 2 - mx.exp(lv)).sum(1)
        return (rec + kl).mean() / 784
    ep = len(x) // 256
    fit(net, loss, batches(), [(False, epochs[0] * ep, 2e-3), (True, epochs[1] * ep, 5e-4)])
    mx.random.seed(1); print(f'held-out loss (negative ELBO, nats/pixel): {loss(net, xt, Yt).item():.4f}')
    ex = [export(w, D) for w in (net.d1, net.d2, net.d3)]
    zs = np.random.default_rng(3).normal(size=(5, Z)).astype(np.float32); ys = np.arange(5) % N
    out = np.array(mx.sigmoid(net.decode(mx.array(np.eye(N, dtype=np.float32)[ys]), mx.array(zs))))
    check = {'y': ys.tolist(), 'z': zs.round(6).tolist(), 'px': out.round(5).tolist()}
    save(name, f'gen {Z} {H} ' + ' '.join(fmt(s) for _, s in ex) + f' t{D}', ' '.join(labels), [t for t, _ in ex], check, D)

if __name__ == '__main__':
    kind, d = sys.argv[1], sys.argv[2]
    if kind == 'digits':
        tr, te = mnist(d); train_cnn('digits', tr, te, [str(i) for i in range(10)], box=20, centre='mass', opts='d', epochs=(8, 16))
    elif kind == 'doodles':
        tr, te = quickdraw(d); train_cnn('doodles', tr, te, [e for _, e in DOODLES], box=26, centre='box', opts='f', epochs=(4, 8))
    elif kind == 'names':
        train_lm('names', open(f'{d}/names.txt').read(), 'text', 1, C=8, E=16, H=128, steps=10000, drop=0.2)
    elif kind == 'tunes':
        train_lm('tunes', tunes_text(d), 'abc', 2, C=16, E=12, H=96, steps=8000, drop=0.2)
    elif kind == 'doodlegen':
        tr, te = quickdraw(d); train_gen('doodlegen', tr, te, [e for _, e in DOODLES])
