# %% [markdown]
# # Program 2 - Convolution & max-pooling in NumPy, kernel/stride/padding, and a basic CIFAR-10 CNN
# %%
import os, sys, json, time, argparse
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT, CACHE = "outputs", ".cache"
os.makedirs(OUT, exist_ok=True); os.makedirs(CACHE, exist_ok=True)
CIFAR_ROOT = os.environ.get("CIFAR_ROOT", "CIFAR-10-images")
CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]

# %% [markdown]
# ## 0. Data: class-balanced CIFAR-10 subset (10000 train / 1000 val / 2000 test)

# %%
def load_cifar_folder(root=CIFAR_ROOT, n_train=1000, n_val=100, n_test=200, seed=0):
    from PIL import Image
    rng = np.random.default_rng(seed); tr, va, te = [], [], []
    rd = lambda p: np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8)
    for c, name in enumerate(CLASSES):
        f = sorted(os.listdir(f"{root}/train/{name}")); f = [f[i] for i in rng.permutation(len(f))]
        tr += [(rd(f"{root}/train/{name}/{x}"), c) for x in f[:n_train]]
        va += [(rd(f"{root}/train/{name}/{x}"), c) for x in f[n_train:n_train + n_val]]
        g = sorted(os.listdir(f"{root}/test/{name}")); g = [g[i] for i in rng.permutation(len(g))]
        te += [(rd(f"{root}/test/{name}/{x}"), c) for x in g[:n_test]]
    pack = lambda L: (np.stack([a for a, _ in L]), np.array([b for _, b in L]))
    return pack(tr), pack(va), pack(te)

def to_dataset(tr, va, te):
    """uint8 NHWC arrays -> float32 NCHW, per-channel normalisation from the TRAIN split only."""
    perm = np.random.default_rng(0).permutation(len(tr[1])); tr = (tr[0][perm], tr[1][perm])   # arrays are class-sorted: shuffle so any prefix is class-balanced-ish
    mean = tr[0].reshape(-1, 3).mean(0) / 255; std = tr[0].reshape(-1, 3).std(0) / 255
    f = lambda X: ((X / 255.0 - mean) / std).transpose(0, 3, 1, 2).astype(np.float32)
    return dict(Xtr=f(tr[0]), ytr=tr[1], Xva=f(va[0]), yva=va[1], Xte=f(te[0]), yte=te[1],
                raw_te=te[0], mean=mean.tolist(), std=std.tolist())

def load_data(**kw):
    """CIFAR_SOURCE=hub -> download from the Hugging Face Hub (needs internet); default -> local image folder."""
    if os.environ.get("CIFAR_SOURCE") == "hub":
        from hf_hub_intro import load_cifar10_hub, subset_from_dataset
        ds = load_cifar10_hub(); return to_dataset(*subset_from_dataset(ds["train"], ds["test"], **kw))
    cache = f"{CACHE}/cifar_subset.npz"
    if os.path.exists(cache):
        z = np.load(cache); tr, va, te = (z["Xtr"], z["ytr"]), (z["Xva"], z["yva"]), (z["Xte"], z["yte"])
    else:
        tr, va, te = load_cifar_folder(**kw)
        np.savez_compressed(cache, Xtr=tr[0], ytr=tr[1], Xva=va[0], yva=va[1], Xte=te[0], yte=te[1])
    return to_dataset(tr, va, te)

# %% [markdown]
# ## 1. Convolution and max-pooling
# Output size:  out = floor((n + 2p - k) / s) + 1.
# Two implementations of each op: a readable nested-loop version and a fast im2col version
# (sliding windows -> one matrix multiply); both are checked against each other and against SciPy.

# %%
def out_size(n, k, s=1, p=0): return (n + 2 * p - k) // s + 1
def pad2d(x, p, value=0.0): return np.pad(x, ((0, 0), (0, 0), (p, p), (p, p)), constant_values=value) if p else x

def conv2d_naive(x, W, b, stride=1, pad=0):
    """x: (N,C,H,W)  W: (F,C,KH,KW)  b: (F,).  Cross-correlation (what DL libraries call convolution)."""
    N, C, H, Wd = x.shape; F, _, KH, KW = W.shape
    xp = pad2d(x, pad); oh, ow = out_size(H, KH, stride, pad), out_size(Wd, KW, stride, pad)
    out = np.zeros((N, F, oh, ow), x.dtype)
    for n in range(N):
        for f in range(F):
            for i in range(oh):
                for j in range(ow):
                    out[n, f, i, j] = np.sum(xp[n, :, i * stride:i * stride + KH, j * stride:j * stride + KW] * W[f]) + b[f]
    return out

def maxpool_naive(x, k=2, stride=2):
    N, C, H, W = x.shape; oh, ow = out_size(H, k, stride), out_size(W, k, stride)
    out = np.zeros((N, C, oh, ow), x.dtype)
    for n in range(N):
        for c in range(C):
            for i in range(oh):
                for j in range(ow):
                    out[n, c, i, j] = x[n, c, i * stride:i * stride + k, j * stride:j * stride + k].max()
    return out

def im2col(xp, KH, KW, stride):
    win = sliding_window_view(xp, (KH, KW), axis=(2, 3))[:, :, ::stride, ::stride]      # N,C,oh,ow,KH,KW
    N, C, oh, ow = win.shape[:4]
    return win.transpose(0, 2, 3, 1, 4, 5).reshape(N * oh * ow, C * KH * KW), oh, ow

def col2im(dcols, shape, KH, KW, stride, oh, ow):
    N, C, _, _ = shape; d = dcols.reshape(N, oh, ow, C, KH, KW); dxp = np.zeros(shape, dcols.dtype)
    for i in range(KH):
        for j in range(KW):
            dxp[:, :, i:i + stride * oh:stride, j:j + stride * ow:stride] += d[:, :, :, :, i, j].transpose(0, 3, 1, 2)
    return dxp

class Conv2D:
    def __init__(s, cin, cout, k=3, stride=1, pad=0, rng=None):
        rng = rng or np.random.default_rng(0); s.k, s.stride, s.pad = k, stride, pad
        s.p = {"W": (rng.standard_normal((cout, cin, k, k)) * np.sqrt(2.0 / (cin * k * k))).astype(np.float32),
               "b": np.zeros(cout, np.float32)}
    def forward(s, x, train=False):
        xp = pad2d(x, s.pad); cols, oh, ow = im2col(xp, s.k, s.k, s.stride); F = s.p["W"].shape[0]
        out = cols @ s.p["W"].reshape(F, -1).T + s.p["b"]
        s.cache = (cols, xp.shape, oh, ow); return out.reshape(len(x), oh, ow, F).transpose(0, 3, 1, 2)
    def backward(s, dout):
        cols, shape, oh, ow = s.cache; F = s.p["W"].shape[0]
        dm = dout.transpose(0, 2, 3, 1).reshape(-1, F)
        s.g = {"W": (cols.T @ dm).T.reshape(s.p["W"].shape), "b": dm.sum(0)}
        dxp = col2im(dm @ s.p["W"].reshape(F, -1), shape, s.k, s.k, s.stride, oh, ow)
        return dxp[:, :, s.pad:-s.pad, s.pad:-s.pad] if s.pad else dxp

class MaxPool2D:
    def __init__(s, k=2, stride=None): s.k, s.stride, s.p = k, stride or k, {}
    def forward(s, x, train=False):
        win = sliding_window_view(x, (s.k, s.k), axis=(2, 3))[:, :, ::s.stride, ::s.stride]
        N, C, oh, ow = win.shape[:4]; flat = win.reshape(N, C, oh, ow, s.k * s.k)
        s.idx = flat.argmax(-1); s.shape = x.shape; return np.take_along_axis(flat, s.idx[..., None], -1)[..., 0]
    def backward(s, dout):
        dx = np.zeros(s.shape, dout.dtype); oh, ow = dout.shape[2:]
        for i in range(s.k):
            for j in range(s.k):
                dx[:, :, i:i + s.stride * oh:s.stride, j:j + s.stride * ow:s.stride] += dout * (s.idx == i * s.k + j)
        return dx

class ReLU:
    p = {}
    def forward(s, x, train=False): s.m = x > 0; return x * s.m
    def backward(s, d): return d * s.m

class Flatten:
    p = {}
    def forward(s, x, train=False): s.shape = x.shape; return x.reshape(len(x), -1)
    def backward(s, d): return d.reshape(s.shape)

class Dense:
    def __init__(s, i, o, rng=None):
        rng = rng or np.random.default_rng(0)
        s.p = {"W": (rng.standard_normal((i, o)) * np.sqrt(2.0 / i)).astype(np.float32), "b": np.zeros(o, np.float32)}
    def forward(s, x, train=False): s.x = x; return x @ s.p["W"] + s.p["b"]
    def backward(s, d): s.g = {"W": s.x.T @ d, "b": d.sum(0)}; return d @ s.p["W"].T

class Sequential:
    def __init__(s, layers): s.layers = layers
    def forward(s, x, train=False):
        for l in s.layers: x = l.forward(x, train)
        return x
    def backward(s, d):
        for l in reversed(s.layers): d = l.backward(d)
    def params(s): return {f"{i}.{k}": v for i, l in enumerate(s.layers) for k, v in l.p.items()}
    def grads(s): return {f"{i}.{k}": v for i, l in enumerate(s.layers) if l.p for k, v in l.g.items()}
    def n_params(s): return int(sum(v.size for v in s.params().values()))
    def snapshot(s): return {k: v.copy() for k, v in s.params().items()}
    def restore(s, snap):
        for k, v in s.params().items(): v[...] = snap[k]

def build_cnn(k1=3, s1=1, p1=1, c1=16, c2=32, hidden=64, k2=3, in_shape=(3, 32, 32), seed=0):
    rng = np.random.default_rng(seed)
    net = Sequential([Conv2D(in_shape[0], c1, k1, s1, p1, rng), ReLU(), MaxPool2D(2),
                      Conv2D(c1, c2, k2, 1, k2 // 2, rng), ReLU(), MaxPool2D(2), Flatten()])
    d = net.forward(np.zeros((1, *in_shape), np.float32)).shape[1]
    net.layers += [Dense(d, hidden, rng), ReLU(), Dense(hidden, 10, rng)]; return net

def build_mlp(hidden=256, seed=0):
    rng = np.random.default_rng(seed)
    return Sequential([Flatten(), Dense(3072, hidden, rng), ReLU(), Dense(hidden, 10, rng)])

def macs_conv(net, in_shape=(3, 32, 32)):
    """multiply-accumulates of one forward pass (conv + dense layers)."""
    x = np.zeros((1, *in_shape), np.float32); total = 0
    for l in net.layers:
        y = l.forward(x)
        if isinstance(l, Conv2D): total += y.shape[1] * y.shape[2] * y.shape[3] * l.p["W"][0].size
        if isinstance(l, Dense): total += l.p["W"].size
        x = y
    return int(total)

# %% [markdown]
# ## Loss, Adam, training loop

# %%
def softmax_ce(logits, y):
    z = logits - logits.max(1, keepdims=True); e = np.exp(z); p = e / e.sum(1, keepdims=True)
    n = len(y); loss = float(-np.log(p[np.arange(n), y] + 1e-12).mean()); d = p.copy(); d[np.arange(n), y] -= 1
    return loss, d / n, p

class Adam:
    def __init__(s, lr=1e-3, b1=.9, b2=.999, eps=1e-8): s.lr, s.b1, s.b2, s.eps, s.t, s.m, s.v = lr, b1, b2, eps, 0, {}, {}
    def step(s, params, grads):
        s.t += 1
        for k, g in grads.items():
            m = s.m.setdefault(k, np.zeros_like(g)); v = s.v.setdefault(k, np.zeros_like(g))
            m *= s.b1; m += (1 - s.b1) * g; v *= s.b2; v += (1 - s.b2) * g * g
            params[k] -= s.lr * (m / (1 - s.b1 ** s.t)) / (np.sqrt(v / (1 - s.b2 ** s.t)) + s.eps)

def evaluate(net, X, y, bs=500):
    L, C, P = 0.0, 0, []
    for i in range(0, len(y), bs):
        lg = net.forward(X[i:i + bs]); l, _, p = softmax_ce(lg, y[i:i + bs]); L += l * len(lg); P.append(p.argmax(1))
    P = np.concatenate(P); return L / len(y), float((P == y).mean()), P

def train(net, data, epochs=10, batch=64, lr=1e-3, seed=0, n_train=None, verbose=True):
    Xtr, ytr = data["Xtr"][:n_train], data["ytr"][:n_train]; N = len(ytr)
    rng = np.random.default_rng(seed + 100); opt = Adam(lr); params = net.params()
    H = {k: [] for k in ["train_loss", "train_acc", "val_loss", "val_acc", "time"]}; best, snap, t0 = -1, None, time.time()
    for ep in range(epochs):
        idx = rng.permutation(N); tl, ta = 0.0, 0
        for i in range(0, N, batch):
            b = idx[i:i + batch]; lg = net.forward(Xtr[b], True); l, d, p = softmax_ce(lg, ytr[b])
            net.backward(d); opt.step(params, net.grads()); tl += l * len(b); ta += (p.argmax(1) == ytr[b]).sum()
        vl, va, _ = evaluate(net, data["Xva"], data["yva"])
        for k, v in zip(H, [tl / N, ta / N, vl, va, time.time() - t0]): H[k].append(float(v))
        if va > best: best, snap, H["best_epoch"] = va, net.snapshot(), ep
        if verbose: print(f"    ep {ep + 1:2d} train_loss={tl / N:.3f} train_acc={ta / N:.3f} val_acc={va:.3f} ({time.time() - t0:.0f}s)", flush=True)
    net.restore(snap); H["test_loss"], H["test_acc"], pred = evaluate(net, data["Xte"], data["yte"]); H["pred"] = pred.tolist()
    return H

def save(name, obj): json.dump(obj, open(f"{OUT}/{name}", "w"))
def load(name): return json.load(open(f"{OUT}/{name}"))

# %% [markdown]
# ## Part 1 - verify the operations, then visualise kernel size / stride / padding

# %%
def numgrad_check(net, X, y, n_checks=4, seed=0):
    rng = np.random.default_rng(seed)
    for k, v in net.params().items(): net.params()[k][...] = v.astype(np.float64)       # no-op dtype guard
    lg = net.forward(X, True); _, d, _ = softmax_ce(lg, y); net.backward(d); G = net.grads(); worst = 0.0
    for name, p in net.params().items():
        for _ in range(n_checks):
            i = tuple(rng.integers(0, s) for s in p.shape); o = p[i]; e = 1e-5
            p[i] = o + e; lp = softmax_ce(net.forward(X), y)[0]; p[i] = o - e; lm = softmax_ce(net.forward(X), y)[0]; p[i] = o
            num = (lp - lm) / (2 * e); a = G[name][i]
            if abs(num) + abs(a) > 1e-7: worst = max(worst, abs(num - a) / (abs(num) + abs(a)))
    return worst

def part1(data):
    from scipy.signal import correlate2d
    rng = np.random.default_rng(0); res = {}
    # (a) naive == fast == scipy
    x = rng.standard_normal((2, 3, 9, 9)); W = rng.standard_normal((4, 3, 3, 3)); b = rng.standard_normal(4)
    errs = []
    for k, s, p in [(3, 1, 0), (3, 1, 1), (3, 2, 1), (5, 1, 2), (5, 2, 0), (3, 3, 0)]:
        Wk = rng.standard_normal((4, 3, k, k)); c = Conv2D(3, 4, k, s, p); c.p["W"], c.p["b"] = Wk, b
        errs.append(float(np.abs(c.forward(x) - conv2d_naive(x, Wk, b, s, p)).max()))
    sp = sum(correlate2d(x[0, c], W[0, c], mode="valid") for c in range(3)) + b[0]
    c = Conv2D(3, 4, 3, 1, 0); c.p["W"], c.p["b"] = W, b
    res["conv_fast_vs_naive_max_abs_err"] = max(errs); res["conv_vs_scipy_max_abs_err"] = float(np.abs(c.forward(x)[0, 0] - sp).max())
    res["pool_fast_vs_naive_max_abs_err"] = max(float(np.abs(MaxPool2D(k, s).forward(x) - maxpool_naive(x, k, s)).max()) for k, s in [(2, 2), (3, 2), (2, 1), (3, 3)])
    # (b) gradient check of the whole CNN in float64
    net = build_cnn(hidden=8, c1=3, c2=4, in_shape=(3, 8, 8), seed=1)
    for l in net.layers:
        l.p = {k: v.astype(np.float64) for k, v in l.p.items()}
    Xs = rng.standard_normal((3, 3, 8, 8)); ys = rng.integers(0, 10, 3); res["cnn_gradcheck_max_rel_err"] = numgrad_check(net, Xs, ys)
    # (c) output-size formula vs implementation
    rows = []
    for k in [3, 5, 7]:
        for s in [1, 2, 3]:
            for p in [0, k // 2]:
                got = Conv2D(3, 1, k, s, p).forward(np.zeros((1, 3, 32, 32), np.float32)).shape[2]
                assert got == out_size(32, k, s, p); rows.append(dict(k=k, s=s, p=p, out=got, params=3 * k * k + 1))
    res["size_table"] = rows
    # (d) timing naive vs fast
    xb = rng.standard_normal((4, 3, 32, 32)).astype(np.float32); Wb = rng.standard_normal((8, 3, 3, 3)).astype(np.float32)
    t0 = time.time(); conv2d_naive(xb, Wb, np.zeros(8, np.float32), 1, 1); tn = time.time() - t0
    cc = Conv2D(3, 8, 3, 1, 1); t0 = time.time(); cc.forward(xb); tf = time.time() - t0
    res["time_naive_s"], res["time_fast_s"] = tn, tf
    print({k: v for k, v in res.items() if k != "size_table"})
    # (e) visual demo on one grayscale CIFAR image
    img = (data["raw_te"][3].astype(np.float32) @ np.array([.299, .587, .114], np.float32))[None, None] / 255
    box = lambda k: np.ones((1, 1, k, k), np.float32) / k ** 2
    sobel = np.array([[[[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]]], np.float32)
    run = lambda Wk, s=1, p=0: conv2d_naive(img, Wk, np.zeros(1, np.float32), s, p)[0, 0]
    fig, ax = plt.subplots(3, 5, figsize=(15, 9.3))
    items = [("input 32x32", img[0, 0])]
    items += [(f"box blur k={k}, valid", run(box(k))) for k in (3, 7, 11)] + [("Sobel-x 3x3, valid", run(sobel))]
    items += [("Sobel-x s=1 -> %d" % out_size(32, 3, 1, 1), run(sobel, 1, 1)), ("Sobel-x s=2", run(sobel, 2, 1)), ("Sobel-x s=4", run(sobel, 4, 1)),
              ("max-pool 2x2 s=2 of Sobel", maxpool_naive(run(sobel, 1, 1)[None, None], 2, 2)[0, 0]), ("max-pool 3x3 s=1 of Sobel", maxpool_naive(run(sobel, 1, 1)[None, None], 3, 1)[0, 0])]
    items += [("Sobel-x p=0 (30x30)", run(sobel, 1, 0)), ("Sobel-x p=1 'same' (32x32)", run(sobel, 1, 1)), ("Sobel-x p=3 (36x36)", run(sobel, 1, 3)),
              ("box k=11 p=5 'same'", run(box(11), 1, 5)), ("box k=11 p=0 (22x22)", run(box(11), 1, 0))]
    for a, (t, im) in zip(ax.ravel(), items):
        a.imshow(im, cmap="gray"); a.set_title(f"{t}\n{im.shape[0]}x{im.shape[1]}", fontsize=9); a.axis("off")
    plt.suptitle("Row 1: kernel size  |  Row 2: stride and pooling  |  Row 3: padding", y=.995); plt.tight_layout()
    plt.savefig(f"{OUT}/p1_conv_demo.png", dpi=120); plt.close()
    save("part1.json", res)

# %% [markdown]
# ## Part 2 - effect of kernel size, stride and padding on a CNN
# Base CNN: Conv(3->16,k,s,p)-ReLU-Pool2 -> Conv(16->32,3,1,1)-ReLU-Pool2 -> Dense 64 -> 10.
# Only the FIRST conv layer's (k, s, p) change.  Same data, init seed, epochs, learning rate.

# %%
EXPLORE = [("k=3 s=1 p=1 (base)", 3, 1, 1), ("k=5 s=1 p=2", 5, 1, 2), ("k=7 s=1 p=3", 7, 1, 3),
           ("k=3 s=2 p=1", 3, 2, 1), ("k=3 s=3 p=1", 3, 3, 1), ("k=3 s=1 p=0 (valid)", 3, 1, 0), ("k=5 s=1 p=0 (valid)", 5, 1, 0)]

def part2(data, epochs=8, n_train=6000):
    R = {}
    if os.path.exists(f"{OUT}/part2.json"): R = load("part2.json")
    for name, k, s, p in EXPLORE:
        if name in R: continue
        net = build_cnn(k, s, p, seed=0); print(f"  {name}")
        H = train(net, data, epochs=epochs, n_train=n_train, verbose=False)
        o = Conv2D(3, 1, k, s, p).forward(np.zeros((1, 3, 32, 32), np.float32)).shape[2]
        R[name] = dict(k=k, s=s, p=p, conv1_out=o, params=net.n_params(), macs=macs_conv(net), time_per_epoch=H["time"][-1] / epochs,
                       best_val_acc=max(H["val_acc"]), test_acc=H["test_acc"], final_train_acc=H["train_acc"][-1], val_acc=H["val_acc"], train_loss=H["train_loss"])
        print(f"    out={o}x{o} params={R[name]['params']} val={R[name]['best_val_acc']:.3f} test={H['test_acc']:.3f} {R[name]['time_per_epoch']:.1f}s/epoch", flush=True)
        save("part2.json", R)

def plot_part2():
    R = load("part2.json"); names = list(R)
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    ax[0].bar(range(len(names)), [R[n]["test_acc"] for n in names], color="C0"); ax[0].set_ylim(.4, max(R[n]["test_acc"] for n in names) + .03)
    ax[0].set_xticks(range(len(names)), [n.split(" (")[0] for n in names], rotation=35, ha="right", fontsize=8); ax[0].set(ylabel="test accuracy", title="Test accuracy")
    for n in names: ax[1].plot(R[n]["val_acc"], label=n.split(" (")[0])
    ax[1].set(xlabel="epoch", ylabel="val accuracy", title="Validation accuracy"); ax[1].legend(fontsize=7)
    ax[2].scatter([R[n]["macs"] / 1e6 for n in names], [R[n]["test_acc"] for n in names])
    for n in names: ax[2].annotate(n.split(" (")[0], (R[n]["macs"] / 1e6, R[n]["test_acc"]), fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax[2].set(xlabel="forward MACs per image (millions)", ylabel="test accuracy", title="Accuracy vs compute")
    plt.tight_layout(); plt.savefig(f"{OUT}/p2_kernel_stride_padding.png", dpi=130); plt.close()

# %% [markdown]
# ## Part 3 - the final basic CNN (20 epochs, full 10k subset) vs an MLP baseline

# %%
def part3(data, epochs=20):
    out = {}
    cnn = build_cnn(3, 1, 1, seed=0); print("  CNN", cnn.n_params(), "params"); Hc = train(cnn, data, epochs=epochs)
    mlp = build_mlp(256, seed=0); print("  MLP", mlp.n_params(), "params"); Hm = train(mlp, data, epochs=epochs, verbose=False)
    print(f"  CNN test={Hc['test_acc']:.3f}  MLP test={Hm['test_acc']:.3f}")
    np.savez(f"{OUT}/cnn_cifar10_weights.npz", **cnn.snapshot())
    yte = data["yte"]; pred = np.array(Hc["pred"]); cm = np.zeros((10, 10), int)
    for t, p in zip(yte, pred): cm[t, p] += 1
    out = dict(cnn=dict(params=cnn.n_params(), macs=macs_conv(cnn), **{k: Hc[k] for k in ["train_loss", "train_acc", "val_loss", "val_acc", "test_acc", "test_loss", "best_epoch", "time"]}),
               mlp=dict(params=mlp.n_params(), **{k: Hm[k] for k in ["train_loss", "train_acc", "val_loss", "val_acc", "test_acc", "best_epoch"]}),
               confusion=cm.tolist(), per_class=(cm.diagonal() / cm.sum(1)).tolist(), mean=data["mean"], std=data["std"])
    save("part3.json", out)
    # figures
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.3))
    ax[0].plot(Hc["train_loss"], label="CNN train"); ax[0].plot(Hc["val_loss"], label="CNN val"); ax[0].plot(Hm["train_loss"], "--", label="MLP train"); ax[0].plot(Hm["val_loss"], "--", label="MLP val")
    ax[0].set(xlabel="epoch", ylabel="loss", title="Loss"); ax[0].legend(fontsize=8)
    ax[1].plot(Hc["train_acc"], label="CNN train"); ax[1].plot(Hc["val_acc"], label="CNN val"); ax[1].plot(Hm["train_acc"], "--", label="MLP train"); ax[1].plot(Hm["val_acc"], "--", label="MLP val")
    ax[1].set(xlabel="epoch", ylabel="accuracy", title="Accuracy"); ax[1].legend(fontsize=8)
    im = ax[2].imshow(cm / cm.sum(1, keepdims=True), cmap="Blues"); ax[2].set_xticks(range(10), CLASSES, rotation=60, fontsize=7); ax[2].set_yticks(range(10), CLASSES, fontsize=7)
    ax[2].set(xlabel="predicted", ylabel="true", title="CNN confusion matrix (test, row-normalised)"); plt.colorbar(im, ax=ax[2])
    plt.tight_layout(); plt.savefig(f"{OUT}/p3_training_curves.png", dpi=130); plt.close()
    # learned filters + feature maps of one test image
    Wc = cnn.layers[0].p["W"]; fig, ax = plt.subplots(3, 8, figsize=(14, 5.5))
    for i in range(16):
        w = Wc[i].transpose(1, 2, 0); w = (w - w.min()) / (w.max() - w.min() + 1e-9); a = ax[i // 8, i % 8]; a.imshow(w); a.axis("off")
    x1 = data["Xte"][3:4]; fm = cnn.layers[1].forward(cnn.layers[0].forward(x1))[0]
    for i in range(8): ax[2, i].imshow(fm[i], cmap="viridis"); ax[2, i].axis("off")
    ax[0, 0].set_title("learned 3x3 filters (rows 1-2); layer-1 feature maps of a test image (row 3)", loc="left", fontsize=9)
    plt.tight_layout(); plt.savefig(f"{OUT}/p3_filters_featuremaps.png", dpi=130); plt.close()
    # sample predictions
    fig, ax = plt.subplots(2, 8, figsize=(14, 4.2)); rng = np.random.default_rng(0)
    for a, i in zip(ax.ravel(), rng.choice(len(yte), 16, replace=False)):
        a.imshow(data["raw_te"][i]); a.axis("off"); ok = pred[i] == yte[i]
        a.set_title(f"{CLASSES[pred[i]]}\n(true: {CLASSES[yte[i]]})", fontsize=8, color="g" if ok else "r")
    plt.tight_layout(); plt.savefig(f"{OUT}/p3_sample_predictions.png", dpi=130); plt.close()

# %% [markdown]
# ## Part 4 - tables
# %%
def tables():
    L = []; p1 = load("part1.json")
    L += ["## Part 1 - correctness checks", "| Check | Value |", "|---|---|"]
    for k in ["conv_fast_vs_naive_max_abs_err", "conv_vs_scipy_max_abs_err", "pool_fast_vs_naive_max_abs_err", "cnn_gradcheck_max_rel_err"]: L.append(f"| {k} | {p1[k]:.2e} |")
    L.append(f"| conv 4x3x32x32 batch: naive loops vs im2col (s) | {p1['time_naive_s']:.3f} vs {p1['time_fast_s']:.5f} |")
    L += ["", "### Output size of a conv on 32x32 input: floor((32+2p-k)/s)+1 (verified against the implementation)", "| k | stride | pad | output | params/filter (3 ch) |", "|---|---|---|---|---|"]
    for r in p1["size_table"]: L.append(f"| {r['k']} | {r['s']} | {r['p']} | {r['out']}x{r['out']} | {r['params']} |")
    R = load("part2.json")
    L += ["", "## Part 2 - first-layer kernel/stride/padding (8 epochs, 6000 train images, 1 seed)", "| Config | conv1 output | params | MACs (M) | s/epoch | best val acc | test acc |", "|---|---|---|---|---|---|---|"]
    for n, r in R.items(): L.append(f"| {n} | {r['conv1_out']}x{r['conv1_out']} | {r['params']:,} | {r['macs'] / 1e6:.2f} | {r['time_per_epoch']:.1f} | {r['best_val_acc']:.3f} | {r['test_acc']:.3f} |")
    p3 = load("part3.json"); c, m = p3["cnn"], p3["mlp"]
    L += ["", "## Part 3 - final models (20 epochs, 10000 train images)", "| Model | params | train acc | best val acc | test acc |", "|---|---|---|---|---|",
          f"| CNN | {c['params']:,} | {c['train_acc'][-1]:.3f} | {max(c['val_acc']):.3f} | {c['test_acc']:.3f} |",
          f"| MLP (3072-256-10) | {m['params']:,} | {m['train_acc'][-1]:.3f} | {max(m['val_acc']):.3f} | {m['test_acc']:.3f} |",
          "", "### CNN per-class test accuracy", "| Class | accuracy |", "|---|---|"] + [f"| {n} | {a:.3f} |" for n, a in zip(CLASSES, p3["per_class"])]
    open(f"{OUT}/results_tables.md", "w").write("\n".join(L)); print("\n".join(L))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--parts", nargs="+", type=int, default=[1, 2, 3, 4]); a = ap.parse_args()
    data = load_data() if any(p in a.parts for p in (1, 2, 3)) else None
    for p in a.parts:
        t0 = time.time(); print(f"== part {p}")
        {1: lambda: part1(data), 2: lambda: (part2(data), plot_part2()), 3: lambda: part3(data), 4: tables}[p]()
        print(f"   ({time.time() - t0:.0f}s)")
