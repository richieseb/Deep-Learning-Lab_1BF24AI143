import os, gzip, json, time, argparse, urllib.request
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "outputs"; CACHE = ".cache"
os.makedirs(OUT, exist_ok=True); os.makedirs(CACHE, exist_ok=True)
URL = "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"
CLASSES = ["T-shirt", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Boot"]
SEEDS = [0, 1, 2]

def _fetch(name):
    p = os.path.join(CACHE, name)
    if not os.path.exists(p):
        urllib.request.urlretrieve(URL + name, p)
    return p

def _images(p):
    with gzip.open(p) as f: return np.frombuffer(f.read(), np.uint8, offset=16).reshape(-1, 28, 28)

def _labels(p):
    with gzip.open(p) as f: return np.frombuffer(f.read(), np.uint8, offset=8)

def load_subset(n_train=200, n_val=100, n_test=200, seed=0):
    """per-class counts -> 2000/1000/2000 samples. train/val are disjoint draws from the official train set."""
    Xa = _images(_fetch("train-images-idx3-ubyte.gz")); ya = _labels(_fetch("train-labels-idx1-ubyte.gz"))
    Xt = _images(_fetch("t10k-images-idx3-ubyte.gz")); yt = _labels(_fetch("t10k-labels-idx1-ubyte.gz"))
    rng = np.random.default_rng(seed)
    tr, va, te = [], [], []
    for c in range(10):
        i = rng.permutation(np.where(ya == c)[0]); tr += list(i[:n_train]); va += list(i[n_train:n_train + n_val])
        j = rng.permutation(np.where(yt == c)[0]); te += list(j[:n_test])
    tr, va, te = map(lambda a: np.array(a), (tr, va, te))
    mean, std = Xa[tr].mean() / 255, Xa[tr].std() / 255          # statistics from the training subset only
    f = lambda X: ((X / 255.0 - mean) / std).astype(np.float32)
    data = dict(Xtr=f(Xa[tr]), ytr=ya[tr].astype(int), Xva=f(Xa[va]), yva=ya[va].astype(int),
                Xte=f(Xt[te]), yte=yt[te].astype(int), bg=float((0 - mean) / std))
    return data

class MLP:
    def __init__(s, width=128, depth=2, residual=False, dropout=0.0, seed=0, in_dim=784, n_out=10):
        rng = np.random.default_rng(seed)
        s.res, s.p, s.depth = residual, dropout, depth
        he = lambda i, o: (rng.standard_normal((i, o)) * np.sqrt(2.0 / i)).astype(np.float32)
        s.params = {"Win": he(in_dim, width), "bin": np.zeros(width, np.float32)}
        sc = 1.0 / np.sqrt(depth) if residual else 1.0
        for k in range(depth):
            s.params[f"W{k}"] = he(width, width) * sc; s.params[f"b{k}"] = np.zeros(width, np.float32)
        s.params["Wout"] = he(width, n_out); s.params["bout"] = np.zeros(n_out, np.float32)

    def _drop(s, a, train, rng):
        if train and s.p > 0:
            m = ((rng.random(a.shape) >= s.p) / (1 - s.p)).astype(np.float32); return a * m, m
        return a, None

    def forward(s, X, train=False, rng=None):
        P = s.params
        z0 = X @ P["Win"] + P["bin"]; h, m0 = s._drop(np.maximum(z0, 0), train, rng)
        blocks = []
        for k in range(s.depth):
            z = h @ P[f"W{k}"] + P[f"b{k}"]; a, m = s._drop(np.maximum(z, 0), train, rng)
            blocks.append((h, z, m)); h = h + a if s.res else a
        return h @ P["Wout"] + P["bout"], (X, z0, m0, blocks, h)

    def backward(s, cache, dlogits, l2=0.0):
        P, (X, z0, m0, blocks, hL) = s.params, cache
        G = {"Wout": hL.T @ dlogits, "bout": dlogits.sum(0)}
        dh = dlogits @ P["Wout"].T
        for k in reversed(range(s.depth)):
            hin, z, m = blocks[k]
            da = dh * m if m is not None else dh
            dz = da * (z > 0)
            G[f"W{k}"] = hin.T @ dz; G[f"b{k}"] = dz.sum(0)
            dh = (dh if s.res else 0) + dz @ P[f"W{k}"].T
        if m0 is not None: dh = dh * m0
        dz0 = dh * (z0 > 0)
        G["Win"] = X.T @ dz0; G["bin"] = dz0.sum(0)
        if l2 > 0:
            for k in G:
                if k.startswith("W"): G[k] = G[k] + l2 * P[k]      # L2 penalty 0.5*l2*||W||^2 (biases excluded)
        return G

    def copy_params(s): return {k: v.copy() for k, v in s.params.items()}

def softmax_ce(logits, y):
    z = logits - logits.max(1, keepdims=True); e = np.exp(z); p = e / e.sum(1, keepdims=True)
    n = len(y); loss = float(-np.log(p[np.arange(n), y] + 1e-12).mean())
    d = p.copy(); d[np.arange(n), y] -= 1; return loss, d / n, p

def evaluate(model, X, y):
    logits, _ = model.forward(X); loss, _, p = softmax_ce(logits, y)
    return loss, float((p.argmax(1) == y).mean())

class Optimizer:
    """sgd | momentum (heavy ball) | nesterov | adagrad | rmsprop | adam"""
    def __init__(s, kind, b1=0.9, b2=0.999, rho=0.9, eps=1e-8):
        s.kind, s.b1, s.b2, s.rho, s.eps, s.t, s.m, s.v = kind, b1, b2, rho, eps, 0, {}, {}
    def step(s, params, grads, lr):
        s.t += 1; k_ = s.kind
        for k, g in grads.items():
            p = params[k]
            if k_ == "sgd": p -= lr * g
            elif k_ in ("momentum", "nesterov"):
                v = s.m.setdefault(k, np.zeros_like(p)); v *= s.b1; v += g
                p -= lr * (v if k_ == "momentum" else g + s.b1 * v)
            elif k_ == "adagrad":
                G = s.v.setdefault(k, np.zeros_like(p)); G += g * g; p -= lr * g / (np.sqrt(G) + s.eps)
            elif k_ == "rmsprop":
                r = s.v.setdefault(k, np.zeros_like(p)); r *= s.rho; r += (1 - s.rho) * g * g
                p -= lr * g / (np.sqrt(r) + s.eps)
            elif k_ == "adam":
                m = s.m.setdefault(k, np.zeros_like(p)); v = s.v.setdefault(k, np.zeros_like(p))
                m *= s.b1; m += (1 - s.b1) * g; v *= s.b2; v += (1 - s.b2) * g * g
                p -= lr * (m / (1 - s.b1 ** s.t)) / (np.sqrt(v / (1 - s.b2 ** s.t)) + s.eps)

def lr_at(sched, lr0, ep, epochs):
    if sched == "constant": return lr0
    if sched == "step":   return lr0 * 0.3 ** (ep // max(1, epochs // 3))      # x0.3 every third of training
    if sched == "cosine": return 0.5 * lr0 * (1 + np.cos(np.pi * ep / epochs))
    raise ValueError(sched)

def augment(xb, rng, bg, shift=2, flip=True):
    n = len(xb); out = xb.copy()
    if flip:
        f = rng.random(n) < 0.5; out[f] = out[f][:, :, ::-1]
    pad = np.pad(out, ((0, 0), (shift, shift), (shift, shift)), constant_values=bg)
    dy, dx = rng.integers(0, 2 * shift + 1, n), rng.integers(0, 2 * shift + 1, n)
    for i in range(n): out[i] = pad[i, dy[i]:dy[i] + 28, dx[i]:dx[i] + 28]
    return out

def train(model, data, kind="adam", lr=1e-3, sched="constant", epochs=30, batch=64, l2=0.0, aug=False,
          seed=0, patience=None, track_grad=False):
    """batch=None -> full batch.  patience -> early stopping on val loss with best-weight restore."""
    Xtr, ytr = data["Xtr"], data["ytr"]; N = len(ytr)
    rng = np.random.default_rng(seed + 1000); opt = Optimizer(kind)
    H = {k: [] for k in ["train_loss", "train_acc", "val_loss", "val_acc", "lr", "time"]}
    best, best_ep, best_params, bad, t0 = np.inf, 0, None, 0, time.time()
    flat = lambda X: X.reshape(len(X), -1)
    bs = N if batch is None else batch
    for ep in range(epochs):
        lr_t = lr_at(sched, lr, ep, epochs); idx = rng.permutation(N)
        for i in range(0, N, bs):
            b = idx[i:i + bs]; xb = Xtr[b]
            if aug: xb = augment(xb, rng, data["bg"])
            logits, cache = model.forward(flat(xb), True, rng)
            _, dl, _ = softmax_ce(logits, ytr[b])
            opt.step(model.params, model.backward(cache, dl, l2), lr_t)
        tl, ta = evaluate(model, flat(Xtr), ytr); vl, va = evaluate(model, flat(data["Xva"]), data["yva"])
        for k, v in zip(H, [tl, ta, vl, va, lr_t, time.time() - t0]): H[k].append(float(v))
        if vl < best - 1e-5: best, best_ep, bad = vl, ep, 0; best_params = model.copy_params() if patience else None
        else: bad += 1
        if patience and bad >= patience: break
    H["best_epoch"] = best_ep if patience else int(np.argmin(H["val_loss"])); H["stopped_epoch"] = len(H["val_loss"]) - 1
    if patience and best_params is not None:
        for k in best_params: model.params[k][...] = best_params[k]
    H["test_loss"], H["test_acc"] = evaluate(model, flat(data["Xte"]), data["yte"])
    H["final_train_acc"], H["final_val_acc"] = H["train_acc"][H["best_epoch"] if patience else -1], \
        H["val_acc"][H["best_epoch"] if patience else -1]
    return H

def ms(a): a = np.asarray(a, float); return float(a.mean()), float(a.std())
def save(name, obj): json.dump(obj, open(os.path.join(OUT, name), "w"))
def load(name): return json.load(open(os.path.join(OUT, name)))

def part1():
    # (a) tiny linear regression y = 2x - 1 + noise, 2 parameters => trajectories can be drawn on the loss surface
    rng = np.random.default_rng(0); n = 200
    x = rng.uniform(-1, 1, n); y = 2 * x - 1 + 0.3 * rng.standard_normal(n)
    mse = lambda w, b: np.mean((w * x + b - y) ** 2)
    def run(bs, lr, epochs):
        w, b = -2.5, 2.5; path = [(w, b)]; ep_loss = [mse(w, b)]; grads = 0
        r = np.random.default_rng(1)
        for _ in range(epochs):
            idx = r.permutation(n)
            for i in range(0, n, bs):
                j = idx[i:i + bs]; e = w * x[j] + b - y[j]
                w -= lr * 2 * np.mean(e * x[j]); b -= lr * 2 * np.mean(e); path.append((w, b)); grads += len(j)
            ep_loss.append(mse(w, b))
        return np.array(path), np.array(ep_loss)
    cfg = {"Batch GD (B=200)": (n, 0.3), "SGD (B=1)": (1, 0.02), "Mini-batch (B=16)": (16, 0.1)}
    res = {k: run(bs, lr, 15) for k, (bs, lr) in cfg.items()}
    W, B = np.meshgrid(np.linspace(-3, 3, 120), np.linspace(-2, 3, 120))
    Z = np.array([[mse(w, b) for w in W[0]] for b in B[:, 0]])
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    ax[0].contour(W, B, Z, 30, cmap="Greys", alpha=.6)
    for (k, (p, _)), c in zip(res.items(), ["C0", "C3", "C2"]):
        ax[0].plot(p[:, 0], p[:, 1], ".-", ms=2 if "SGD" in k else 5, lw=.7, color=c, label=k, alpha=.8)
    ax[0].plot(2, -1, "k*", ms=12); ax[0].set(xlabel="w", ylabel="b", title="Trajectories on MSE surface"); ax[0].legend(fontsize=8)
    for (k, (_, l)), c in zip(res.items(), ["C0", "C3", "C2"]): ax[1].plot(l, color=c, label=k)
    ax[1].set(yscale="log", xlabel="epoch", ylabel="MSE", title="Loss per epoch"); ax[1].legend(fontsize=8)
    for (k, (p, _)), c in zip(res.items(), ["C0", "C3", "C2"]):
        ax[2].plot(np.arange(len(p)), [mse(*q) for q in p], color=c, label=k, lw=.8)
    ax[2].set(xscale="log", yscale="log", xlabel="parameter updates", ylabel="MSE", title="Loss per update"); ax[2].legend(fontsize=8)
    plt.tight_layout(); plt.savefig(f"{OUT}/p1a_gd_variants_linear.png", dpi=130); plt.close()
    summ_a = {k: dict(updates_per_epoch=int(np.ceil(n / bs)), final_mse=float(l[-1]), w=float(p[-1, 0]), b=float(p[-1, 1]))
              for (k, (bs, _)), (p, l) in zip(cfg.items(), res.values())}

    # (b) same three schemes on the Fashion-MNIST MLP (width 64), plain gradient descent, 10 epochs
    data = load_subset(); out = {}
    for name, (bs, lr) in {"Batch GD": (None, 0.1), "SGD (B=1)": (1, 0.005), "Mini-batch (B=64)": (64, 0.1)}.items():
        H = train(MLP(64, 1, seed=0), data, "sgd", lr, "constant", epochs=10, batch=bs, seed=0); out[name] = dict(H=H, lr=lr)
        print(f"  {name:20s} lr={lr:<6} val_acc={H['val_acc'][-1]:.3f} time={H['time'][-1]:.1f}s")
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.3))
    for (k, v), c in zip(out.items(), ["C0", "C3", "C2"]):
        ax[0].plot(v["H"]["train_loss"], color=c, label=f"{k} (lr={v['lr']})"); ax[1].plot(v["H"]["val_acc"], color=c, label=k)
        ax[2].plot(v["H"]["time"], v["H"]["train_loss"], color=c, label=k)
    ax[0].set(xlabel="epoch", ylabel="train loss", title="Train loss / epoch"); ax[0].legend(fontsize=8)
    ax[1].set(xlabel="epoch", ylabel="val accuracy", title="Val accuracy / epoch")
    ax[2].set(xlabel="wall-clock s", ylabel="train loss", title="Train loss / second")
    plt.tight_layout(); plt.savefig(f"{OUT}/p1b_gd_variants_mlp.png", dpi=130); plt.close()
    save("part1.json", dict(linear=summ_a, mlp={k: dict(lr=v["lr"], val_acc=v["H"]["val_acc"][-1], train_loss=v["H"]["train_loss"][-1],
                                                      time=v["H"]["time"][-1]) for k, v in out.items()}))

# %% [markdown]
# ## Part 2 - optimizers x learning-rate schedules
# %%
OPTS = ["sgd", "momentum", "nesterov", "adagrad", "rmsprop", "adam"]
SCHEDS = ["constant", "step", "cosine"]
LR_GRID = {"sgd": [.01, .03, .1, .3], "momentum": [.003, .01, .03, .1], "nesterov": [.003, .01, .03, .1],
           "adagrad": [.003, .01, .03, .1], "rmsprop": [1e-4, 3e-4, 1e-3, 3e-3], "adam": [1e-4, 3e-4, 1e-3, 3e-3]}

def part2(epochs=30):
    data = load_subset(); best_lr, sweep = {}, {}
    for o in OPTS:
        sc = []
        for lr in LR_GRID[o]:
            H = train(MLP(128, 2, seed=0), data, o, lr, "constant", epochs=15, seed=0)
            sc.append(float(np.mean(H["val_acc"][-3:])) if np.isfinite(H["val_loss"][-1]) else 0.0)
        best_lr[o] = LR_GRID[o][int(np.argmax(sc))]; sweep[o] = dict(zip(map(str, LR_GRID[o]), sc))
        print(f"  tuned {o:9s} lr={best_lr[o]}  (val acc by lr: {[round(s, 3) for s in sc]})")
    R = {}
    for o in OPTS:
        for s in SCHEDS:
            Hs = [train(MLP(128, 2, seed=sd), data, o, best_lr[o], s, epochs=epochs, seed=sd) for sd in SEEDS]
            R[f"{o}|{s}"] = dict(val_loss=np.mean([h["val_loss"] for h in Hs], 0).tolist(), train_loss=np.mean([h["train_loss"] for h in Hs], 0).tolist(),
                                 val_acc=np.mean([h["val_acc"] for h in Hs], 0).tolist(), lr=Hs[0]["lr"],
                                 test_acc=[h["test_acc"] for h in Hs], final_val_acc=[h["val_acc"][-1] for h in Hs],
                                 final_train_loss=[h["train_loss"][-1] for h in Hs],
                                 ep_to_90pct_train_acc=None)
            print(f"  {o:9s} {s:9s} val={np.mean(R[f'{o}|{s}']['final_val_acc']):.3f} test={np.mean(R[f'{o}|{s}']['test_acc']):.3f}")
    save("part2.json", dict(best_lr=best_lr, sweep=sweep, R=R, epochs=epochs))

def plot_part2():
    d = load("part2.json"); R = d["R"]
    fig, ax = plt.subplots(2, 3, figsize=(16, 8), sharey="row")
    for j, s in enumerate(SCHEDS):
        for o in OPTS:
            ax[0, j].plot(R[f"{o}|{s}"]["train_loss"], label=f"{o} ({d['best_lr'][o]})")
            ax[1, j].plot(R[f"{o}|{s}"]["val_loss"])
        ax[0, j].set(title=f"schedule: {s}", yscale="log"); ax[1, j].set(xlabel="epoch", yscale="log")
    ax[0, 0].set_ylabel("train loss (mean of 3 seeds)"); ax[1, 0].set_ylabel("val loss"); ax[0, 0].legend(fontsize=7)
    plt.tight_layout(); plt.savefig(f"{OUT}/p2_optimizer_curves.png", dpi=130); plt.close()
    M = np.array([[np.mean(R[f"{o}|{s}"]["test_acc"]) for s in SCHEDS] for o in OPTS])
    fig, ax = plt.subplots(figsize=(5.5, 4.5)); im = ax.imshow(M, cmap="viridis")
    ax.set_xticks(range(3), SCHEDS); ax.set_yticks(range(len(OPTS)), OPTS)
    for i in range(len(OPTS)):
        for j in range(3): ax.text(j, i, f"{M[i, j]:.3f}", ha="center", va="center", color="w", fontsize=9)
    ax.set_title("Test accuracy (mean of 3 seeds)"); plt.colorbar(im); plt.tight_layout()
    plt.savefig(f"{OUT}/p2_test_acc_heatmap.png", dpi=130); plt.close()

# %% [markdown]
# ## Part 3 - overfitting, regularization, augmentation, early stopping
# %%
REG = {  # name: (dropout, l2, augmentation)
    "baseline": (0, 0, False), "dropout 0.2": (.2, 0, False), "dropout 0.5": (.5, 0, False),
    "L2 1e-4": (0, 1e-4, False), "L2 1e-3": (0, 1e-3, False), "augmentation": (0, 0, True),
    "drop .3 + L2 1e-4 + aug": (.3, 1e-4, True)}

def part3(epochs=80):
    data = load_subset(); R = {}
    for name, (p, l2, aug) in REG.items():
        Hs = [train(MLP(256, 2, dropout=p, seed=sd), data, "adam", 1e-3, "constant", epochs=epochs, l2=l2, aug=aug, seed=sd) for sd in SEEDS]
        R[name] = dict({k: np.mean([h[k] for h in Hs], 0).tolist() for k in ["train_loss", "val_loss", "train_acc", "val_acc"]},
                       test_acc=[h["test_acc"] for h in Hs], best_epoch=[h["best_epoch"] for h in Hs],
                       final_gap=[h["train_acc"][-1] - h["val_acc"][-1] for h in Hs], final_val_acc=[h["val_acc"][-1] for h in Hs],
                       final_train_acc=[h["train_acc"][-1] for h in Hs], final_val_loss=[h["val_loss"][-1] for h in Hs],
                       min_val_loss=[min(h["val_loss"]) for h in Hs])
        r = R[name]; print(f"  {name:26s} train={np.mean(r['final_train_acc']):.3f} val={np.mean(r['final_val_acc']):.3f} "
                           f"test={np.mean(r['test_acc']):.3f} gap={np.mean(r['final_gap']):.3f} val_loss_end={np.mean(r['final_val_loss']):.3f}")
    # early stopping (patience 10 on val loss, restore best weights), max 80 epochs
    ES = {}
    for name in ["baseline", "drop .3 + L2 1e-4 + aug"]:
        p, l2, aug = REG[name]
        Hs = [train(MLP(256, 2, dropout=p, seed=sd), data, "adam", 1e-3, "constant", epochs=epochs, l2=l2, aug=aug, seed=sd, patience=10) for sd in SEEDS]
        ES[name + " + early stop"] = dict(test_acc=[h["test_acc"] for h in Hs], stopped=[h["stopped_epoch"] for h in Hs],
                                          best=[h["best_epoch"] for h in Hs], val_acc=[h["final_val_acc"] for h in Hs])
        print(f"  {name + ' + ES':26s} best_ep={ES[name + ' + early stop']['best']} stopped={ES[name + ' + early stop']['stopped']} "
              f"val={np.mean(ES[name + ' + early stop']['val_acc']):.3f} test={np.mean(ES[name + ' + early stop']['test_acc']):.3f}")
    save("part3.json", dict(R=R, ES=ES, epochs=epochs))

def plot_part3():
    d = load("part3.json"); R, ES = d["R"], d["ES"]
    b = R["baseline"]; bm = int(np.argmin(b["val_loss"]))
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.3))
    ax[0].plot(b["train_loss"], label="train"); ax[0].plot(b["val_loss"], label="val"); ax[0].axvline(bm, ls="--", c="k", lw=.8, label=f"min val loss (ep {bm})")
    ax[0].set(xlabel="epoch", ylabel="cross-entropy", title="Baseline overfits", yscale="log"); ax[0].legend()
    ax[1].plot(b["train_acc"], label="train"); ax[1].plot(b["val_acc"], label="val"); ax[1].set(xlabel="epoch", ylabel="accuracy", title="Generalisation gap"); ax[1].legend()
    for k, v in R.items(): ax[2].plot(v["val_loss"], label=k)
    ax[2].set(xlabel="epoch", ylabel="val loss", title="Validation loss by regulariser", ylim=(0.3, 1.3)); ax[2].legend(fontsize=7)
    plt.tight_layout(); plt.savefig(f"{OUT}/p3_overfitting_curves.png", dpi=130); plt.close()
    names = list(R) + list(ES); acc = [np.mean(R[n]["test_acc"]) if n in R else np.mean(ES[n]["test_acc"]) for n in names]
    sd = [np.std(R[n]["test_acc"]) if n in R else np.std(ES[n]["test_acc"]) for n in names]
    fig, ax = plt.subplots(figsize=(10, 4.3)); ax.bar(range(len(names)), acc, yerr=sd, capsize=3, color=["C7"] + ["C0"] * 6 + ["C1"] * 2)
    ax.set_xticks(range(len(names)), names, rotation=30, ha="right", fontsize=8); ax.set_ylim(min(acc) - .03, max(acc) + .02)
    ax.set(ylabel="test accuracy", title="Test accuracy (mean ± std, 3 seeds)"); plt.tight_layout()
    plt.savefig(f"{OUT}/p3_test_accuracy.png", dpi=130); plt.close()

# %% [markdown]
# ## Part 4 - plain vs residual MLP (controlled)
# %%
def grad_profile(model, data):
    X = data["Xtr"][:512].reshape(512, -1); y = data["ytr"][:512]
    lg, c = model.forward(X); _, dl, _ = softmax_ce(lg, y); G = model.backward(c, dl)
    names = ["Win"] + [f"W{k}" for k in range(model.depth)] + ["Wout"]
    return [float(np.linalg.norm(G[n])) for n in names]

def part4(epochs=30):
    data = load_subset(); R = {}; prof = {}   # resumable: finished configs are cached in part4.json
    if os.path.exists(f"{OUT}/part4.json"): R = load("part4.json")["R"]
    for kind, lr in [("adam", 1e-3), ("momentum", 0.005)]:
        for depth in [2, 6, 12, 24]:
            for res in [False, True]:
                if f"{kind}|{depth}|{'res' if res else 'plain'}" in R: continue
                Hs = [train(MLP(128, depth, residual=res, seed=sd), data, kind, lr, "constant", epochs=epochs, seed=sd) for sd in SEEDS]
                key = f"{kind}|{depth}|{'res' if res else 'plain'}"
                R[key] = dict(train_loss=np.mean([h["train_loss"] for h in Hs], 0).tolist(), val_acc=np.mean([h["val_acc"] for h in Hs], 0).tolist(),
                              final_train_loss=[h["train_loss"][-1] for h in Hs], test_acc=[h["test_acc"] for h in Hs],
                              final_val_acc=[h["val_acc"][-1] for h in Hs])
                print(f"  {key:22s} train_loss={np.mean(R[key]['final_train_loss']):.4f} val={np.mean(R[key]['final_val_acc']):.3f} test={np.mean(R[key]['test_acc']):.3f}", flush=True)
                save("part4.json", dict(R=R, prof={}, epochs=epochs))
    for depth in [6, 24]:
        for res in [False, True]:
            prof[f"{depth}|{'res' if res else 'plain'}"] = np.mean([grad_profile(MLP(128, depth, residual=res, seed=sd), data) for sd in SEEDS], 0).tolist()
    save("part4.json", dict(R=R, prof=prof, epochs=epochs))

def plot_part4():
    d = load("part4.json"); R, prof = d["R"], d["prof"]; depths = [2, 6, 12, 24]
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.3))
    for kind, ls in [("adam", "-"), ("momentum", "--")]:
        for res, c in [(False, "C3"), (True, "C0")]:
            m = [np.mean(R[f"{kind}|{dp}|{'res' if res else 'plain'}"]["test_acc"]) for dp in depths]
            s = [np.std(R[f"{kind}|{dp}|{'res' if res else 'plain'}"]["test_acc"]) for dp in depths]
            ax[0].errorbar(depths, m, s, ls=ls, color=c, marker="o", label=f"{'residual' if res else 'plain'} / {kind}")
            ax[1].plot(depths, [np.mean(R[f"{kind}|{dp}|{'res' if res else 'plain'}"]["final_train_loss"]) for dp in depths], ls=ls, color=c, marker="o")
    ax[0].set(xlabel="number of hidden blocks", ylabel="test accuracy", title="Test accuracy vs depth", xscale="log", xticks=depths, xticklabels=depths); ax[0].legend(fontsize=8)
    ax[1].set(xlabel="number of hidden blocks", ylabel="final train loss", yscale="log", title="Optimisation ability vs depth", xscale="log", xticks=depths, xticklabels=depths)
    for k, v in prof.items():
        dp, t = k.split("|"); ax[2].plot(range(len(v)), v, marker="o" if dp == "6" else "x", ls="-" if dp == "6" else ":", color="C0" if t == "res" else "C3", label=f"{t}, {dp} blocks")
    ax[2].set(xlabel="layer index (0 = input layer)", ylabel="||dL/dW|| at init", yscale="log", title="Gradient norm per layer at initialisation"); ax[2].legend(fontsize=8)
    plt.tight_layout(); plt.savefig(f"{OUT}/p4_plain_vs_residual.png", dpi=130); plt.close()

# %% [markdown]
# ## Part 5 - markdown tables

# %%
def tables():
    L = []; f = lambda a: "%.3f ± %.3f" % ms(a)
    p1 = load("part1.json"); L += ["## Part 1a - linear regression (15 epochs, 200 samples)", "| Method | updates/epoch | final MSE | w | b |", "|---|---|---|---|---|"]
    for k, v in p1["linear"].items(): L.append(f"| {k} | {v['updates_per_epoch']} | {v['final_mse']:.4f} | {v['w']:.3f} | {v['b']:.3f} |")
    L += ["", "## Part 1b - MLP, plain GD, 10 epochs", "| Method | lr | train loss | val acc | time (s) |", "|---|---|---|---|---|"]
    for k, v in p1["mlp"].items(): L.append(f"| {k} | {v['lr']} | {v['train_loss']:.3f} | {v['val_acc']:.3f} | {v['time']:.1f} |")
    d = load("part2.json"); R = d["R"]
    L += ["", "## Part 2 - tuned base LR", "| Optimizer | " + " | ".join(OPTS) + " |", "|---|" + "---|" * len(OPTS), "| lr | " + " | ".join(str(d["best_lr"][o]) for o in OPTS) + " |"]
    for title, key in [("Test accuracy", "test_acc"), ("Final train loss", "final_train_loss")]:
        L += ["", f"### {title} (mean ± std over 3 seeds, {d['epochs']} epochs)", "| Optimizer | " + " | ".join(SCHEDS) + " |", "|---|---|---|---|"]
        for o in OPTS: L.append(f"| {o} | " + " | ".join(f(R[f'{o}|{s}'][key]) for s in SCHEDS) + " |")
    d3 = load("part3.json"); R3, ES = d3["R"], d3["ES"]
    L += ["", "## Part 3 - regularisation (80 epochs, 3 seeds)", "| Config | train acc | val acc | train-val gap | val loss @end | min val loss | test acc |", "|---|---|---|---|---|---|---|"]
    for k, v in R3.items(): L.append(f"| {k} | {f(v['final_train_acc'])} | {f(v['final_val_acc'])} | {f(v['final_gap'])} | {f(v['final_val_loss'])} | {f(v['min_val_loss'])} | {f(v['test_acc'])} |")
    L += ["", "| Early stopping (patience 10) | epochs run | best epoch | test acc |", "|---|---|---|---|"]
    for k, v in ES.items(): L.append(f"| {k} | {np.mean(v['stopped']) + 1:.0f} | {np.mean(v['best']) + 1:.0f} | {f(v['test_acc'])} |")
    d4 = load("part4.json")["R"]
    L += ["", "## Part 4 - plain vs residual (30 epochs, 3 seeds)", "| Opt | blocks | type | final train loss | val acc | test acc |", "|---|---|---|---|---|---|"]
    for k, v in d4.items():
        o, dp, t = k.split("|"); L.append(f"| {o} | {dp} | {t} | {f(v['final_train_loss'])} | {f(v['final_val_acc'])} | {f(v['test_acc'])} |")
    open(f"{OUT}/results_tables.md", "w").write("\n".join(L)); print("\n".join(L))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--parts", nargs="+", type=int, default=[1, 2, 3, 4, 5]); a = ap.parse_args()
    for p in a.parts:
        t0 = time.time(); print(f"== part {p}")
        {1: part1, 2: lambda: (part2(), plot_part2()), 3: lambda: (part3(), plot_part3()), 4: lambda: (part4(), plot_part4()), 5: tables}[p]()
        print(f"   ({time.time() - t0:.0f}s)")
