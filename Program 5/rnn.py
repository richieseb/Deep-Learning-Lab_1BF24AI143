# %% [markdown]
# # Program 5 - Basic RNN and backpropagation through time (BPTT) in NumPy; spoken-digit classification from MFCCs
#   python rnn_bptt_lab.py --parts 1 2 3 4 5
#     1: MFCC extraction + numerical gradient check      2: train/evaluate (official split, speaker-independent, baselines)
#     3: ablations (hidden size, gradient clipping)      4: hidden-state, trajectory and gradient-flow figures      5: tables
# Data: Free Spoken Digit Dataset (FSDD), 3000 recordings of digits 0-9 by 6 speakers (8 kHz).  MFCCs are computed here in NumPy.
# To use your own prepared MFCC sequences, pass --mfcc_npz file.npz with arrays X (object array of (T_i, D) float arrays),
# y (int labels) and optionally spk (speaker ids) and idx (recording index); see load_features().

# %%
import os, re, sys, json, time, glob, argparse
import numpy as np
from scipy.io import wavfile
from scipy.fft import dct
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT, CACHE, FSDD = "outputs", ".cache", os.environ.get("FSDD_DIR", "fsdd/recordings")
os.makedirs(OUT, exist_ok=True); os.makedirs(CACHE, exist_ok=True)
def save(name, obj): json.dump(obj, open(f"{OUT}/{name}", "w"))
def load(name): return json.load(open(f"{OUT}/{name}"))

# %% [markdown]
# ## 1. MFCC features (NumPy)
# pre-emphasis -> 25 ms Hamming frames every 12.5 ms -> |FFT|^2 -> 26 mel filters (0-4 kHz) -> log -> DCT -> 12 cepstral coefficients
# + log-energy = 13 features, plus first-order deltas = 26 features per frame.  Leading/trailing silence is trimmed; per-utterance cepstral mean subtraction.

# %%
def hz2mel(f): return 2595.0 * np.log10(1.0 + f / 700.0)
def mel2hz(m): return 700.0 * (10 ** (m / 2595.0) - 1.0)

def mel_filterbank(n_filt, n_fft, sr):
    pts = mel2hz(np.linspace(hz2mel(0), hz2mel(sr / 2), n_filt + 2)); bins = np.floor((n_fft + 1) * pts / sr).astype(int)
    fb = np.zeros((n_filt, n_fft // 2 + 1))
    for m in range(1, n_filt + 1):
        l, c, r = bins[m - 1], bins[m], bins[m + 1]
        for k in range(l, c): fb[m - 1, k] = (k - l) / max(c - l, 1)
        for k in range(c, r): fb[m - 1, k] = (r - k) / max(r - c, 1)
    return fb

def mfcc(sig, sr=8000, win=200, hop=100, n_fft=256, n_filt=26, n_ceps=12, trim_db=35.0):
    sig = sig.astype(np.float64); sig = sig / (np.abs(sig).max() + 1e-9); sig = np.append(sig[0], sig[1:] - 0.97 * sig[:-1])      # normalise, pre-emphasis
    if len(sig) < win: sig = np.pad(sig, (0, win - len(sig)))
    n = 1 + (len(sig) - win) // hop; idx = np.arange(win)[None, :] + hop * np.arange(n)[:, None]
    frames = sig[idx] * np.hamming(win); spec = np.abs(np.fft.rfft(frames, n_fft)) ** 2
    energy = np.log(spec.sum(1) + 1e-10); keep = np.nonzero(energy > energy.max() - trim_db / 4.343)[0]      # 4.343 = 10/ln(10): dB -> natural-log power
    lo, hi = keep[0], keep[-1] + 1; spec, energy = spec[lo:hi], energy[lo:hi]                                     # trim silence
    logmel = np.log(spec @ mel_filterbank(n_filt, n_fft, sr).T + 1e-10)
    ceps = dct(logmel, type=2, axis=1, norm="ortho")[:, 1:n_ceps + 1]; ceps = ceps - ceps.mean(0, keepdims=True)  # cepstral mean subtraction
    static = np.concatenate([ceps, energy[:, None] - energy.max()], 1)                                           # 12 MFCC + log-energy (relative)
    pad = np.pad(static, ((2, 2), (0, 0)), mode="edge"); delta = (2 * (pad[4:] - pad[:-4]) + (pad[3:-1] - pad[1:-3])) / 10.0
    return np.concatenate([static, delta], 1).astype(np.float32)                                                 # (T, 26)

def extract_fsdd():
    X, y, spk, idx = [], [], [], []
    for f in sorted(glob.glob(f"{FSDD}/*.wav")):
        d, s, i = re.match(r"(\d+)_([a-z]+)_(\d+)\.wav", os.path.basename(f)).groups(); sr, sig = wavfile.read(f)
        X.append(mfcc(sig, sr)); y.append(int(d)); spk.append(s); idx.append(int(i))
    return X, np.array(y), np.array(spk), np.array(idx)

def load_features(npz=None):
    """Returns X (list of (T_i, D) arrays), y, spk, idx.  Cached in .cache/fsdd_mfcc.npz (same format --mfcc_npz expects)."""
    path = npz or f"{CACHE}/fsdd_mfcc.npz"
    if not os.path.exists(path):
        X, y, spk, idx = extract_fsdd(); o = np.empty(len(X), dtype=object); o[:] = X; np.savez(path, X=o, y=y, spk=spk, idx=idx)
    z = np.load(path, allow_pickle=True); n = len(z["y"])
    return list(z["X"]), z["y"], (z["spk"] if "spk" in z else np.array(["?"] * n)), (z["idx"] if "idx" in z else np.arange(n))

def make_split(X, y, spk, idx, protocol, seed=0):
    """official: FSDD convention (recording index 0-4 = test) + 10% stratified validation;  speaker: hold out one speaker for test, one for validation."""
    rng = np.random.default_rng(seed)
    if protocol == "official":
        te = idx < 5; pool = np.nonzero(~te)[0]; va = []
        for c in range(10): ids = rng.permutation(pool[y[pool] == c]); va += list(ids[:len(ids) // 10])
        va = np.array(va); tr = np.setdiff1d(pool, va); te = np.nonzero(te)[0]
    else:
        te, va = np.nonzero(spk == "theo")[0], np.nonzero(spk == "yweweler")[0]; tr = np.nonzero((spk != "theo") & (spk != "yweweler"))[0]
    allf = np.concatenate([X[i] for i in tr]); mu, sd = allf.mean(0), allf.std(0) + 1e-6                          # normalisation statistics from TRAIN only
    pack = lambda ids: ([(X[i] - mu) / sd for i in ids], y[ids])
    return dict(train=pack(tr), val=pack(va), test=pack(te), mu=mu, sd=sd, n=(len(tr), len(va), len(te)))

def pad_batch(seqs, dtype=np.float32):
    L = np.array([len(s) for s in seqs]); X = np.zeros((len(seqs), L.max(), seqs[0].shape[1]), dtype)
    for i, s in enumerate(seqs): X[i, :len(s)] = s
    return X, L

# %% [markdown]
# ## 2. The RNN and BPTT
# Elman RNN, many-to-one:   h_t = tanh(x_t Wxh + h_{t-1} Whh + bh),  h_0 = 0,   logits = h_T Why + by,   loss = softmax cross-entropy.
# Variable-length batches are padded; a mask keeps h unchanged after an utterance ends, so h_T is the state at its last real frame.
# BPTT: dL/dh_T = dlogits Why^T; for t = T..1:  da_t = dh_t * (1 - h_t^2) * mask_t;  dWxh += x_t^T da_t;  dWhh += h_{t-1}^T da_t;  dh_{t-1} = da_t Whh^T (+ carried gradient where masked).

# %%
class RNN:
    """readout='last': logits = h_T Why + by (basic many-to-one RNN);  readout='mean': logits = mean_t(h_t) Why + by (mean over the real frames)"""
    def __init__(s, n_in, n_hid, n_out, seed=0, whh_scale=1.0, dtype=np.float32, readout="last"):
        rng = np.random.default_rng(seed); q, _ = np.linalg.qr(rng.standard_normal((n_hid, n_hid)))               # orthogonal recurrent init
        s.p = {"Wxh": rng.standard_normal((n_in, n_hid)) / np.sqrt(n_in), "Whh": q * whh_scale, "bh": np.zeros(n_hid),
               "Why": rng.standard_normal((n_hid, n_out)) / np.sqrt(n_hid), "by": np.zeros(n_out)}
        s.p = {k: v.astype(dtype) for k, v in s.p.items()}; s.n_hid, s.readout = n_hid, readout

    def forward(s, X, lens):
        P = s.p; B, T, _ = X.shape; H = np.zeros((B, T + 1, s.n_hid), X.dtype); mask = (np.arange(T)[None, :] < lens[:, None]).astype(X.dtype)
        for t in range(T):
            h = np.tanh(X[:, t] @ P["Wxh"] + H[:, t] @ P["Whh"] + P["bh"]); m = mask[:, t:t + 1]; H[:, t + 1] = m * h + (1 - m) * H[:, t]
        pool = H[:, T] if s.readout == "last" else (H[:, 1:] * mask[:, :, None]).sum(1) / lens[:, None].astype(X.dtype)
        return pool @ P["Why"] + P["by"], (X, H, mask, pool, lens)

    def backward(s, cache, dlogits, track=False):
        P = s.p; X, H, mask, pool, lens = cache; B, T, _ = X.shape; G = {k: np.zeros_like(v) for k, v in P.items()}
        G["Why"] = pool.T @ dlogits; G["by"] = dlogits.sum(0); dpool = dlogits @ P["Why"].T; norms = np.zeros((B, T)) if track else None
        dh = dpool.copy() if s.readout == "last" else np.zeros_like(dpool)                                          # last: gradient enters at t=T; mean: at every real frame
        for t in reversed(range(T)):
            m = mask[:, t:t + 1]
            if s.readout == "mean": dh = dh + dpool * m / lens[:, None]
            if track: norms[:, t] = np.linalg.norm(dh, axis=1)                                                    # ||dL/dh_{t+1}|| per sample
            da = dh * m * (1 - H[:, t + 1] ** 2)
            G["Wxh"] += X[:, t].T @ da; G["Whh"] += H[:, t].T @ da; G["bh"] += da.sum(0); dh = dh * (1 - m) + da @ P["Whh"].T
        return (G, norms) if track else G

def softmax_ce(logits, y):
    z = logits - logits.max(1, keepdims=True); e = np.exp(z); p = e / e.sum(1, keepdims=True); n = len(y)
    loss = float(-np.log(p[np.arange(n), y] + 1e-12).mean()); d = p.copy(); d[np.arange(n), y] -= 1; return loss, d / n, p

# %% [markdown]
# ## 3. Numerical gradient check (float64, centred differences, variable-length batch)

# %%
def gradient_check(eps=1e-5, seed=0, readout="last"):
    rng = np.random.default_rng(seed); net = RNN(5, 6, 4, seed=seed, whh_scale=1.0, dtype=np.float64, readout=readout)
    X = rng.standard_normal((4, 7, 5)); lens = np.array([7, 3, 5, 6]); y = rng.integers(0, 4, 4)
    for b in range(4): X[b, lens[b]:] = rng.standard_normal((7 - lens[b], 5)) * 10          # garbage in the padding: must have no effect
    lg, cache = net.forward(X, lens); _, dl, _ = softmax_ce(lg, y); G = net.backward(cache, dl); res = {}
    for k, p in net.p.items():
        errs = []
        for i in np.ndindex(*p.shape):
            o = p[i]; p[i] = o + eps; lp = softmax_ce(net.forward(X, lens)[0], y)[0]; p[i] = o - eps; lm = softmax_ce(net.forward(X, lens)[0], y)[0]; p[i] = o
            num = (lp - lm) / (2 * eps); a = G[k][i]; errs.append(abs(num - a) / max(abs(num) + abs(a), 1e-8) if abs(num) + abs(a) > 1e-10 else 0.0)
        res[k] = dict(n_checked=len(errs), max_rel_err=float(max(errs)), mean_rel_err=float(np.mean(errs)))
    X2 = X.copy()
    for b in range(4): X2[b, lens[b]:] = 0.0
    res["padding_invariance_max_abs_diff"] = float(np.abs(net.forward(X, lens)[0] - net.forward(X2, lens)[0]).max())
    return res

# %% [markdown]
# ## 4. Training and evaluation

# %%
def global_norm(G): return float(np.sqrt(sum((g.astype(np.float64) ** 2).sum() for g in G.values())))

def evaluate(net, data, bs=100):
    seqs, y = data; order = np.argsort([len(s) for s in seqs]); P = np.zeros(len(y), int); L = 0.0
    for i in range(0, len(y), bs):
        b = order[i:i + bs]; X, lens = pad_batch([seqs[j] for j in b]); lg, _ = net.forward(X, lens); L += softmax_ce(lg, y[b])[0] * len(b); P[b] = lg.argmax(1)
    return L / len(y), float((P == y).mean()), P

def train(split, hid=64, epochs=30, lr=3e-3, clip=5.0, batch=32, seed=0, whh_scale=1.0, readout="last", verbose=False):
    (Xtr, ytr), val, test = split["train"], split["val"], split["test"]; D = Xtr[0].shape[1]
    net = RNN(D, hid, 10, seed, whh_scale, readout=readout); rng = np.random.default_rng(seed + 5); m = {k: np.zeros_like(v) for k, v in net.p.items()}; v = {k: np.zeros_like(x) for k, x in net.p.items()}
    H = dict(train_loss=[], train_acc=[], val_loss=[], val_acc=[], grad_norm=[], frac_clipped=[]); best, bw, t0, step = -1.0, None, time.time(), 0
    lens_all = np.array([len(s) for s in Xtr])
    for ep in range(epochs):
        perm = rng.permutation(len(ytr)); chunks = [perm[i:i + batch * 8] for i in range(0, len(perm), batch * 8)]          # sort inside chunks: similar lengths per batch
        batches = [c[np.argsort(lens_all[c])][i:i + batch] for c in chunks for i in range(0, len(c), batch)]; rng.shuffle(batches)
        tl, ta, gn, nclip = 0.0, 0, [], 0
        for b in batches:
            X, lens = pad_batch([Xtr[j] for j in b]); lg, cache = net.forward(X, lens); loss, dl, p = softmax_ce(lg, ytr[b]); G = net.backward(cache, dl)
            g = global_norm(G); gn.append(g)
            if clip and g > clip:
                nclip += 1
                for k in G: G[k] *= clip / g
            step += 1
            for k in net.p:
                m[k] = 0.9 * m[k] + 0.1 * G[k]; v[k] = 0.999 * v[k] + 0.001 * G[k] ** 2
                net.p[k] -= (lr * (m[k] / (1 - 0.9 ** step)) / (np.sqrt(v[k] / (1 - 0.999 ** step)) + 1e-8)).astype(net.p[k].dtype)
            tl += loss * len(b); ta += int((p.argmax(1) == ytr[b]).sum())
        vl, va, _ = evaluate(net, val)
        for k, x in zip(H, [tl / len(ytr), ta / len(ytr), vl, va, float(np.mean(gn)), nclip / len(batches)]): H[k].append(float(x))
        if va > best: best, bw, be = va, {k: x.copy() for k, x in net.p.items()}, ep
        if verbose: print(f"    ep {ep + 1:2d} loss={tl / len(ytr):.3f} train={ta / len(ytr):.3f} val={va:.3f} |g|={np.mean(gn):.2f} ({time.time() - t0:.0f}s)", flush=True)
    net.p = bw; tl_, ta_, pred = evaluate(net, test); H.update(best_epoch=int(be), best_val=float(best), test_acc=ta_, test_loss=tl_, pred=pred.tolist(), time=time.time() - t0, params=int(sum(x.size for x in net.p.values())))
    return net, H

def utterance_features(seqs):
    """order-free baseline features: mean and std over time; and 3-segment means (coarse temporal order)"""
    f1 = np.array([np.concatenate([s.mean(0), s.std(0)]) for s in seqs]); f2 = np.array([np.concatenate([c.mean(0) for c in np.array_split(s, 3)]) for s in seqs]); return f1, f2

def baselines(split):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    out = {}; (Xtr, ytr), (Xva, yva), (Xte, yte) = split["train"], split["val"], split["test"]; Ftr, Fva, Fte = utterance_features(Xtr), utterance_features(Xva), utterance_features(Xte)
    for i, name in enumerate(("logreg_mean_std", "logreg_3segment_means")):
        sc = StandardScaler().fit(Ftr[i]); best = (-1, None)
        for C in (0.01, 0.1, 1.0):
            clf = LogisticRegression(C=C, max_iter=2000).fit(sc.transform(Ftr[i]), ytr); va = clf.score(sc.transform(Fva[i]), yva)
            if va > best[0]: best = (va, clf)
        out[name] = dict(val_acc=float(best[0]), test_acc=float(best[1].score(sc.transform(Fte[i]), yte)))
    return out

# %% [markdown]
# ## Experiments

# %%
def part1(feats):
    X, y, spk, idx = feats; lens = np.array([len(s) for s in X]); print(f"  {len(X)} utterances, frames/utterance: min {lens.min()} median {int(np.median(lens))} max {lens.max()}, features {X[0].shape[1]}")
    gc = gradient_check(); gm = gradient_check(readout="mean"); save("gradcheck.json", dict(check=gc, check_mean=gm, frames=dict(min=int(lens.min()), median=float(np.median(lens)), max=int(lens.max()), n=len(X))))
    for name, g in (("last", gc), ("mean", gm)):
        for k, v in g.items(): print(f"  [{name}] {k:34s}", v if isinstance(v, float) else f"max rel err {v['max_rel_err']:.2e} over {v['n_checked']} entries")

SETTINGS = {"rnn64": dict(hid=64), "rnn64mean": dict(hid=64, readout="mean")}

def part2(feats, epochs=30):
    R = load("part2.json") if os.path.exists(f"{OUT}/part2.json") else {}; t0 = time.time()
    for protocol in ("official", "speaker"):
        split = make_split(*feats, protocol)
        if f"{protocol}|baselines" not in R: R[f"{protocol}|baselines"] = baselines(split); print(f"  {protocol} baselines", R[f"{protocol}|baselines"], f"split sizes {split['n']}", flush=True)
        for name, kw in SETTINGS.items():
            for seed in range(5):
                key = f"{protocol}|{name}|seed{seed}"
                if key in R: continue
                if time.time() - t0 > 200: print("  (time budget reached - rerun to resume)"); save("part2.json", R); return
                net, H = train(split, epochs=epochs, seed=seed, **kw); R[key] = H; save("part2.json", R)
                if seed == 0 and name == "rnn64": np.savez(f"{OUT}/rnn_{protocol}.npz", mu=split["mu"], sd=split["sd"], **net.p)
            a = [R[f"{protocol}|{name}|seed{s}"]["test_acc"] for s in range(5)]; print(f"  {protocol:8s} {name:10s} test acc {np.mean(a):.3f} ± {np.std(a):.3f}  {['%.3f' % x for x in a]}", flush=True)
    save("part2.json", R)

ABL = {"hid32": dict(hid=32), "hid128": dict(hid=128), "hid256": dict(hid=256), "noclip": dict(hid=64, clip=None), "clip1": dict(hid=64, clip=1.0),
       "lr1e-2_noclip": dict(hid=64, lr=1e-2, clip=None), "whh_scale2.0_noclip": dict(hid=64, whh_scale=2.0, clip=None), "whh_scale0.5": dict(hid=64, whh_scale=0.5)}

def part3(feats, epochs=30):
    R = load("part3.json") if os.path.exists(f"{OUT}/part3.json") else {}; t0 = time.time()
    for protocol in ("official", "speaker"):
        split = make_split(*feats, protocol)
        for name, kw in ABL.items():
            for seed in range(3):
                key = f"{protocol}|{name}|seed{seed}"
                if key in R: continue
                if time.time() - t0 > 230: print("  (time budget reached - rerun to resume)"); save("part3.json", R); return
                _, H = train(split, epochs=epochs, seed=seed, **kw); R[key] = {k: H[k] for k in H if k != "pred"}; save("part3.json", R)
            a = [R[f"{protocol}|{name}|seed{s}"]["test_acc"] for s in range(3)]
            print(f"  {protocol:8s} {name:20s} test {np.mean(a):.3f} ± {np.std(a):.3f}  mean|g|={np.mean([np.mean(R[f'{protocol}|{name}|seed{s}']['grad_norm']) for s in range(3)]):.2f}", flush=True)

# %% [markdown]
# ## 5. Figures: hidden-state evolution, trajectories, gradient flow through time

# %%
def load_net(protocol="official"):
    z = np.load(f"{OUT}/rnn_{protocol}.npz"); net = RNN(26, z["Wxh"].shape[1], 10); net.p = {k: z[k].astype(np.float32) for k in net.p}; return net

def hidden_states(net, seq):
    X, lens = pad_batch([seq]); _, cache = net.forward(X, lens); return cache[1][0, 1:len(seq) + 1]                    # (T, hid)

def part4(feats):
    split = make_split(*feats, "official"); net = load_net("official"); Xte, yte = split["test"]; CL = [str(i) for i in range(10)]
    pred = evaluate(net, split["test"])[2]; print("  test acc of the model used for figures:", float((pred == yte).mean()))
    # (a) hidden-state evolution for four utterances: MFCC, hidden units (sorted by time of peak), class belief P(digit | h_t)
    pick = [int(np.nonzero((yte == d) & (pred == d))[0][0]) for d in (0, 3, 7, 9)]; fig, ax = plt.subplots(3, 4, figsize=(15, 8.5))
    for j, i in enumerate(pick):
        h = hidden_states(net, Xte[i]); order = np.argsort(h.argmax(0)); ax[0, j].imshow(Xte[i][:, :13].T, aspect="auto", cmap="coolwarm", vmin=-3, vmax=3)
        ax[0, j].set(title=f"utterance of digit {yte[i]}: MFCC (13 coeff.)", ylabel="coefficient" if j == 0 else "")
        ax[1, j].imshow(h[:, order].T, aspect="auto", cmap="RdBu_r", vmin=-1, vmax=1); ax[1, j].set(title="hidden units h_t (sorted by peak time)", ylabel="unit" if j == 0 else "")
        pr = np.exp(h @ net.p["Why"] + net.p["by"]); pr /= pr.sum(1, keepdims=True)
        for c in range(10): ax[2, j].plot(pr[:, c], color="C3" if c == yte[i] else "0.75", lw=2.2 if c == yte[i] else 1, zorder=3 if c == yte[i] else 1)
        ax[2, j].set(xlabel="frame t", ylim=(0, 1), title=f"P(class | h_t) - red = true digit {yte[i]}", ylabel="probability" if j == 0 else "")
    plt.tight_layout(); plt.savefig(f"{OUT}/p2_hidden_state_evolution.png", dpi=130); plt.close()
    # (b) PCA trajectories of the hidden state
    Hs = [hidden_states(net, s) for s in Xte]; A = np.concatenate(Hs); mu = A.mean(0); _, _, Vt = np.linalg.svd(A - mu, full_matrices=False); proj = [(h - mu) @ Vt[:2].T for h in Hs]
    fig, ax = plt.subplots(1, 2, figsize=(14, 6)); cm = plt.get_cmap("tab10")
    for d in range(10):
        for i in np.nonzero(yte == d)[0][:6]: ax[0].plot(proj[i][:, 0], proj[i][:, 1], color=cm(d), alpha=.5, lw=1)
        ax[1].scatter(*np.array([proj[i][-1] for i in np.nonzero(yte == d)[0]]).T, color=cm(d), s=18, label=str(d))
    for i in range(0, len(yte), 25): ax[0].scatter(*proj[i][0], marker="o", color="k", s=14); ax[0].scatter(*proj[i][-1], marker="s", color=cm(yte[i]), edgecolor="k", s=26, zorder=5)
    ax[0].set(title="Hidden-state trajectories in the top-2 PCA plane (dot = first frame, square = last frame)", xlabel="PC 1", ylabel="PC 2")
    ax[1].set(title="Final hidden state h_T of every test utterance, coloured by digit", xlabel="PC 1", ylabel="PC 2"); ax[1].legend(ncol=5, fontsize=8)
    plt.tight_layout(); plt.savefig(f"{OUT}/p3_hidden_state_pca.png", dpi=130); plt.close()
    # (c) BPTT gradient flow: ||dL/dh_t|| as a function of the lag T - t, for different recurrent-weight scales and for the trained net
    seqs = Xte[:150]; ys = yte[:150]; fig, ax = plt.subplots(1, 2, figsize=(13, 4.6)); flow = {}
    nets = {f"untrained, ||Whh|| scale {s}": RNN(26, 64, 10, seed=0, whh_scale=s) for s in (0.5, 1.0, 1.5, 2.5)}; nets["trained (official split)"] = net
    for name, n in nets.items():
        acc = np.zeros(40); cnt = np.zeros(40)
        for s, yy in zip(seqs, ys):
            X, lens = pad_batch([s]); lg, cache = n.forward(X, lens); _, dl, _ = softmax_ce(lg, np.array([yy])); _, nrm = n.backward(cache, dl, track=True); T = len(s)
            for lag in range(min(T, 40)): acc[lag] += nrm[0, T - 1 - lag]; cnt[lag] += 1
        flow[name] = (acc / np.maximum(cnt, 1))[cnt > 20]; ax[0].semilogy(flow[name] / flow[name][0], marker="o", ms=3, label=name, lw=2.2 if "trained (" in name else 1.3)
    ax[0].set(xlabel="lag T - t (frames before the end)", ylabel="||dL/dh_t|| relative to the last step", title="Gradient flow through time (BPTT)"); ax[0].legend(fontsize=7)
    ax[1].bar(range(26), [np.abs(net.p["Wxh"][i]).mean() for i in range(26)], color=["C0"] * 13 + ["C1"] * 13); ax[1].set(xlabel="input feature (0-11 MFCC, 12 log-energy | 13-25 deltas)", ylabel="mean |input weight|", title="How strongly the trained RNN reads each input feature")
    plt.tight_layout(); plt.savefig(f"{OUT}/p4_bptt_gradient_flow.png", dpi=130); plt.close()
    save("gradient_flow.json", {k: [float(x) for x in v / v[0]] for k, v in flow.items()})
    # (d) learning curves + confusion matrix
    R = load("part2.json"); r = R["official|rnn64|seed0"]; fig, ax = plt.subplots(1, 3, figsize=(16, 4.3))
    for pr in ("official", "speaker"):
        k = f"{pr}|rnn64|seed0"
        if k in R: ax[0].plot(R[k]["train_loss"], label=f"{pr} train"); ax[0].plot(R[k]["val_loss"], "--", label=f"{pr} val"); ax[1].plot(R[k]["val_acc"], label=pr)
    ax[0].set(xlabel="epoch", ylabel="loss", title="Loss"); ax[0].legend(fontsize=8); ax[1].set(xlabel="epoch", ylabel="validation accuracy", title="Validation accuracy"); ax[1].legend()
    cmx = np.zeros((10, 10), int)
    for t, p in zip(yte, pred): cmx[t, p] += 1
    ax[2].imshow(cmx, cmap="Blues"); ax[2].set_xticks(range(10)); ax[2].set_yticks(range(10)); ax[2].set(xlabel="predicted digit", ylabel="true digit", title="Confusion matrix (official test split)")
    for i in range(10):
        for j in range(10):
            if cmx[i, j]: ax[2].text(j, i, cmx[i, j], ha="center", va="center", fontsize=7, color="w" if cmx[i, j] > cmx.max() / 2 else "k")
    plt.tight_layout(); plt.savefig(f"{OUT}/p5_training_and_confusion.png", dpi=130); plt.close()

def tables():
    gc = load("gradcheck.json"); R = load("part2.json"); ms = lambda a: f"{np.mean(a):.3f} ± {np.std(a):.3f}"
    T = ["## Numerical gradient check (float64, centred differences eps=1e-5, variable-length batch; every entry of every parameter checked)", "| Readout | Parameter | entries | max relative error | mean relative error |", "|---|---|---|---|---|"]
    for name, g in (("last hidden state", gc["check"]), ("mean of hidden states", gc["check_mean"])):
        for k, v in g.items():
            if isinstance(v, dict): T.append(f"| {name} | {k} | {v['n_checked']} | {v['max_rel_err']:.2e} | {v['mean_rel_err']:.2e} |")
    T += ["", f"Padding invariance (garbage in padded frames changes the logits by at most): {gc['check']['padding_invariance_max_abs_diff']:.1e}", "",
          f"Frames per utterance: min {gc['frames']['min']}, median {gc['frames']['median']:.0f}, max {gc['frames']['max']} (12.5 ms hop; {gc['frames']['n']} utterances).", "",
          "## Spoken-digit classification, test accuracy (mean ± std over 5 seeds; 64 hidden units)", "| Model | official FSDD split | speaker-independent (test speaker 'theo') |", "|---|---|---|"]
    acc = lambda pr, name: [R[f"{pr}|{name}|seed{s}"]["test_acc"] for s in range(5)]
    T.append(f"| logistic regression, mean+std of MFCCs (no order) | {R['official|baselines']['logreg_mean_std']['test_acc']:.3f} | {R['speaker|baselines']['logreg_mean_std']['test_acc']:.3f} |")
    T.append(f"| logistic regression, 3-segment means (coarse order) | {R['official|baselines']['logreg_3segment_means']['test_acc']:.3f} | {R['speaker|baselines']['logreg_3segment_means']['test_acc']:.3f} |")
    T.append(f"| basic RNN, last hidden state | {ms(acc('official', 'rnn64'))} | {ms(acc('speaker', 'rnn64'))} |")
    T.append(f"| basic RNN, mean of hidden states | {ms(acc('official', 'rnn64mean'))} | {ms(acc('speaker', 'rnn64mean'))} |")
    if os.path.exists(f"{OUT}/part3.json"):
        R3 = load("part3.json"); T += ["", "## Ablations of the basic RNN (last-hidden readout; 3 seeds; test accuracy and mean gradient norm before clipping)", "| Setting | parameters | official split | grad norm | speaker-independent | grad norm |", "|---|---|---|---|---|---|"]
        T.append(f"| main: hidden 64, clip 5, lr 3e-3, orthogonal Whh | 6,474 | {ms(acc('official', 'rnn64')[:3])} | {np.mean([np.mean(R[f'official|rnn64|seed{s}']['grad_norm']) for s in range(3)]):.1f} | {ms(acc('speaker', 'rnn64')[:3])} | {np.mean([np.mean(R[f'speaker|rnn64|seed{s}']['grad_norm']) for s in range(3)]):.1f} |")
        for name in ABL:
            row = [f"| {name} | {R3[f'official|{name}|seed0']['params']:,} "]
            for pr in ("official", "speaker"):
                a = [R3[f"{pr}|{name}|seed{s}"] for s in range(3)]; row.append(f"| {ms([x['test_acc'] for x in a])} | {np.mean([np.mean(x['grad_norm']) for x in a]):.1f} ")
            T.append("".join(row) + "|")
    open(f"{OUT}/results_tables.md", "w").write("\n".join(T)); print("\n".join(T))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--parts", nargs="+", type=int, default=[1, 2, 3, 4, 5]); ap.add_argument("--mfcc_npz"); a = ap.parse_args()
    t0 = time.time(); feats = load_features(a.mfcc_npz); print(f"features ready ({time.time() - t0:.0f}s)")
    for p in a.parts:
        t0 = time.time(); print(f"== part {p}"); {1: lambda: part1(feats), 2: lambda: part2(feats), 3: lambda: part3(feats), 4: lambda: part4(feats), 5: tables}[p](); print(f"   ({time.time() - t0:.0f}s)")
