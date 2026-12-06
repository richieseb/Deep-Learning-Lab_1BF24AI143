# %% [markdown]
# # Program 4 - Multi-kernel 1D CNN for AG News, mean-pooled baseline, and a character-word fusion extension
# Task: 4-class news topic classification (World, Sports, Business, Sci/Tech).  TensorFlow/Keras, CPU.
#   python text_cnn_lab.py --parts 1 2 3 4
#     1: mean-pooled embedding baseline vs multi-kernel CNN (and single- vs multi-kernel)
#     2: extension + ablation (word-only / char-only / char-word fusion, clean vs typo-augmented training)
#     3: robustness curves + figures   4: tables
#
# STUDENT EXTENSION: robustness to spelling errors through character-word feature fusion.
#   A word-level CNN sees a misspelled word ("econmy") as an unknown token.  A small character CNN reads each word's
#   letters and produces a word feature that survives small typos; it is concatenated with the word embedding
#   (fusion) before the multi-kernel text CNN.  Ablation: word-only vs char-only vs fusion, each trained on clean text
#   or with random typo augmentation, evaluated on clean and increasingly noisy test sets.

# %%
import os, re, csv, json, time, argparse, collections
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3"); os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers as L
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT, CACHE, DATA = "outputs", ".cache", os.environ.get("AG_DIR", "data")
os.makedirs(OUT, exist_ok=True); os.makedirs(CACHE, exist_ok=True)
CLASSES = ["World", "Sports", "Business", "Sci/Tech"]
N_TRAIN, N_VAL, MAXW, MAXC, VOCAB = 20000, 2000, 40, 12, 20000      # subset sizes, words/doc, chars/word, vocabulary size
NOISE_LEVELS = [0.0, 0.1, 0.2, 0.3]                                   # per-word probability of a typo at test time
P_TRAIN_NOISE = 0.15                                                  # typo probability used for augmentation
EPOCHS, SEEDS = 5, [0]
WDROP = float(os.environ.get("WDROP", 0.5))      # word-dropout rate, chosen on validation accuracy (see README)

def save(name, obj): json.dump(obj, open(f"{OUT}/{name}", "w"))
def load(name): return json.load(open(f"{OUT}/{name}"))

# %% [markdown]
# ## 0. Data: AG News (title + description), tokenisation, word/char index arrays

# %%
def read_csv(path):
    X, y = [], []
    for r in csv.reader(open(path, encoding="utf-8")):
        X.append(re.sub(r"\\", " ", r[1] + " " + r[2])); y.append(int(r[0]) - 1)
    return X, np.array(y)

def tokenize(t): return re.findall(r"[a-z0-9]+", t.lower())[:MAXW]

CHARS = "abcdefghijklmnopqrstuvwxyz0123456789"; CIDX = {c: i + 1 for i, c in enumerate(CHARS)}      # 0 = padding

def encode_word(w):
    r = np.zeros(MAXC, np.int32)
    for k, c in enumerate(w[:MAXC]): r[k] = CIDX[c]
    return r

class Corpus:
    """Holds token strings plus word-id (N, MAXW) and char-id (N, MAXW, MAXC) arrays for one split."""
    def __init__(s, toks, y, vocab):
        s.toks, s.y, s.vocab = toks, np.asarray(y), vocab; N = len(toks)
        s.W = np.zeros((N, MAXW), np.int32); s.C = np.zeros((N, MAXW, MAXC), np.int32)
        for i, t in enumerate(toks):
            for j, w in enumerate(t): s.W[i, j] = vocab.get(w, 1); s.C[i, j] = encode_word(w)
    def inputs(s): return [s.W, s.C]

def perturb_word(w, rng):
    """one random typo: swap two adjacent letters, delete, insert or substitute a random letter"""
    op = rng.integers(4); i = int(rng.integers(len(w) - 1)) if len(w) > 1 else 0; ch = CHARS[int(rng.integers(26))]
    if op == 0: return w[:i] + w[i + 1] + w[i] + w[i + 2:]
    if op == 1: return w[:i] + w[i + 1:]
    if op == 2: return w[:i] + ch + w[i:]
    return w[:i] + ch + w[i + 1:]

def add_typos(corp, p, rng):
    """Return a copy of the corpus in which each word of length >= 3 gets a typo with probability p."""
    new = Corpus.__new__(Corpus); new.vocab, new.y = corp.vocab, corp.y; new.W, new.C = corp.W.copy(), corp.C.copy(); new.toks = [list(t) for t in corp.toks]
    for i, j in zip(*np.nonzero(rng.random(corp.W.shape) < p)):
        if j < len(new.toks[i]) and len(new.toks[i][j]) >= 3:
            w = perturb_word(new.toks[i][j], rng); new.toks[i][j] = w; new.W[i, j] = corp.vocab.get(w, 1); new.C[i, j] = encode_word(w)
    return new

def load_data(seed=0):
    rng = np.random.default_rng(seed); Xa, ya = read_csv(f"{DATA}/train.csv"); Xt, yt = read_csv(f"{DATA}/test.csv")
    perm = rng.permutation(len(ya)); tr, va = perm[:N_TRAIN], perm[N_TRAIN:N_TRAIN + N_VAL]
    toks = lambda X, idx: [tokenize(X[i]) for i in idx]
    ttr = toks(Xa, tr); cnt = collections.Counter(w for t in ttr for w in t)
    vocab = {w: i + 2 for i, (w, c) in enumerate(cnt.most_common(VOCAB)) if c >= 2}          # 0 = pad, 1 = unknown
    return dict(train=Corpus(ttr, ya[tr], vocab), val=Corpus(toks(Xa, va), ya[va], vocab), test=Corpus([tokenize(t) for t in Xt], yt, vocab), vocab=vocab)

def unk_rate(corp):
    valid = corp.W > 0; return float(((corp.W == 1) & valid).sum() / valid.sum())

# %% [markdown]
# ## 1. Models

# %%
def conv_pool(x, kernels, filters):
    """multi-kernel 1D CNN block (Kim 2014): parallel Conv1D with several widths -> global max-pool -> concatenate"""
    outs = [L.GlobalMaxPooling1D()(L.Conv1D(filters, k, activation="relu", kernel_initializer="he_normal")(x)) for k in kernels]
    return outs[0] if len(outs) == 1 else L.Concatenate()(outs)

def build_model(kind, n_vocab, kernels=(2, 3, 4, 5), filters=64, emb=64, char_emb=16, char_filters=32, dropout=0.5, wdrop=WDROP):
    """kind: mean | cnn_word | cnn_char | cnn_fusion"""
    w_in = keras.Input((MAXW,), dtype="int32", name="words"); c_in = keras.Input((MAXW, MAXC), dtype="int32", name="chars")
    mask = L.Lambda(lambda w: tf.cast(w > 0, tf.float32)[..., None])(w_in)                 # (B, L, 1): 1 for real words
    feats = []
    if kind in ("mean", "cnn_word", "cnn_fusion"): feats.append(L.Multiply()([L.Embedding(n_vocab, emb)(w_in), mask]))
    if kind in ("cnn_char", "cnn_fusion"):                                                 # char CNN applied to every word
        ce = L.Embedding(len(CHARS) + 1, char_emb)(c_in)                                   # (B, L, C, dc)
        cw = L.TimeDistributed(L.Conv1D(char_filters, 3, padding="same", activation="relu"))(ce)
        cw = L.TimeDistributed(L.GlobalMaxPooling1D())(cw); feats.append(L.Multiply()([cw, mask]))     # (B, L, Fc)
    x = feats[0] if len(feats) == 1 else L.Concatenate()(feats)                            # fusion = concat of word emb and char feature
    if wdrop > 0: x = L.Dropout(wdrop, noise_shape=(None, MAXW, 1))(x)                     # word dropout: zero whole positions (regulariser, same for all models)
    if kind == "mean": h = L.Lambda(lambda a: tf.reduce_sum(a[0], 1) / tf.maximum(tf.reduce_sum(a[1], 1), 1.0))([x, mask])   # masked mean pooling
    else: h = conv_pool(x, kernels, filters)
    out = L.Dense(4)(L.Dropout(dropout)(h)); return keras.Model([w_in, c_in], out, name=kind)

def macro_f1(y, p):
    f = []
    for c in range(4): tp = np.sum((p == c) & (y == c)); fp = np.sum((p == c) & (y != c)); fn = np.sum((p != c) & (y == c)); f.append(2 * tp / max(2 * tp + fp + fn, 1))
    return float(np.mean(f))

def run(D, kind, typo_train=False, kernels=(2, 3, 4, 5), seed=0, epochs=EPOCHS, lr=2e-3, batch=128, wdrop=WDROP):
    keras.utils.set_random_seed(seed); m = build_model(kind, len(D["vocab"]) + 2, kernels, wdrop=wdrop)
    m.compile(keras.optimizers.Adam(lr), keras.losses.SparseCategoricalCrossentropy(from_logits=True), metrics=["accuracy"])
    rng = np.random.default_rng(seed + 7); best, bw, hist, t0 = -1.0, None, [], time.time(); tr, va = D["train"], D["val"]
    for ep in range(epochs):
        cur = add_typos(tr, P_TRAIN_NOISE, rng) if typo_train else tr                      # fresh typos every epoch
        h = m.fit(cur.inputs(), tr.y, epochs=1, batch_size=batch, verbose=0); vl, vacc = m.evaluate(va.inputs(), va.y, batch_size=500, verbose=0)
        hist.append(dict(train_acc=h.history["accuracy"][0], train_loss=h.history["loss"][0], val_acc=float(vacc), val_loss=float(vl)))
        if vacc > best: best, bw, be = vacc, m.get_weights(), ep
    m.set_weights(bw); res = dict(params=m.count_params(), best_epoch=int(be), best_val=float(best), hist=hist, time=time.time() - t0, test={})
    for p in NOISE_LEVELS:
        nz = D["test"] if p == 0 else add_typos(D["test"], p, np.random.default_rng(1000 + int(p * 100)))     # same noisy copies for every model
        pred = m.predict(nz.inputs(), batch_size=500, verbose=0).argmax(1); res["test"][str(p)] = dict(acc=float(np.mean(pred == nz.y)), f1=macro_f1(nz.y, pred), unk=unk_rate(nz))
        if p == 0: res["pred_clean"] = pred.tolist()
    return res, m

# %% [markdown]
# ## Part 1 - baseline vs multi-kernel CNN;  Part 2 - extension and ablation

# %%
def log(key, r): print(f"  {key:28s} params={r['params']:8,d} val={r['best_val']:.3f} " + " ".join(f"p{p}={v['acc']:.3f}" for p, v in r["test"].items()) + f"  ({r['time']:.0f}s)", flush=True)

def run_grid(D, specs, fname, budget=240):
    R = load(fname) if os.path.exists(f"{OUT}/{fname}") else {}; t0 = time.time()
    for key, kw in specs:
        if key in R: continue
        est = 270 if kw["kind"] in ("cnn_char", "cnn_fusion") else 90                       # rough cost (s) so a run is never cut off by the 300 s tool limit
        if time.time() - t0 + est > 290 and R != {} and time.time() - t0 > 5: print("  (time budget reached - rerun to resume)"); break
        r, _ = run(D, **kw); R[key] = r; save(fname, R); log(key, r)
    return R

PART1 = [("mean_pool|clean", dict(kind="mean")), ("cnn_word_k3|clean", dict(kind="cnn_word", kernels=(3,))), ("cnn_word_k2345|clean", dict(kind="cnn_word"))]
PART2 = [(f"{k}|{'typo' if t else 'clean'}", dict(kind=k, typo_train=t)) for k in ("cnn_word", "cnn_char", "cnn_fusion") for t in (False, True)] + [("mean_pool|typo", dict(kind="mean", typo_train=True))]

PART2B = [("cnn_word|clean|seed1", dict(kind="cnn_word", seed=1)), ("cnn_fusion|clean|seed1", dict(kind="cnn_fusion", seed=1)), ("mean_pool|clean|seed1", dict(kind="mean", seed=1))]   # second seed for the key comparison
def part2b(D): run_grid(D, PART2B, "part2b.json")
def part1(D): run_grid(D, PART1, "part1.json")
def part2(D):
    R1 = load("part1.json"); R = run_grid(D, [(k, kw) for k, kw in PART2 if k != "cnn_word|clean"], "part2.json")
    if "cnn_word|clean" not in R: R["cnn_word|clean"] = R1["cnn_word_k2345|clean"]; save("part2.json", R)     # same model as Part 1's multi-kernel CNN

# %% [markdown]
# ## 3. Figures and tables

# %%
def plot_all(D):
    R1, R2 = load("part1.json"), load("part2.json"); R2["mean_pool|clean"] = R1["mean_pool|clean"]; fig, ax = plt.subplots(1, 3, figsize=(16, 4.3))
    for k, r in R1.items(): ax[0].plot([h["val_acc"] for h in r["hist"]], label=k.split("|")[0]); ax[1].plot([h["train_loss"] for h in r["hist"]], label=k.split("|")[0])
    ax[0].set(xlabel="epoch", ylabel="val accuracy", title="Validation accuracy"); ax[0].legend(fontsize=8); ax[1].set(xlabel="epoch", ylabel="train loss", title="Training loss")
    names = list(R1); ax[2].bar(range(len(names)), [R1[n]["test"]["0.0"]["acc"] for n in names], color=["C7", "C1", "C0"]); ax[2].set_ylim(.8, .93)
    ax[2].set_xticks(range(len(names)), [n.split("|")[0] for n in names], rotation=15, fontsize=8); ax[2].set(ylabel="clean test accuracy", title="AG News test accuracy (7,600 articles)")
    for i, n in enumerate(names): ax[2].text(i, R1[n]["test"]["0.0"]["acc"] + .002, f"{R1[n]['test']['0.0']['acc']:.3f}", ha="center", fontsize=8)
    plt.tight_layout(); plt.savefig(f"{OUT}/p1_baseline_vs_cnn.png", dpi=130); plt.close()
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.5)); col = {"cnn_word": "C0", "cnn_char": "C2", "cnn_fusion": "C3", "mean_pool": "C7"}
    for k, r in R2.items():
        kind, tr = k.split("|"); xs = [float(p) for p in r["test"]]; ys = [v["acc"] for v in r["test"].values()]
        ax[0 if tr == "clean" else 1].plot(xs, ys, "o-", color=col[kind], label=kind)
    for a, t in zip(ax[:2], ("trained on clean text", "trained with typo augmentation")): a.set(xlabel="test-time typo rate (per word)", ylabel="test accuracy", title=t, ylim=(.55, .93)); a.legend(fontsize=8)
    ax[2].plot(NOISE_LEVELS, [R2["cnn_word|clean"]["test"][str(p)]["unk"] for p in NOISE_LEVELS], "ko-"); ax[2].set(xlabel="test-time typo rate", ylabel="fraction of tokens unknown to the word vocabulary", title="Why word-only models degrade")
    plt.tight_layout(); plt.savefig(f"{OUT}/p2_typo_robustness.png", dpi=130); plt.close()
    best = max(R2, key=lambda k: R2[k]["test"]["0.0"]["acc"]); pred = np.array(R2[best]["pred_clean"]); y = D["test"].y; cm = np.zeros((4, 4), int)
    for t, p in zip(y, pred): cm[t, p] += 1
    fig, ax = plt.subplots(figsize=(4.8, 4.2)); im = ax.imshow(cm / cm.sum(1, keepdims=True), cmap="Blues"); ax.set_xticks(range(4), CLASSES, rotation=30, fontsize=8); ax.set_yticks(range(4), CLASSES, fontsize=8)
    for i in range(4):
        for j in range(4): ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8, color="w" if cm[i, j] > cm.max() / 2 else "k")
    ax.set(xlabel="predicted", ylabel="true", title=f"Confusion matrix (clean test)\n{best}"); plt.tight_layout(); plt.savefig(f"{OUT}/p3_confusion.png", dpi=130); plt.close()

def tables(D):
    R1, R2 = load("part1.json"), load("part2.json"); R2["mean_pool|clean"] = R1["mean_pool|clean"]; T = ["## Part 1 - baseline vs CNN (20,000 train articles, 7,600 test, 5 epochs, 1 seed)", "| Model | params | val acc | test acc | test macro-F1 |", "|---|---|---|---|---|"]
    for k, r in R1.items(): T.append(f"| {k.split('|')[0]} | {r['params']:,} | {r['best_val']:.3f} | {r['test']['0.0']['acc']:.3f} | {r['test']['0.0']['f1']:.3f} |")
    T += ["", "## Part 2 - extension ablation: test accuracy at different test-time typo rates", "| Model | training | params | clean | 10% | 20% | 30% | avg over noisy |", "|---|---|---|---|---|---|---|---|"]
    for k, r in sorted(R2.items()):
        kind, tr = k.split("|"); a = [r["test"][str(p)]["acc"] for p in NOISE_LEVELS]
        T.append(f"| {kind} | {tr} | {r['params']:,} | " + " | ".join(f"{v:.3f}" for v in a) + f" | {np.mean(a[1:]):.3f} |")
    if os.path.exists(f"{OUT}/part2b.json"):
        B = load("part2b.json"); T += ["", "## Seed check (seed 0 and seed 1, trained on clean text): test accuracy", "| Model | seed | clean | 10% | 20% | 30% |", "|---|---|---|---|---|---|"]
        for name, k0 in (("cnn_word", "cnn_word|clean"), ("cnn_fusion", "cnn_fusion|clean"), ("mean_pool", "mean_pool|clean")):
            for sd, r in ((0, R2.get(k0) or R1.get(k0)), (1, B.get(k0 + "|seed1"))):
                if r: T.append(f"| {name} | {sd} | " + " | ".join(f"{r['test'][str(p)]['acc']:.3f}" for p in NOISE_LEVELS) + " |")
    T += ["", "Fraction of tokens that are unknown to the word vocabulary: " + ", ".join(f"{int(p * 100)}% typos -> {R2['cnn_word|clean']['test'][str(p)]['unk']:.3f}" for p in NOISE_LEVELS)]
    open(f"{OUT}/results_tables.md", "w").write("\n".join(T)); print("\n".join(T))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--parts", nargs="+", type=int, default=[1, 2, 5, 3, 4]); a = ap.parse_args(); D = load_data()
    print(f"train {len(D['train'].y)} val {len(D['val'].y)} test {len(D['test'].y)} vocab {len(D['vocab'])} unk(test)={unk_rate(D['test']):.3f}")
    for p in a.parts:
        t0 = time.time(); print(f"== part {p}"); {1: lambda: part1(D), 2: lambda: part2(D), 3: lambda: plot_all(D), 4: lambda: tables(D), 5: lambda: part2b(D)}[p](); print(f"   ({time.time() - t0:.0f}s)")
