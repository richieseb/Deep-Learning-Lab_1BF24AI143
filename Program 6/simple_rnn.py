# %% [markdown]
# # Program 6 - SimpleRNN vs LSTM vs GRU: memory task, vanishing/exploding gradients, clipping, stacked & bidirectional sentiment models
# TensorFlow/Keras (CPU).   python rnn_gated_lab.py --parts 1 2 3 4 5
#   1: synthetic memory task (recall the first symbol after T steps)     2: gradient flow through time (vanishing / exploding)
#   3: gradient clipping in an exploding-gradient regime                 4: sentiment classifier: stacked / bidirectional / masking
#   5: tables + figures

# %%
import os, re, json, time, argparse
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3"); os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers as L
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT, DATA = "outputs", os.environ.get("MR_DIR", "data")
os.makedirs(OUT, exist_ok=True)
def save(name, obj): json.dump(obj, open(f"{OUT}/{name}", "w"))
def load(name): return json.load(open(f"{OUT}/{name}"))
LAYERS = {"simple": L.SimpleRNN, "lstm": L.LSTM, "gru": L.GRU}

# %% [markdown]
# ## 1. Synthetic memory task
# Sequence of length T over a vocabulary of K "key" symbols and D "distractor" symbols (one-hot).  Position 0 holds a key c in {0..K-1};
# all other positions hold random distractors.  The label is c: the network must carry one symbol across T-1 uninformative steps.
# Chance accuracy = 1/K = 12.5%.  Fresh random data every step (no overfitting possible), Adam 3e-3, global-norm clipping 1.0, hidden size 32.

# %%
K, D = 8, 8
def make_batch(T, n, rng):
    c = rng.integers(0, K, n); X = np.zeros((n, T, K + D), np.float32); X[np.arange(n), 0, c] = 1.0
    X[np.arange(n)[:, None], np.arange(1, T)[None, :], K + rng.integers(0, D, (n, T - 1))] = 1.0
    return X, c

def gate_bias_init(kind, hidden, value):
    """bias initializer that sets the memory gate: LSTM forget-gate bias / GRU update-gate bias (Keras GRU keeps h_(t-1) with weight z) to `value`"""
    def init(shape, dtype=None):
        b = np.zeros(shape, np.float32)
        if kind == "lstm": b[hidden:2 * hidden] = value                    # Keras LSTM bias layout: [input, forget, cell, output]
        else: b[0, :hidden] = value                                        # Keras GRU (reset_after) bias layout: [2, 3*hidden], first block = update gate
        return tf.constant(b, dtype or "float32")
    return init

def build_rnn(kind, hidden, T, activation=None, rec_gain=None, layers_out=1, seq=False, gate_bias=None):
    rec = keras.initializers.Orthogonal(gain=rec_gain) if rec_gain else "orthogonal"; kw = dict(recurrent_initializer=rec)
    if activation: kw["activation"] = activation
    if gate_bias is not None and kind != "simple":
        kw["bias_initializer"] = gate_bias_init(kind, hidden, gate_bias)
        if kind == "lstm": kw["unit_forget_bias"] = False
    inp = keras.Input((T, K + D)); layer = LAYERS[kind](hidden, return_sequences=seq, **kw); h = layer(inp)
    return inp, layer, h

def memory_model(kind, hidden, T, **kw):
    inp, layer, h = build_rnn(kind, hidden, T, **kw); return keras.Model(inp, L.Dense(K)(h))

def make_step(model, opt, clip="norm", clip_value=1.0):
    @tf.function
    def step(x, y):
        with tf.GradientTape() as tape:
            loss = tf.reduce_mean(keras.losses.sparse_categorical_crossentropy(y, model(x, training=True), from_logits=True))
        g = tape.gradient(loss, model.trainable_variables); gn = tf.linalg.global_norm(g)
        if clip == "norm": g, _ = tf.clip_by_global_norm(g, clip_value)
        elif clip == "value": g = [tf.clip_by_value(t, -clip_value, clip_value) for t in g]
        opt.apply_gradients(zip(g, model.trainable_variables)); return loss, gn
    return step

def train_memory(kind, hidden, T, steps=600, batch=64, lr=3e-3, seed=0, clip="norm", clip_value=1.0, opt_name="adam", eval_every=50, **kw):
    keras.utils.set_random_seed(seed); rng = np.random.default_rng(seed); model = memory_model(kind, hidden, T, **kw)
    opt = keras.optimizers.Adam(lr) if opt_name == "adam" else keras.optimizers.SGD(lr, momentum=0.9); step = make_step(model, opt, clip, clip_value)
    Xv, yv = make_batch(T, 1000, np.random.default_rng(999)); H = dict(loss=[], gnorm=[], acc_steps=[], acc=[]); t0 = time.time(); solved_at = None
    for s in range(1, steps + 1):
        x, y = make_batch(T, batch, rng); l, g = step(x, y); H["loss"].append(float(l)); H["gnorm"].append(float(g))
        if s % eval_every == 0:
            acc = float((model.predict(Xv, batch_size=500, verbose=0).argmax(1) == yv).mean()); H["acc_steps"].append(s); H["acc"].append(acc)
            if acc >= 0.99 and solved_at is None: solved_at = s
            if acc >= 0.99 and len(H["acc"]) >= 2 and H["acc"][-2] >= 0.99: break                              # solved: stop early
    H.update(final_acc=H["acc"][-1], solved_at=solved_at, params=model.count_params(), time=time.time() - t0, steps_run=s, diverged=bool(not np.isfinite(H["loss"][-1])))
    return H

MEM_T = [10, 20, 40, 80, 160, 320]
MEM_MODELS = {"simple32": ("simple", 32, {}), "lstm32": ("lstm", 32, {}), "gru32": ("gru", 32, {}), "lstm32_gate5": ("lstm", 32, dict(gate_bias=5.0)),
              "gru32_gate5": ("gru", 32, dict(gate_bias=5.0)), "simple128": ("simple", 128, {})}      # gate5: forget/update-gate bias initialised to 5 instead of Keras' 1 (LSTM) / 0 (GRU)

def part1(steps=1000, seeds=(0, 1, 2), budget=235):
    R = load("part1.json") if os.path.exists(f"{OUT}/part1.json") else {}; t0 = time.time()
    for T in MEM_T:
        for name, (kind, hid, extra) in MEM_MODELS.items():
            for sd in seeds:
                key = f"{name}|T{T}|seed{sd}"
                if key in R: continue
                if time.time() - t0 > budget: print("  (time budget reached - rerun to resume)"); save("part1.json", R); return
                R[key] = train_memory(kind, hid, T, steps, seed=sd, **extra); save("part1.json", R)
            a = [R[f"{name}|T{T}|seed{sd}"] for sd in seeds]
            print(f"  T={T:3d} {name:10s} params={a[0]['params']:6,d} acc={[round(x['final_acc'], 3) for x in a]} solved_at={[x['solved_at'] for x in a]} time={np.mean([x['time'] for x in a]):.0f}s", flush=True)

# %% [markdown]
# ## 2. Gradient flow through time (BPTT), untrained networks
# ||dL / dh_t|| for every time step t (L = loss at the last step), averaged over seeds and normalised by the last step.

# %%
def gradient_flow(kind, T=60, hidden=32, activation=None, rec_gain=None, gate_bias=None, seeds=range(5), n=64):
    """||dL/dx_t|| for every input position t (L = loss at the last step): how much learning signal reaches an input that is T-t steps in the past"""
    out = []
    for sd in seeds:
        keras.utils.set_random_seed(sd); inp, layer, h = build_rnn(kind, hidden, T, activation, rec_gain, gate_bias=gate_bias); model = keras.Model(inp, L.Dense(K)(h))
        x, y = make_batch(T, n, np.random.default_rng(sd)); xt = tf.constant(x)
        with tf.GradientTape() as tape:
            tape.watch(xt); loss = tf.reduce_mean(keras.losses.sparse_categorical_crossentropy(y, model(xt), from_logits=True))
        out.append(np.linalg.norm(tape.gradient(loss, xt).numpy(), axis=2).mean(0))
    m = np.mean(out, 0); return (m / m[-1]).tolist()

FLOW = {"SimpleRNN tanh, orthogonal": dict(kind="simple"), "SimpleRNN tanh, recurrent gain 0.5": dict(kind="simple", rec_gain=0.5),
        "SimpleRNN ReLU, gain 1.0": dict(kind="simple", activation="relu", rec_gain=1.0), "SimpleRNN ReLU, gain 2.0": dict(kind="simple", activation="relu", rec_gain=2.0),
        "LSTM (forget bias 1, Keras default)": dict(kind="lstm"), "LSTM (forget bias 5)": dict(kind="lstm", gate_bias=5.0),
        "GRU (Keras default)": dict(kind="gru"), "GRU (update-gate bias 5)": dict(kind="gru", gate_bias=5.0)}

def part2():
    R = {name: gradient_flow(**kw) for name, kw in FLOW.items()}; save("part2.json", R)
    for name, v in R.items(): print(f"  {name:38s} gradient at lag 10: {v[-11]:.2e}, lag 30: {v[-31]:.2e}, lag 59: {v[0]:.2e}")

# %% [markdown]
# ## 3. Exploding gradients and clipping
# ReLU SimpleRNN with recurrent gain 1.3 on the memory task (T = 40), SGD with momentum.  Compare no clipping, global-norm clipping (1.0) and value clipping (0.5);
# the LSTM is shown as a control.  5 seeds each.

# %%
CLIP_RUNS = {"tanh SimpleRNN, no clipping": dict(kind="simple", clip=None), "tanh SimpleRNN, clip norm 1.0": dict(kind="simple", clip="norm", clip_value=1.0),
             "tanh SimpleRNN, clip value 0.5": dict(kind="simple", clip="value", clip_value=0.5),
             "ReLU SimpleRNN (gain 1.4), no clipping": dict(kind="simple", clip=None, activation="relu", rec_gain=1.4),
             "ReLU SimpleRNN (gain 1.4), clip norm 1.0": dict(kind="simple", clip="norm", clip_value=1.0, activation="relu", rec_gain=1.4),
             "LSTM (forget bias 5), no clipping": dict(kind="lstm", clip=None, gate_bias=5.0)}

def part3(steps=600, seeds=range(5), budget=250):
    R = load("part3.json") if os.path.exists(f"{OUT}/part3.json") else {}; t0 = time.time()
    for name, kw in CLIP_RUNS.items():
        for sd in seeds:
            key = f"{name}|seed{sd}"
            if key in R: continue
            if time.time() - t0 > budget: print("  (time budget reached - rerun to resume)"); save("part3.json", R); return
            R[key] = train_memory(hidden=32, T=40, steps=steps, lr=0.05, seed=sd, opt_name="sgd", eval_every=50, **kw); save("part3.json", R)
        a = [R[f"{name}|seed{sd}"] for sd in seeds]
        print(f"  {name:42s} diverged {sum(x['diverged'] for x in a)}/{len(a)}  final acc {np.mean([x['final_acc'] for x in a]):.3f}  median grad norm {np.nanmedian([np.nanmedian(np.where(np.isfinite(x['gnorm']), x['gnorm'], np.nan)) for x in a]):.2f}  max grad norm {max(np.nanmax(np.where(np.isfinite(x['gnorm']), x['gnorm'], np.nan)) for x in a):.2e}", flush=True)

# %% [markdown]
# ## 4. Sentiment classification (Rotten Tomatoes movie-review sentences, 5,331 positive / 5,331 negative)
# Embedding(64, trained from scratch) -> recurrent block -> dropout -> Dense(1).  Padding positions are masked with `mask_zero=True`
# (Keras propagates the mask through stacked and bidirectional layers).  80% / 10% / 10% random split, max 40 tokens, vocabulary of words seen at least twice.

# %%
MAXLEN, EMB, HID = 40, 64, 64

def load_mr(seed=0):
    rd = lambda f: [re.findall(r"[a-z0-9']+", l.lower()) for l in open(f"{DATA}/{f}", encoding="latin-1").read().splitlines()]
    toks = rd("rt-polarity.pos") + rd("rt-polarity.neg"); y = np.array([1] * 5331 + [0] * 5331); perm = np.random.default_rng(seed).permutation(len(y)); toks, y = [toks[i] for i in perm], y[perm]
    ntr, nva = int(.8 * len(y)), int(.1 * len(y)); from collections import Counter
    cnt = Counter(w for t in toks[:ntr] for w in t); vocab = {w: i + 2 for i, (w, c) in enumerate(cnt.most_common()) if c >= 2}                # 0 pad, 1 unk
    def enc(ts, pad="post"):
        X = np.zeros((len(ts), MAXLEN), np.int32)
        for i, t in enumerate(ts):
            ids = [vocab.get(w, 1) for w in t][:MAXLEN]
            if pad == "post": X[i, :len(ids)] = ids
            else: X[i, MAXLEN - len(ids):] = ids
        return X
    sp = lambda pad: dict(train=(enc(toks[:ntr], pad), y[:ntr]), val=(enc(toks[ntr:ntr + nva], pad), y[ntr:ntr + nva]), test=(enc(toks[ntr + nva:], pad), y[ntr + nva:]))
    return dict(post=sp("post"), pre=sp("pre"), n_vocab=len(vocab) + 2, lens=np.array([min(len(t), MAXLEN) for t in toks]))

def sentiment_model(kind, n_vocab, n_layers=1, bidir=False, mask=True, hidden=HID):
    """mask=True: the padding mask (token id 0) is passed EXPLICITLY to every recurrent layer, so padded steps are skipped in all layers of a stacked /
    bidirectional model (Keras' automatic mask propagation did not reach the 2nd layer of stacked models - verified by the padding-invariance test in part 4b)."""
    inp = keras.Input((MAXLEN,), dtype="int32"); x = L.Embedding(n_vocab, EMB)(inp); m = L.Lambda(lambda ids: tf.not_equal(ids, 0), output_shape=(MAXLEN,))(inp) if mask else None
    for i in range(n_layers):
        last = i == n_layers - 1; layer = LAYERS[kind](hidden, return_sequences=not last); layer = L.Bidirectional(layer) if bidir else layer
        x = layer(x, mask=m) if mask else layer(x)
    return keras.Model(inp, L.Dense(1)(L.Dropout(0.4)(x)))

def padding_invariance(D, kind_name, mask=True, seed=0):
    """max |logit(sentence padded to 40) - logit(same sentence padded to 70)| for a random-weight model (output layer amplified); 0 = padding has no effect"""
    global MAXLEN
    ids = D["post"]["train"][0][0][0]; ids = ids[ids > 0][:12]; outs = []; old = MAXLEN
    try:
        MAXLEN = 40; ma = sentiment_model(n_vocab=D["n_vocab"], mask=mask, **SENT[kind_name]); MAXLEN = 70; mb = sentiment_model(n_vocab=D["n_vocab"], mask=mask, **SENT[kind_name])
    finally: MAXLEN = old
    w = ma.get_weights(); w[-2] = w[-2] * 300; ma.set_weights(w); mb.set_weights(w)
    for model, n in ((ma, 40), (mb, 70)): x = np.zeros((1, n), np.int32); x[0, :len(ids)] = ids; outs.append(float(model.predict(x, verbose=0)[0, 0]))
    return abs(outs[0] - outs[1])

SENT = {"SimpleRNN": dict(kind="simple"), "LSTM": dict(kind="lstm"), "GRU": dict(kind="gru"), "BiLSTM": dict(kind="lstm", bidir=True), "BiGRU": dict(kind="gru", bidir=True),
        "Stacked LSTM (2)": dict(kind="lstm", n_layers=2), "Stacked GRU (2)": dict(kind="gru", n_layers=2), "Stacked BiLSTM (2)": dict(kind="lstm", n_layers=2, bidir=True)}
MASK_ABL = {f"{m}|{b}|mask={k}|pad={p}": dict(kind="lstm", bidir=(b == "BiLSTM"), mask=k) for m in ("x",) for b in ("LSTM", "BiLSTM") for k in (True, False) for p in ("post", "pre")}

def run_sentiment(D, spec, pad="post", epochs=6, seed=0, lr=2e-3, batch=64):
    keras.utils.set_random_seed(seed); m = sentiment_model(n_vocab=D["n_vocab"], **spec); data = D[pad]
    m.compile(keras.optimizers.Adam(lr, clipnorm=5.0), keras.losses.BinaryCrossentropy(from_logits=True), metrics=["accuracy"]); best, bw, hist, t0 = -1.0, None, [], time.time()
    for ep in range(epochs):
        h = m.fit(*data["train"], epochs=1, batch_size=batch, verbose=0); vl, va = m.evaluate(*data["val"], batch_size=256, verbose=0)
        hist.append(dict(train_acc=h.history["accuracy"][0], train_loss=h.history["loss"][0], val_acc=float(va), val_loss=float(vl)))
        if va > best: best, bw, be = va, m.get_weights(), ep
    total = time.time() - t0; m.set_weights(bw); te = float(m.evaluate(*data["test"], batch_size=256, verbose=0)[1])
    return dict(params=m.count_params(), best_val=float(best), best_epoch=int(be), test_acc=te, time_total=total, time_per_epoch=total / epochs, hist=hist)

def part4(budget=240, seeds=(0, 1)):
    D = load_mr(); R = load("part4.json") if os.path.exists(f"{OUT}/part4.json") else {}; t0 = time.time()
    for name, spec in SENT.items():
        for sd in seeds:
            key = f"{name}|seed{sd}"
            if key in R: continue
            if time.time() - t0 > budget: print("  (time budget reached - rerun to resume)"); save("part4.json", R); return
            R[key] = run_sentiment(D, spec, seed=sd); save("part4.json", R)
        a = [R[f"{name}|seed{sd}"] for sd in seeds]
        print(f"  {name:20s} params={a[0]['params']:8,d} test={np.mean([x['test_acc'] for x in a]):.3f} ± {np.std([x['test_acc'] for x in a]):.3f} s/epoch={np.mean([x['time_per_epoch'] for x in a]):.1f}", flush=True)

def part4b(budget=240):
    D = load_mr(); R = load("part4b.json") if os.path.exists(f"{OUT}/part4b.json") else {}; t0 = time.time()
    if "padding_invariance" not in R:
        R["padding_invariance"] = {f"{n}|mask={mk}": padding_invariance(D, n, mk) for n in ("LSTM", "BiLSTM", "Stacked LSTM (2)", "Stacked BiLSTM (2)", "Stacked GRU (2)") for mk in (True, False)}; save("part4b.json", R)
        for k, v in R["padding_invariance"].items(): print(f"  padding invariance {k:34s} max logit change {v:.1e}")
    for name, spec in {f"{b}|mask={k}|pad={p}": dict(kind="lstm", bidir=(b == "BiLSTM"), mask=k) for b in ("LSTM", "BiLSTM") for k in (True, False) for p in ("post", "pre")}.items():
        if name in R: continue
        if time.time() - t0 > budget: print("  (time budget reached - rerun to resume)"); break
        pad = name.split("pad=")[1]; R[name] = run_sentiment(D, spec, pad=pad, seed=0); save("part4b.json", R)
        print(f"  {name:28s} val={R[name]['best_val']:.3f} test={R[name]['test_acc']:.3f}", flush=True)

# %% [markdown]
# ## 5. Figures and tables

# %%
def part5():
    R1 = load("part1.json"); R2 = load("part2.json"); fig, ax = plt.subplots(1, 3, figsize=(17, 4.5)); col = {"simple32": "C3", "lstm32": "C0", "gru32": "C2", "simple128": "C1", "lstm32_gate5": "C9", "gru32_gate5": "C8"}
    for name in MEM_MODELS:
        ys = [np.mean([R1[f"{name}|T{T}|seed{s}"]["final_acc"] for s in (0, 1, 2) if f"{name}|T{T}|seed{s}" in R1]) for T in MEM_T if f"{name}|T{T}|seed0" in R1]
        ax[0].plot(MEM_T[:len(ys)], ys, "o-", color=col[name], label=f"{name} ({R1[f'{name}|T10|seed0']['params']:,} params)")
    ax[0].axhline(1 / K, color="gray", ls=":", label="chance"); ax[0].set_xscale("log"); ax[0].set_xticks(MEM_T, MEM_T); ax[0].set(xlabel="delay T (sequence length)", ylabel="accuracy", title="Memory task: recall the first symbol (accuracy after training)"); ax[0].legend(fontsize=7)
    for name in ("simple32", "lstm32", "lstm32_gate5", "gru32_gate5"):
        for T, ls in ((40, "-"), (160, "--")):
            k = f"{name}|T{T}|seed0"
            if k in R1: ax[1].plot(R1[k]["acc_steps"], R1[k]["acc"], ls, color=col[name], label=f"{name} T={T}")
    ax[1].set(xlabel="training step", ylabel="accuracy", title="Learning curves"); ax[1].legend(fontsize=7)
    for name, v in R2.items(): ax[2].semilogy(np.arange(-len(v) + 1, 1), v, label=name)
    ax[2].set(xlabel="time step relative to the end (0 = last)", ylabel="||dL/dx_t|| / ||dL/dx_T||", title="Gradient reaching the input at each step (untrained, T=60)"); ax[2].legend(fontsize=6)
    plt.tight_layout(); plt.savefig(f"{OUT}/p1_memory_and_gradients.png", dpi=130); plt.close()
    if os.path.exists(f"{OUT}/part3.json"):
        R3 = load("part3.json"); fig, ax = plt.subplots(1, 3, figsize=(17, 4.5)); names = list(CLIP_RUNS)
        for name, c in zip(names, ("C3", "C0", "C2", "C1", "C4", "C7")):
            runs = [v for k, v in R3.items() if k.startswith(name + "|")]
            for i, r in enumerate(runs): ax[0].semilogy(np.maximum(r["gnorm"], 1e-3), color=c, alpha=.5, label=name if i == 0 else None); ax[1].plot(np.clip(r["loss"], 0, 10), color=c, alpha=.5)
            if runs: ax[2].bar(names.index(name), np.mean([r["final_acc"] for r in runs]), yerr=np.std([r["final_acc"] for r in runs]), color=c)
        ax[0].set(xlabel="training step", ylabel="gradient norm before clipping", title="Gradient norm"); ax[0].legend(fontsize=7); ax[1].set(xlabel="training step", ylabel="loss (clipped at 10 for display)", title="Training loss, 5 seeds")
        ax[2].set_xticks(range(len(names)), [n.replace(", ", "\n") for n in names], fontsize=7); ax[2].set(ylabel="final accuracy", title="Final accuracy (T=40, SGD lr 0.05)"); ax[2].axhline(1 / K, color="gray", ls=":")
        plt.tight_layout(); plt.savefig(f"{OUT}/p2_clipping.png", dpi=130); plt.close()
    R4 = load("part4.json"); names = list(SENT); fig, ax = plt.subplots(1, 3, figsize=(17, 4.5))
    g = lambda n, k: [R4[f"{n}|seed{s}"][k] for s in (0, 1) if f"{n}|seed{s}" in R4]
    ax[0].bar(range(len(names)), [np.mean(g(n, "test_acc")) for n in names], yerr=[np.std(g(n, "test_acc")) for n in names], color="C0"); ax[0].set_ylim(.68, .8)
    ax[1].scatter([np.mean(g(n, "params")) / 1e3 for n in names], [np.mean(g(n, "test_acc")) for n in names]); ax[2].scatter([np.mean(g(n, "time_per_epoch")) for n in names], [np.mean(g(n, "test_acc")) for n in names])
    for n in names:
        ax[1].annotate(n, (np.mean(g(n, "params")) / 1e3, np.mean(g(n, "test_acc"))), fontsize=6, xytext=(3, 3), textcoords="offset points"); ax[2].annotate(n, (np.mean(g(n, "time_per_epoch")), np.mean(g(n, "test_acc"))), fontsize=6, xytext=(3, 3), textcoords="offset points")
    ax[0].set_xticks(range(len(names)), names, rotation=40, ha="right", fontsize=7); ax[0].set(ylabel="test accuracy", title="Sentiment: test accuracy (mean ± std, 2 seeds)")
    ax[1].set(xlabel="parameters (thousands)", ylabel="test accuracy", title="Accuracy vs size"); ax[2].set(xlabel="training time per epoch (s)", ylabel="test accuracy", title="Accuracy vs training time")
    plt.tight_layout(); plt.savefig(f"{OUT}/p3_sentiment_comparison.png", dpi=130); plt.close(); tables()

def tables():
    R1, R2 = load("part1.json"), load("part2.json"); T = ["## Part 1 - memory task: final accuracy (hidden 32 unless stated; mean of 3 seeds; up to 1000 steps; chance = 0.125)", "| Model | params | " + " | ".join(f"T={t}" for t in MEM_T) + " | longest T solved (99%) by all 3 seeds: mean steps |", "|---|---|" + "---|" * (len(MEM_T) + 1)]
    for name in MEM_MODELS:
        row, longest = [], None
        for t in MEM_T:
            a = [R1[f"{name}|T{t}|seed{s}"] for s in (0, 1, 2) if f"{name}|T{t}|seed{s}" in R1]
            if a: row.append(f"{np.mean([x['final_acc'] for x in a]):.3f}")
            if a and all(x["solved_at"] for x in a): longest = (t, int(np.mean([x["solved_at"] for x in a])))
        T.append(f"| {name} | {R1[f'{name}|T10|seed0']['params']:,} | " + " | ".join(row) + f" | {f'T={longest[0]}: {longest[1]}' if longest else 'never'} |")
    T += ["", "## Part 2 - gradient reaching the input at lag 10 / 30 / 59, relative to the last step (untrained, T=60)", "| Network | lag 10 | lag 30 | lag 59 |", "|---|---|---|---|"]
    for k, v in R2.items(): T.append(f"| {k} | {v[-11]:.2e} | {v[-31]:.2e} | {v[0]:.2e} |")
    if os.path.exists(f"{OUT}/part3.json"):
        R3 = load("part3.json"); T += ["", "## Part 3 - exploding gradients and clipping (T=40, SGD momentum lr 0.05, 600 steps, 5 seeds)", "| Run | diverged (NaN/inf loss) | final accuracy | median grad norm | max grad norm |", "|---|---|---|---|---|"]
        for name in CLIP_RUNS:
            a = [v for k, v in R3.items() if k.startswith(name + "|")]
            if a: T.append(f"| {name} | {sum(x['diverged'] for x in a)}/{len(a)} | {np.mean([x['final_acc'] for x in a]):.3f} ± {np.std([x['final_acc'] for x in a]):.3f} | {np.nanmedian([np.nanmedian(np.where(np.isfinite(x['gnorm']), x['gnorm'], np.nan)) for x in a]):.2f} | {max(np.nanmax(np.where(np.isfinite(x['gnorm']), x['gnorm'], np.nan)) for x in a):.2e} |")
    R4 = load("part4.json"); T += ["", "## Part 4 - sentiment classification (test accuracy, mean ± std over 2 seeds; 6 epochs; best-validation checkpoint)", "| Model | params | val acc | test acc | s / epoch | best epoch |", "|---|---|---|---|---|---|"]
    for n in SENT:
        a = [R4[f"{n}|seed{s}"] for s in (0, 1) if f"{n}|seed{s}" in R4]
        if a: T.append(f"| {n} | {a[0]['params']:,} | {np.mean([x['best_val'] for x in a]):.3f} | {np.mean([x['test_acc'] for x in a]):.3f} ± {np.std([x['test_acc'] for x in a]):.3f} | {np.mean([x['time_per_epoch'] for x in a]):.1f} | {np.mean([x['best_epoch'] + 1 for x in a]):.1f} |")
    if os.path.exists(f"{OUT}/part4b.json"):
        B = load("part4b.json"); T += ["", "## Part 4b - masking and padding side (seed 0)", "| Model | masking | padding | val acc | test acc |", "|---|---|---|---|---|"]
        for k, v in B.items():
            if k == "padding_invariance": continue
            m, mk, pd = k.split("|"); T.append(f"| {m} | {mk.split('=')[1]} | {pd.split('=')[1]} | {v['best_val']:.3f} | {v['test_acc']:.3f} |")
        if "padding_invariance" in B:
            T += ["", "Padding invariance of random-weight models (max change of the logit when the same sentence is padded to 40 vs 70 tokens; 0 = padding has no effect):", "| Model | masking on | masking off |", "|---|---|---|"]
            for n in ("LSTM", "BiLSTM", "Stacked LSTM (2)", "Stacked GRU (2)", "Stacked BiLSTM (2)"): T.append(f"| {n} | {B['padding_invariance'][n + '|mask=True']:.1e} | {B['padding_invariance'][n + '|mask=False']:.1e} |")
    open(f"{OUT}/results_tables.md", "w").write("\n".join(T)); print("\n".join(T))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--parts", nargs="+", default=["1", "2", "3", "4", "4b", "5"]); a = ap.parse_args()
    for p in a.parts:
        t0 = time.time(); print(f"== part {p}"); {"1": part1, "2": part2, "3": part3, "4": part4, "4b": part4b, "5": part5}[p](); print(f"   ({time.time() - t0:.0f}s)")
