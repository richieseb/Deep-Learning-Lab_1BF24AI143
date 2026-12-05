# %% [markdown]
# # Program 3 - Residual CNNs, batch norm, augmentation, transfer learning and Grad-CAM (CIFAR-10 subset)
# TensorFlow/Keras (CPU).  Run parts independently, results are cached in outputs/:
#   python program3_lab.py --parts 1 2 3 4 5
#     1: plain vs residual CNN (+/- batch norm)       2: augmentation, BN robustness
#     3: pretrained MobileNetV2: frozen vs partial fine-tuning
#     4: feature maps and Grad-CAM                    5: tables

# %%
import os, sys, json, time, argparse
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3"); os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers as L
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT, CACHE, WEIGHTS = "outputs", ".cache", os.environ.get("MNV2_WEIGHTS", "weights/mnv2_035_96.h5")
os.makedirs(OUT, exist_ok=True); os.makedirs(CACHE, exist_ok=True)
CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
SEEDS = [0]                       # single seed: CPU budget (see README limitations)
N_SMALL = 5000                    # training images used for the from-scratch nets (parts 1-2)

# %% [markdown]
# ## 0. Data - the same class-balanced CIFAR-10 subset as Program 2 (10,000 train / 1,000 val / 2,000 test)
# `.cache/cifar_subset.npz` is written by Program 2's `cnn_lab.load_data()`; copy it here (or see README).

# %%
def load_data():
    z = np.load(f"{CACHE}/cifar_subset.npz")
    rng = np.random.default_rng(0); perm = rng.permutation(len(z["ytr"]))          # arrays are class-sorted -> shuffle
    Xtr, ytr = z["Xtr"][perm], z["ytr"][perm]
    return dict(Xtr=Xtr, ytr=ytr, Xva=z["Xva"], yva=z["yva"], Xte=z["Xte"], yte=z["yte"])      # uint8 NHWC

def normalise(X, mean, std): return ((X / 255.0 - mean) / std).astype("float32")

def stats(X): return X.reshape(-1, 3).mean(0) / 255, X.reshape(-1, 3).std(0) / 255

def save(name, obj): json.dump(obj, open(f"{OUT}/{name}", "w"))
def load(name): return json.load(open(f"{OUT}/{name}"))

# %% [markdown]
# ## 1. Plain vs residual CNN (+/- batch norm)
# Same widths (8-16-32), same number of 3x3 conv layers, same everything except the skip connections.
# depth = 6n + 2 layers (n blocks per stage, 2 convs per block): n=1 -> 8 layers, n=3 -> 20 layers.
#   plain block   : conv-[BN]-ReLU-conv-[BN]-ReLU
#   residual block: relu( conv-[BN]-ReLU-conv-[BN]  +  shortcut(x) )   shortcut = identity, or 1x1 conv (stride) when the shape changes

# %%
def conv(x, f, k=3, s=1, bn=True, act=True, name=None):
    x = L.Conv2D(f, k, strides=s, padding="same", use_bias=not bn, kernel_initializer="he_normal", name=name)(x)
    if bn: x = L.BatchNormalization(momentum=0.9)(x)      # 0.9 (not 0.99): short runs need fast-moving running statistics
    return L.ReLU()(x) if act else x

def block(x, f, stride, residual, bn):
    y = conv(x, f, 3, stride, bn); y = conv(y, f, 3, 1, bn, act=not residual)
    if not residual: return y
    sc = x if (stride == 1 and x.shape[-1] == f) else conv(x, f, 1, stride, bn, act=False)
    return L.ReLU()(L.Add()([y, sc]))

def build_net(n=1, residual=True, bn=True, widths=(8, 16, 32), aug=False, name=None):
    inp = keras.Input((32, 32, 3)); x = inp
    if aug:                                           # active only while training
        x = L.RandomFlip("horizontal")(x); x = L.RandomTranslation(0.0625, 0.0625, fill_mode="reflect")(x)   # +/-2 px
    x = conv(x, widths[0], 3, 1, bn)
    for si, f in enumerate(widths):
        for bi in range(n): x = block(x, f, 2 if (bi == 0 and si > 0) else 1, residual, bn)
    last_conv = x
    x = L.GlobalAveragePooling2D()(x); out = L.Dense(10)(x)
    m = keras.Model(inp, out, name=name or f"{'res' if residual else 'plain'}{6 * n + 2}{'_bn' if bn else ''}")
    return m

def fit(model, data, epochs=15, lr=2e-3, batch=64, seed=0, opt="adam", verbose=0):
    keras.utils.set_random_seed(seed)
    o = keras.optimizers.Adam(lr) if opt == "adam" else keras.optimizers.SGD(lr, momentum=0.9)
    model.compile(o, keras.losses.SparseCategoricalCrossentropy(from_logits=True), metrics=["accuracy"])
    t0 = time.time()
    h = model.fit(data["Xtr"], data["ytr"], validation_data=(data["Xva"], data["yva"]), epochs=epochs, batch_size=batch, shuffle=True, verbose=verbose)
    H = {k: [float(v) for v in vs] for k, vs in h.history.items()}; H["time"] = time.time() - t0
    H["test_loss"], H["test_acc"] = [float(v) for v in model.evaluate(data["Xte"], data["yte"], batch_size=500, verbose=0)]
    if not np.isfinite(H["loss"][-1]): H["diverged"] = True
    return H

def prep_small(d):
    mean, std = stats(d["Xtr"]); f = lambda X: normalise(X, mean, std)
    return dict(Xtr=f(d["Xtr"][:N_SMALL]), ytr=d["ytr"][:N_SMALL], Xva=f(d["Xva"]), yva=d["yva"], Xte=f(d["Xte"]), yte=d["yte"], mean=mean.tolist(), std=std.tolist())

def first_layer_grad_norm(model, data, n=256):
    """||dL/dW|| of the first conv vs the last conv at init: a vanishing-gradient indicator."""
    convs = [l for l in model.layers if isinstance(l, L.Conv2D)]
    with tf.GradientTape() as tape:
        loss = keras.losses.sparse_categorical_crossentropy(data["ytr"][:n], model(data["Xtr"][:n], training=True), from_logits=True)
        loss = tf.reduce_mean(loss)
    g = tape.gradient(loss, [convs[0].kernel, convs[-1].kernel]); return [float(tf.norm(x)) for x in g]

def part1(data, epochs=8):
    R = load("part1.json") if os.path.exists(f"{OUT}/part1.json") else {}
    for n in (1, 3):
        for residual in (False, True):
            for bn in (False, True):
                key = f"{'res' if residual else 'plain'}{6 * n + 2}|{'bn' if bn else 'nobn'}"
                if key in R: continue
                runs = []
                for sd in SEEDS:
                    keras.utils.set_random_seed(sd); m = build_net(n, residual, bn); gn = first_layer_grad_norm(m, data)
                    H = fit(m, data, epochs, 2e-3, seed=sd); H["grad_first"], H["grad_last"] = gn; H["params"] = m.count_params(); runs.append(H)
                R[key] = dict(params=runs[0]["params"], time=float(np.mean([r["time"] for r in runs])),
                              train_acc=np.mean([r["accuracy"] for r in runs], 0).tolist(), val_acc=np.mean([r["val_accuracy"] for r in runs], 0).tolist(),
                              train_loss=np.mean([r["loss"] for r in runs], 0).tolist(), val_loss=np.mean([r["val_loss"] for r in runs], 0).tolist(),
                              test_acc=[r["test_acc"] for r in runs], grad_ratio=[r["grad_first"] / (r["grad_last"] + 1e-12) for r in runs],
                              best_val=[max(r["val_accuracy"]) for r in runs])
                print(f"  {key:16s} params={R[key]['params']:6d} train={R[key]['train_acc'][-1]:.3f} val_best={np.mean(R[key]['best_val']):.3f} test={np.mean(R[key]['test_acc']):.3f} "
                      f"grad_first/last={np.mean(R[key]['grad_ratio']):.3f} {R[key]['time']:.0f}s", flush=True)
                save("part1.json", R)

def plot_part1():
    R = load("part1.json"); fig, ax = plt.subplots(2, 2, figsize=(13, 8))
    for j, d in enumerate((8, 20)):
        for kind, ls in (("plain", "--"), ("res", "-")):
            for bn, c in (("nobn", "C3"), ("bn", "C0")):
                k = f"{kind}{d}|{bn}"
                if k in R:
                    ax[0, j].plot(R[k]["train_loss"], ls=ls, color=c, label=f"{kind} {'+BN' if bn == 'bn' else ''}"); ax[1, j].plot(R[k]["val_acc"], ls=ls, color=c)
        ax[0, j].set(title=f"{d}-layer nets: train loss", xlabel="epoch", yscale="log"); ax[1, j].set(title=f"{d}-layer nets: validation accuracy", xlabel="epoch")
    ax[0, 0].legend(fontsize=8); plt.tight_layout(); plt.savefig(f"{OUT}/p1_plain_vs_residual.png", dpi=130); plt.close()

# %% [markdown]
# ## 2. Data augmentation and batch-norm robustness

# %%
def part2(data, epochs=16):
    R = load("part2.json") if os.path.exists(f"{OUT}/part2.json") else {}
    for aug in (False, True):                                     # augmentation: ResNet-8 + BN, 30 epochs
        key = f"aug|{aug}"
        if key in R: continue
        runs = []
        for sd in SEEDS:
            keras.utils.set_random_seed(sd); m = build_net(1, True, True, aug=aug); runs.append(fit(m, data, epochs, 2e-3, seed=sd))
        R[key] = dict(train_acc=np.mean([r["accuracy"] for r in runs], 0).tolist(), val_acc=np.mean([r["val_accuracy"] for r in runs], 0).tolist(),
                      train_loss=np.mean([r["loss"] for r in runs], 0).tolist(), val_loss=np.mean([r["val_loss"] for r in runs], 0).tolist(),
                      test_acc=[r["test_acc"] for r in runs], best_val=[max(r["val_accuracy"]) for r in runs])
        print(f"  augmentation={aug!s:5s} train={R[key]['train_acc'][-1]:.3f} val_best={np.mean(R[key]['best_val']):.3f} test={np.mean(R[key]['test_acc']):.3f}", flush=True)
        save("part2.json", R)
    for bn in (False, True):                                      # BN robustness: ResNet-8, Adam at larger learning rates
        for lr in (2e-3, 1e-2, 3e-2):
            key = f"lr|{'bn' if bn else 'nobn'}|{lr}"
            if key in R: continue
            runs = []
            for sd in SEEDS:
                keras.utils.set_random_seed(sd); m = build_net(1, True, bn); runs.append(fit(m, data, 6, lr, seed=sd))
            R[key] = dict(best_val=[max(r["val_accuracy"]) for r in runs], test_acc=[r["test_acc"] for r in runs], train_loss=[r["loss"][-1] for r in runs])
            print(f"  BN={bn!s:5s} lr={lr:<6} val_best={np.mean(R[key]['best_val']):.3f} final_train_loss={np.mean(R[key]['train_loss']):.3f}", flush=True)
            save("part2.json", R)

def plot_part2():
    R = load("part2.json"); fig, ax = plt.subplots(1, 3, figsize=(16, 4.3))
    for aug, c in ((False, "C3"), (True, "C0")):
        r = R[f"aug|{aug}"]; lab = "with augmentation" if aug else "no augmentation"
        ax[0].plot(r["train_acc"], "--", color=c, label=f"{lab} (train)"); ax[0].plot(r["val_acc"], color=c, label=f"{lab} (val)")
        ax[1].plot(r["val_loss"], color=c, label=lab)
    ax[0].set(title="ResNet-8+BN: accuracy", xlabel="epoch"); ax[0].legend(fontsize=7); ax[1].set(title="validation loss", xlabel="epoch"); ax[1].legend(fontsize=8)
    lrs = [2e-3, 1e-2, 3e-2]
    for bn, c in ((False, "C3"), (True, "C0")):
        ax[2].plot(range(3), [np.mean(R[f"lr|{'bn' if bn else 'nobn'}|{lr}"]["best_val"]) for lr in lrs], "o-", color=c, label="with BN" if bn else "no BN")
    ax[2].set_xticks(range(3), [str(l) for l in lrs]); ax[2].set(title="Best val accuracy vs Adam learning rate (ResNet-8)", xlabel="learning rate"); ax[2].legend()
    plt.tight_layout(); plt.savefig(f"{OUT}/p2_augmentation_bn.png", dpi=130); plt.close()

# %% [markdown]
# ## 3. Transfer learning with a pretrained lightweight CNN
# Backbone: MobileNetV2 (width 0.35, 96x96 input, ImageNet weights, ~0.4M params).  CIFAR images (32x32) are resized to 96x96.
# The network is cut after `block_12_add`; features of that cut (6x6x32) are computed ONCE for the original and the
# horizontally-flipped training images (flip = augmentation, exact because the frozen part is deterministic) and cached.
# Three settings share the same data, head, epochs and optimiser:
#   frozen     : backbone frozen, only the new head (GAP-Dropout-Dense) is trained      ("feature extraction")
#   ft_last2   : + blocks 15-16 and the final 1x1 conv are fine-tuned                    (partial fine-tuning)
#   ft_last4   : + blocks 13-16 and the final 1x1 conv are fine-tuned
# BatchNorm layers stay in inference mode (pretrained statistics) in every setting.

# %%
CUT = "block_12_add"
PREFIX = {"frozen": [], "ft_last2": ["block_15_", "block_16_", "Conv_1"], "ft_last4": ["block_13_", "block_14_", "block_15_", "block_16_", "Conv_1"]}

def backbone(weights=WEIGHTS):
    return keras.applications.MobileNetV2(input_shape=(96, 96, 3), alpha=0.35, include_top=False, weights=weights)

def to_input(X, flip=False):
    X = X[:, :, ::-1] if flip else X
    return tf.image.resize(X.astype("float32"), (96, 96), method="bilinear") / 127.5 - 1.0       # MobileNetV2 preprocessing

def cache_features(data, n=5000, weights=WEIGHTS, tag="pre", parts=("train_orig", "train_flip", "val", "test"), bs=250):
    base = backbone(weights); front = keras.Model(base.input, base.get_layer(CUT).output)
    src = {"train_orig": (data["Xtr"][:n], False), "train_flip": (data["Xtr"][:n], True), "val": (data["Xva"], False), "test": (data["Xte"], False)}
    for p in parts:
        path = f"{CACHE}/mnv2_{tag}_{p}.npy"
        if os.path.exists(path): continue
        X, fl = src[p]; t0 = time.time()
        np.save(path, np.concatenate([front(to_input(X[i:i + bs], fl), training=False).numpy().astype("float16") for i in range(0, len(X), bs)]))
        print(f"  cached {p}: {len(X)} images in {time.time() - t0:.0f}s", flush=True)

def load_features(tag="pre"):
    return {p: np.load(f"{CACHE}/mnv2_{tag}_{p}.npy") for p in ("train_orig", "train_flip", "val", "test")}

def make_transfer(setting, weights=WEIGHTS, dropout=0.2):
    base = backbone(weights); out = L.Dense(10, name="head")(L.Dropout(dropout)(L.GlobalAveragePooling2D()(base.output)))
    tail = keras.Model(base.get_layer(CUT).output, out); full = keras.Model(base.input, out)
    for l in base.layers: l.trainable = any(l.name.startswith(p) for p in PREFIX[setting]) and not isinstance(l, L.BatchNormalization)
    return tail, full

def run_transfer(F, data, n, setting, lr, epochs=12, seed=0, save_path=None, weights=WEIGHTS):
    keras.utils.set_random_seed(seed); tail, _ = make_transfer(setting, weights)
    tail.compile(keras.optimizers.Adam(lr), keras.losses.SparseCategoricalCrossentropy(from_logits=True), metrics=["accuracy"])
    Xo, Xf, y = F["train_orig"][:n], F["train_flip"][:n], data["ytr"][:n]; Fv, Ft = F["val"].astype("float32"), F["test"].astype("float32")
    rng = np.random.default_rng(seed); best, bw, hist, t0 = -1.0, None, {"train_acc": [], "val_acc": [], "train_loss": [], "val_loss": []}, time.time()
    for ep in range(epochs):
        X = np.where((rng.random(n) < 0.5)[:, None, None, None], Xf, Xo).astype("float32")
        h = tail.fit(X, y, epochs=1, batch_size=64, verbose=0); vl, va = tail.evaluate(Fv, data["yva"], batch_size=250, verbose=0)
        for k, v in zip(hist, [h.history["accuracy"][0], va, h.history["loss"][0], vl]): hist[k].append(float(v))
        if va > best: best, bw, be = va, tail.get_weights(), ep
    tail.set_weights(bw); tl, ta = tail.evaluate(Ft, data["yte"], batch_size=250, verbose=0)
    if save_path: tail.save_weights(save_path)
    trainable = int(sum(np.prod(w.shape) for w in tail.trainable_weights))
    return dict(**hist, best_epoch=int(be), best_val=float(best), test_acc=float(ta), trainable_params=trainable, time=time.time() - t0)

def part3(data):
    cache_features(data)
    F = load_features(); R = load("part3.json") if os.path.exists(f"{OUT}/part3.json") else {}
    LR = {"frozen": 1e-3, "ft_last2": 3e-4, "ft_last4": 3e-4}
    for n in (500, 2000, 5000):
        for setting in PREFIX:
            key = f"{setting}|{n}"
            if key in R: continue
            sp = f"{OUT}/tail_{setting}.weights.h5" if n == 5000 else None
            R[key] = run_transfer(F, data, n, setting, LR[setting], save_path=sp)
            print(f"  {key:14s} trainable={R[key]['trainable_params']:7d} best_val={R[key]['best_val']:.3f} test={R[key]['test_acc']:.3f} {R[key]['time']:.0f}s", flush=True)
            save("part3.json", R)
            if time.time() - T0 > 230: print("  (time budget reached; rerun to resume)"); return
    if "probe_pretrained|2000" not in R:
        for k, v in linear_probe(data).items(): R[k] = v
        print("  linear probe (standardised pooled features + logistic regression, 2000 train):", {k: round(v["test_acc"], 3) for k, v in R.items() if k.startswith("probe")}, flush=True)
        save("part3.json", R)

def linear_probe(data, n=2000):
    """Sanity check that the pretrained weights carry information: the same linear probe on pretrained vs random-initialised features."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    out = {}
    for name, w in (("probe_pretrained", WEIGHTS), ("probe_random", None)):
        keras.utils.set_random_seed(0); base = backbone(w); fe = keras.Model(base.input, L.GlobalAveragePooling2D()(base.output))
        f = lambda X: np.concatenate([fe(to_input(X[i:i + 250]), training=False).numpy() for i in range(0, len(X), 250)])
        Ftr, Fva, Fte = f(data["Xtr"][:n]), f(data["Xva"]), f(data["Xte"]); sc = StandardScaler().fit(Ftr)
        clf = LogisticRegression(max_iter=300, C=0.05).fit(sc.transform(Ftr), data["ytr"][:n])
        out[f"{name}|{n}"] = dict(val_acc=float(clf.score(sc.transform(Fva), data["yva"])), test_acc=float(clf.score(sc.transform(Fte), data["yte"])))
    return out

def plot_part3():
    R = load("part3.json"); ns = (500, 2000, 5000); sc = load("part2.json")["aug|True"]
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.4))
    for s, c in (("frozen", "C0"), ("ft_last2", "C1"), ("ft_last4", "C3")):
        ax[0].plot(ns, [R[f"{s}|{n}"]["test_acc"] for n in ns], "o-", color=c, label=s)
        ax[1].plot(R[f"{s}|5000"]["val_acc"], color=c, label=s); ax[2].plot(R[f"{s}|5000"]["train_acc"], color=c, label=s)
    ax[0].axhline(np.mean(sc["test_acc"]), color="gray", ls="--", label="from scratch (ResNet-8+BN+aug, 5000)"); ax[0].set_xscale("log"); ax[0].set_xticks(ns, ns)
    ax[0].set(xlabel="training images", ylabel="test accuracy", title="Frozen vs partial fine-tuning"); ax[0].legend(fontsize=7)
    ax[1].set(xlabel="epoch", ylabel="val accuracy", title="Validation accuracy (5000 train images)"); ax[2].set(xlabel="epoch", ylabel="train accuracy (with flips)", title="Training accuracy"); ax[1].legend(fontsize=8)
    plt.tight_layout(); plt.savefig(f"{OUT}/p3_transfer_frozen_vs_finetune.png", dpi=130); plt.close()

T0 = time.time()

# %% [markdown]
# ## 4. Feature maps and Grad-CAM
# Grad-CAM: weights w_k = mean over space of d(score_class)/d(A_k); heat-map = ReLU(sum_k w_k A_k), upsampled to the image.
# Target layers: last conv block of the scratch ResNet (8x8) and `block_13_expand_relu` of MobileNetV2 (6x6; the last
# layer `out_relu` is only 3x3 at 96 px input).  Explained class = predicted class.
# Faithfulness check ("average drop"): multiply the image by the heat-map, see how much the predicted-class confidence falls.

# %%
SCRATCH_W = f"{OUT}/scratch_res8_bn_aug.weights.h5"

def part4_train(data):
    if os.path.exists(SCRATCH_W): return
    keras.utils.set_random_seed(0); m = build_net(1, True, True, aug=True); H = fit(m, data, 16, 2e-3, seed=0); m.save_weights(SCRATCH_W)
    save("part4_scratch.json", dict(test_acc=H["test_acc"], val_acc=H["val_accuracy"], train_acc=H["accuracy"])); print("  scratch model test acc", H["test_acc"])

def gradcam(model, conv_tensor, x, cls=None):
    gm = keras.Model(model.inputs, [conv_tensor, model.output])
    with tf.GradientTape() as tape:
        conv, logits = gm(x, training=False); cls = int(tf.argmax(logits[0])) if cls is None else cls; score = logits[0, cls]
    w = tf.reduce_mean(tape.gradient(score, conv), (1, 2), keepdims=True)
    cam = tf.nn.relu(tf.reduce_sum(w * conv, -1))[0].numpy(); return cam / (cam.max() + 1e-9), cls, float(tf.nn.softmax(logits[0])[cls])

def upsample(cam, size):
    from PIL import Image
    return np.asarray(Image.fromarray((cam * 255).astype("uint8")).resize((size, size), Image.BICUBIC), dtype="float32") / 255

def load_models(d_small):
    m = build_net(1, True, True, aug=True); m.load_weights(SCRATCH_W)
    gap = [l for l in m.layers if isinstance(l, L.GlobalAveragePooling2D)][0]
    models = {"scratch ResNet-8": dict(model=m, conv=gap.input, size=32, prep=lambda X: normalise(X, np.array(d_small["mean"]), np.array(d_small["std"])))}
    for s in ("frozen", "ft_last4"):
        tail, full = make_transfer(s); tail.load_weights(f"{OUT}/tail_{s}.weights.h5")
        models[f"MobileNetV2 {s}"] = dict(model=full, conv=full.get_layer("block_13_expand_relu").output, size=96, prep=lambda X: to_input(X).numpy())
    return models

def part4(data):
    d_small = prep_small(data); models = load_models(d_small); Xte, yte = data["Xte"], data["yte"]
    idx = [c * 200 + 7 for c in (0, 1, 2, 3, 5, 6, 8, 9)]
    fig, ax = plt.subplots(1 + len(models), len(idx), figsize=(2.0 * len(idx), 2.15 * (1 + len(models))))
    for j, i in enumerate(idx):
        ax[0, j].imshow(Xte[i]); ax[0, j].set_title(f"true: {CLASSES[yte[i]]}", fontsize=8); ax[0, j].axis("off")
        for r, (name, M) in enumerate(models.items(), start=1):
            x = M["prep"](Xte[i:i + 1]); cam, c, p = gradcam(M["model"], M["conv"], x)
            ax[r, j].imshow(Xte[i]); ax[r, j].imshow(upsample(cam, 32), cmap="jet", alpha=0.45, extent=(-.5, 31.5, 31.5, -.5)); ax[r, j].axis("off")
            ax[r, j].set_title(f"{CLASSES[c]} ({p:.2f})", fontsize=8, color="g" if c == yte[i] else "r")
            if j == 0: ax[r, j].text(-0.12, 0.5, name, transform=ax[r, j].transAxes, rotation=90, ha="right", va="center", fontsize=8)
    plt.suptitle("Grad-CAM for the predicted class (green = correct, red = wrong; softmax probability in brackets)", fontsize=10); plt.tight_layout()
    plt.savefig(f"{OUT}/p4_gradcam.png", dpi=130); plt.close()
    # faithfulness: average drop / % increase of the predicted-class probability when the image is multiplied by its heat-map
    sel = np.arange(0, len(yte), 10)[:200]; res = {}
    for name, M in models.items():
        drops, incr, acc = [], [], []
        for i in sel:
            x = M["prep"](Xte[i:i + 1]); cam, c, p = gradcam(M["model"], M["conv"], x); acc.append(c == yte[i])
            mask = upsample(cam, M["size"])[None, :, :, None]; xm = x * mask if name.startswith("scratch") else (x + 1) * mask - 1     # masked-out = mean (scratch) / black (MobileNet)
            pm = float(tf.nn.softmax(M["model"](xm, training=False)[0])[c]); drops.append(max(0.0, p - pm) / p); incr.append(pm > p)
        res[name] = dict(acc=float(np.mean(acc)), average_drop=float(np.mean(drops)), pct_increase=float(np.mean(incr)))
        print(f"  {name:22s} acc={res[name]['acc']:.3f} avg_drop={res[name]['average_drop']:.3f} increase={res[name]['pct_increase']:.3f}", flush=True)
    save("part4.json", res); feature_maps(data, d_small, models)

def feature_maps(data, d_small, models, i=7):
    x_raw = data["Xte"][i:i + 1]
    def show(name, M, layer_tensors, labels, fname):
        fm = keras.Model(M["model"].inputs, layer_tensors)(M["prep"](x_raw), training=False)
        fig, ax = plt.subplots(len(layer_tensors), 9, figsize=(13, 1.55 * len(layer_tensors)))
        for r, (f, lab) in enumerate(zip(fm, labels)):
            f = f.numpy()[0]; top = np.argsort(-f.reshape(-1, f.shape[-1]).mean(0))[:8]
            ax[r, 0].imshow(x_raw[0]) if r == 0 else None
            for c in range(9):
                ax[r, c].axis("off")
                if c: ax[r, c].imshow(f[:, :, top[c - 1]], cmap="viridis")
            ax[r, 0].text(0.0, -0.1, f"{lab}\n{f.shape[0]}x{f.shape[1]}x{f.shape[2]}", transform=ax[r, 0].transAxes, fontsize=7, va="top")
        plt.suptitle(f"{name}: the 8 most active channels at increasing depth", fontsize=10); plt.tight_layout(); plt.savefig(f"{OUT}/{fname}", dpi=120); plt.close()
    M = models["scratch ResNet-8"]; m = M["model"]; adds = [l for l in m.layers if isinstance(l, L.Add)]
    relus = [m.layers[m.layers.index(a) + 1] for a in adds]; stem = [l for l in m.layers if isinstance(l, L.ReLU)][0]
    show("Scratch ResNet-8 (+BN, aug)", M, [stem.output] + [r.output for r in relus], ["stem conv", "stage 1 block", "stage 2 block", "stage 3 block"], "p4_featuremaps_resnet.png")
    M = models["MobileNetV2 frozen"]; names = ["Conv1_relu", "block_2_expand_relu", "block_6_expand_relu", "block_13_expand_relu", "out_relu"]
    show("Pretrained MobileNetV2 (ImageNet)", M, [M["model"].get_layer(n).output for n in names], names, "p4_featuremaps_mobilenet.png")

# %% [markdown]
# ## 5. Tables

# %%
def tables():
    mf = lambda a: "%.3f" % np.mean(a); R1 = load("part1.json"); R2 = load("part2.json"); R3 = load("part3.json")
    T = ["## Part 1 - plain vs residual CNN (5000 train images, 8 epochs, Adam 2e-3, 1 seed)", "| Network | BN | params | train acc | best val acc | test acc | grad norm first/last conv at init | time (s) |", "|---|---|---|---|---|---|---|---|"]
    for k, v in R1.items():
        net, bn = k.split("|"); T.append(f"| {net} | {'yes' if bn == 'bn' else 'no'} | {v['params']:,} | {v['train_acc'][-1]:.3f} | {mf(v['best_val'])} | {mf(v['test_acc'])} | {mf(v['grad_ratio'])} | {v['time']:.0f} |")
    T += ["", "## Part 2 - augmentation (ResNet-8+BN, 16 epochs) and batch-norm robustness (ResNet-8, 6 epochs)", "| Setting | train acc | best val acc | test acc |", "|---|---|---|---|"]
    for aug in (False, True): r = R2[f"aug|{aug}"]; T.append(f"| {'flip + shift augmentation' if aug else 'no augmentation'} | {r['train_acc'][-1]:.3f} | {mf(r['best_val'])} | {mf(r['test_acc'])} |")
    T += ["", "| Adam learning rate | no BN: best val acc | with BN: best val acc |", "|---|---|---|"]
    for lr in (2e-3, 1e-2, 3e-2): T.append(f"| {lr} | {mf(R2[f'lr|nobn|{lr}']['best_val'])} | {mf(R2[f'lr|bn|{lr}']['best_val'])} |")
    T += ["", "## Part 3 - MobileNetV2 (ImageNet, 0.35, 96 px): frozen vs partial fine-tuning (12 epochs, flip augmentation, best-val checkpoint)", "| Setting | trainable params | n=500 | n=2000 | n=5000 | (test accuracy) |", "|---|---|---|---|---|---|"]
    for s in PREFIX: T.append(f"| {s} | {R3[f'{s}|5000']['trainable_params']:,} | " + " | ".join(f"{R3[f'{s}|{n}']['test_acc']:.3f}" for n in (500, 2000, 5000)) + " | |")
    T += ["", f"Linear probe sanity check (standardised pooled features + logistic regression, 2000 train images): pretrained weights {R3['probe_pretrained|2000']['test_acc']:.3f} vs random weights {R3['probe_random|2000']['test_acc']:.3f} test accuracy.",
          f"From-scratch ResNet-8+BN+aug (5000 images): {mf(R2['aug|True']['test_acc'])} test accuracy."]
    if os.path.exists(f"{OUT}/part4.json"):
        R4 = load("part4.json"); T += ["", "## Part 4 - Grad-CAM faithfulness on 200 test images", "| Model | accuracy | average drop | % confidence increases |", "|---|---|---|---|"]
        for k, v in R4.items(): T.append(f"| {k} | {v['acc']:.3f} | {v['average_drop']:.3f} | {v['pct_increase']:.3f} |")
    open(f"{OUT}/results_tables.md", "w").write("\n".join(T)); print("\n".join(T))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--parts", nargs="+", default=["1", "2", "3", "4a", "4", "5"]); a = ap.parse_args()
    raw = load_data(); small = prep_small(raw)
    for p in a.parts:
        t0 = time.time(); print(f"== part {p}"); T0 = time.time()
        {"1": lambda: (part1(small), plot_part1()), "2": lambda: (part2(small), plot_part2()), "3": lambda: (part3(raw), plot_part3()),
         "4a": lambda: part4_train(small), "4": lambda: part4(raw), "5": tables}[p]()
        print(f"   ({time.time() - t0:.0f}s)")
