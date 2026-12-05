"""Hugging Face Hub intro: loading datasets, building a model card, publishing a model.

The Hub hosts three kinds of Git repositories: models, datasets and Spaces.  Each repo has a
README.md; on a model repo that README *is* the model card (YAML metadata header + Markdown body).

    pip install datasets huggingface_hub

    python hf_hub_intro.py --demo-offline   # `datasets` API on a local copy of the data (no internet)
    python hf_hub_intro.py --hub-load       # download CIFAR-10 from the Hub (needs internet)
    python hf_hub_intro.py --write-card     # build hub_upload/README.md (model card) from outputs/part3.json
    python hf_hub_intro.py --push USER/REPO # upload hub_upload/ (needs `huggingface-cli login` or HF_TOKEN)
"""
import os, sys, json, argparse
import numpy as np

CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
HUB_DATASET = "uoft-cs/cifar10"          # dataset repo id on the Hub (columns: "img" PIL image, "label" ClassLabel)
OUT, UPLOAD = "outputs", "hub_upload"


# --------------------------------------------------------------------------- datasets
def load_cifar10_hub():
    """Download CIFAR-10 from the Hub.  Returns a DatasetDict with 'train' (50k) and 'test' (10k)."""
    from datasets import load_dataset
    ds = load_dataset(HUB_DATASET)                       # cached under ~/.cache/huggingface after the first call
    print(ds)                                            # splits, columns, number of rows
    print(ds["train"].features)                          # {'img': Image(), 'label': ClassLabel(names=[...])}
    print(ds["train"][0])                                # one example as a dict: PIL image + int label
    print(ds["train"].features["label"].names)           # label id -> class name
    # streaming mode avoids downloading everything:  load_dataset(HUB_DATASET, split="train", streaming=True)
    return ds


def subset_from_dataset(train_ds, test_ds, n_train=1000, n_val=100, n_test=200, seed=0):
    """Same class-balanced subset as cnn_lab.load_cifar_folder, from `datasets.Dataset` objects.
    Returns ((Xtr, ytr), (Xva, yva), (Xte, yte)) with uint8 NHWC images, ready for cnn_lab.to_dataset()."""
    rng = np.random.default_rng(seed); ytr_all, yte_all = np.array(train_ds["label"]), np.array(test_ds["label"])
    pick = lambda ds, idx: (np.stack([np.asarray(ds[int(i)]["img"].convert("RGB"), dtype=np.uint8) for i in idx]),
                            np.array([ds[int(i)]["label"] for i in idx]))
    tr, va, te = [], [], []
    for c in range(10):
        i = rng.permutation(np.where(ytr_all == c)[0]); tr += list(i[:n_train]); va += list(i[n_train:n_train + n_val])
        j = rng.permutation(np.where(yte_all == c)[0]); te += list(j[:n_test])
    return pick(train_ds, tr), pick(train_ds, va), pick(test_ds, te)


def demo_offline(root=os.environ.get("CIFAR_ROOT", "CIFAR-10-images")):
    """Exercise the `datasets` API without internet by wrapping local images in a Dataset with the SAME schema
    as the Hub's CIFAR-10 (Image + ClassLabel), then run the conversion used on the real Hub data."""
    from datasets import Dataset, DatasetDict, Features, Image, ClassLabel
    from PIL import Image as PILImage
    imgs, labels = [], []
    for c, name in enumerate(CLASSES):
        for f in sorted(os.listdir(f"{root}/train/{name}"))[:60]:
            imgs.append(PILImage.open(f"{root}/train/{name}/{f}").convert("RGB")); labels.append(c)
    feats = Features({"img": Image(), "label": ClassLabel(names=CLASSES)})
    ds = Dataset.from_dict({"img": imgs, "label": labels}, features=feats)
    print("Dataset:", ds); print("features:", ds.features); print("example 0:", ds[0]); print("label names:", ds.features["label"].names)
    print("int2str(3) ->", ds.features["label"].int2str(3))
    parts = ds.train_test_split(test_size=0.2, seed=0, stratify_by_column="label")      # DatasetDict with train/test
    print("split:", {k: len(v) for k, v in parts.items()})
    sh = ds.shuffle(seed=0).select(range(5)); print("shuffle+select:", sh["label"])
    npds = ds.with_format("numpy"); print("numpy format image shape:", npds[0]["img"].shape, npds[0]["img"].dtype)
    mapped = ds.map(lambda b: {"mean_pixel": [float(np.asarray(i).mean()) for i in b["img"]]}, batched=True, batch_size=100)
    print("map -> new column mean_pixel, first values:", [round(v, 1) for v in mapped["mean_pixel"][:3]])
    ds.save_to_disk(".cache/hf_demo"); from datasets import load_from_disk; back = load_from_disk(".cache/hf_demo"); print("save/load roundtrip rows:", len(back))
    DatasetDict({"train": parts["train"], "test": parts["test"]})                       # what push_to_hub would upload
    tr, va, te = subset_from_dataset(parts["train"], parts["test"], n_train=20, n_val=5, n_test=5)
    print("subset_from_dataset shapes:", tr[0].shape, va[0].shape, te[0].shape, "classes in train:", np.bincount(tr[1]).tolist())


# --------------------------------------------------------------------------- model card
def write_model_card(results_path=f"{OUT}/part3.json", weights=f"{OUT}/cnn_cifar10_weights.npz", out_dir=UPLOAD):
    """Model card = README.md with YAML metadata (parsed by the Hub into tags, widgets and the evaluation table)."""
    from huggingface_hub import ModelCard, ModelCardData, EvalResult
    r = json.load(open(results_path)); c, m = r["cnn"], r["mlp"]; os.makedirs(out_dir, exist_ok=True)
    data = ModelCardData(
        language="en", license="mit", library_name="numpy", tags=["image-classification", "cnn", "cifar10", "from-scratch", "education"],
        datasets=["uoft-cs/cifar10"], metrics=["accuracy"], pipeline_tag="image-classification", model_name="numpy-cifar10-cnn",
        eval_results=[EvalResult(task_type="image-classification", dataset_type="uoft-cs/cifar10", dataset_name="CIFAR-10 (2000-image test subset)",
                                 metric_type="accuracy", metric_value=round(c["test_acc"], 4))])
    pc = "\n".join(f"| {n} | {a:.3f} |" for n, a in zip(CLASSES, r["per_class"]))
    body = f"""
# NumPy CIFAR-10 CNN (educational)

A small convolutional network for CIFAR-10 whose convolution, max-pooling, back-propagation and Adam optimiser are
all implemented from scratch in NumPy (no deep-learning framework). Built as a teaching example.

## Model details
- **Architecture:** Conv(3->16, 3x3, stride 1, pad 1) - ReLU - MaxPool 2x2 - Conv(16->32, 3x3, pad 1) - ReLU - MaxPool 2x2 - Dense(2048->64) - ReLU - Dense(64->10)
- **Parameters:** {c['params']:,}  |  **Forward MACs per image:** {c['macs'] / 1e6:.2f} M
- **Weights:** `cnn_cifar10_weights.npz` (arrays named `<layer index>.W` / `<layer index>.b`)
- **Input:** 32x32 RGB, scaled to [0,1] then normalised per channel with mean {np.round(r['mean'], 4).tolist()} and std {np.round(r['std'], 4).tolist()}
- **Code:** `cnn_lab.py` in the accompanying repository (`build_cnn`, `Sequential`).

## Training data
Class-balanced **subset** of CIFAR-10: 10,000 training images (1,000 per class). Validation: 1,000 images held out of the
official training set; test: 2,000 images (200 per class) from the official test set. The checkpoint with the best validation
accuracy (epoch {c['best_epoch'] + 1} of {len(c['val_acc'])}) is used. Optimiser: Adam, lr 1e-3, batch 64, no augmentation or regularisation.
Note: the images were read from a JPEG mirror of CIFAR-10, so they carry slight compression artefacts.

## Evaluation
| Model | Parameters | Test accuracy |
|---|---|---|
| This CNN | {c['params']:,} | **{c['test_acc']:.3f}** |
| MLP baseline (3072-256-10), same data/training | {m['params']:,} | {m['test_acc']:.3f} |

Per-class test accuracy (200 images each):

| Class | Accuracy |
|---|---|
{pc}

## Intended use
Learning and demonstration of how convolution, pooling and CNN training work. Not intended for any real-world use.

## Limitations and bias
- Trained on 20% of CIFAR-10 for 20 epochs, with a large train-validation gap (training accuracy {c['train_acc'][-1]:.2f} vs {max(c['val_acc']):.2f} best validation): it overfits. Full-data training, augmentation and regularisation would improve it substantially.
- Weakest classes are cat, bird and dog; CIFAR-10's 32x32 images and 10 coarse classes do not represent real-world visual diversity.
- Test accuracy is from a single training run on a 2,000-image test subset (about +/-1 point standard error), so small differences are not meaningful.

## How to use
```python
import numpy as np
from cnn_lab import build_cnn
net = build_cnn(3, 1, 1)
w = np.load("cnn_cifar10_weights.npz")
for k, v in net.params().items(): v[...] = w[k]
logits = net.forward(x)          # x: float32 array (N, 3, 32, 32), normalised as above
```
"""
    card = ModelCard(f"---\n{data.to_yaml()}\n---\n{body}"); card.save(f"{out_dir}/README.md")
    if os.path.exists(weights):
        import shutil; shutil.copy(weights, f"{out_dir}/cnn_cifar10_weights.npz")
    print(f"wrote {out_dir}/README.md"); print(card.data.to_yaml())


def push(repo_id, folder=UPLOAD):
    """Create a model repo on the Hub and upload the folder (weights + model card).  Needs a write token."""
    from huggingface_hub import HfApi
    api = HfApi()                                        # token from `huggingface-cli login` or the HF_TOKEN env var
    api.create_repo(repo_id, repo_type="model", exist_ok=True)
    api.upload_folder(folder_path=folder, repo_id=repo_id, repo_type="model", commit_message="Add NumPy CIFAR-10 CNN")
    print(f"https://huggingface.co/{repo_id}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--demo-offline", action="store_true"); ap.add_argument("--hub-load", action="store_true")
    ap.add_argument("--write-card", action="store_true"); ap.add_argument("--push", metavar="USER/REPO"); a = ap.parse_args()
    if a.demo_offline: demo_offline()
    if a.hub_load: load_cifar10_hub()
    if a.write_card: write_model_card()
    if a.push: push(a.push)
    if not any(vars(a).values()): print(__doc__)
