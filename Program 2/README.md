# Program 2: Hugging Face Hub, Convolution & Max-Pooling in NumPy, and a CIFAR-10 CNN

## Aim
1. Introduce the Hugging Face Hub: dataset loading and model cards
2. Implement convolution and max-pooling from scratch in NumPy
3. Explore kernel size, stride and padding
4. Build a basic CNN for CIFAR-10 classification

## Implementation
Convolution, max-pooling, back-propagation and Adam are written in **NumPy** (no deep-learning framework).
Each operation has a readable nested-loop version and a fast im2col version; the two are checked against each other and against SciPy.

| Item | Choice |
|---|---|
| Data | Class-balanced CIFAR-10 subset: 10,000 train (1,000/class) / 1,000 validation / 2,000 test (200/class) |
| Base CNN | Conv(3->16, 3x3, s1, p1) - ReLU - MaxPool 2 - Conv(16->32, 3x3, p1) - ReLU - MaxPool 2 - Dense 64 - ReLU - Dense 10 (136,874 parameters) |
| Training | Adam, lr 1e-3, batch 64, best-validation-accuracy checkpoint; test set used only for reporting |
| Baseline | MLP 3072-256-10 trained identically |

## Files
- `cnn_lab.py`: convolution/pooling, CNN, experiments, plots, tables
- `hf_hub_intro.py`: Hub dataset loading, model card generation, upload to the Hub
- `hub_upload/`: model card (`README.md`) and trained weights, ready to push to the Hub
- `results_tables.md`, `figures/`: results

## How to run
```bash
pip install -r ../requirements.txt     # numpy, scipy, matplotlib, pillow, datasets, huggingface_hub
git clone https://github.com/YoongiKim/CIFAR-10-images   # image folders used by default; or use the Hub (below)
python cnn_lab.py --parts 1 2 3 4       # 1: operations  2: kernel/stride/padding  3: final CNN  4: tables
python hf_hub_intro.py --demo-offline   # datasets API on a local copy of the data
python hf_hub_intro.py --write-card     # builds hub_upload/README.md from the results
```
Part 2 takes about 4.5 minutes and Part 3 about 3 minutes on one CPU core.

To load CIFAR-10 from the Hub instead of the image folder: `CIFAR_SOURCE=hub python cnn_lab.py --parts 1 2 3 4`.
To publish the model: `huggingface-cli login`, then `python hf_hub_intro.py --push YOUR_USER/numpy-cifar10-cnn`.

## 1. Hugging Face Hub in brief
- The **Hub** hosts Git repositories of three kinds: *models*, *datasets* and *Spaces* (demo apps). Each is identified as `user/name`, versioned, and has a `README.md`.
- **Datasets:** `datasets.load_dataset("uoft-cs/cifar10")` downloads and caches a dataset as a `DatasetDict` (`train`/`test`). Each split is a `Dataset` with typed columns (`img`: Image, `label`: ClassLabel). Useful operations: `.shuffle().select()`, `.train_test_split()`, `.map()`, `.with_format("numpy")`, `streaming=True` and `.save_to_disk()`.
- **Model cards:** the `README.md` of a model repo. A YAML header (license, tags, datasets, metrics, evaluation results) is parsed by the Hub for search and display; the Markdown body documents the architecture, training data, evaluation, intended use, limitations and bias. `hf_hub_intro.py` builds one with `ModelCardData`/`EvalResult` from the real results: see [`hub_upload/README.md`](hub_upload/README.md).
- **Publishing:** `HfApi().create_repo()` and `upload_folder()`.

**What was and wasn't run:** my environment could not reach huggingface.co, so downloading from the Hub (`--hub-load`, `CIFAR_SOURCE=hub`) and uploading (`--push`) were **not executed**. The `datasets` API demo ran offline on a local `Dataset` with the same schema as the Hub's CIFAR-10, including the conversion function used on Hub data, and the model card was generated and saved successfully. The experiments below used a GitHub JPEG mirror of CIFAR-10, so images carry slight compression artefacts.

## 2. Convolution and max-pooling
Output size: `out = floor((n + 2p - k) / s) + 1`.

| Check | Result |
|---|---|
| im2col conv vs nested loops (6 settings of k, s, p) | max abs error 7e-15 |
| conv vs `scipy.signal.correlate2d` | max abs error 4e-15 |
| max-pool fast vs loops | exact match |
| back-prop of the whole CNN vs numerical gradients | max relative error 6e-10 |
| 4 images of 3x32x32: loops vs im2col | 0.076 s vs 0.0004 s |

The output-size formula was asserted against the implementation for 18 combinations of k, s and p (table in `results_tables.md`).

## 3. Kernel size, stride and padding
![demo](figures/p1_conv_demo.png)

Larger kernels blur more and see more context (3x3 -> 11x11 box blur); stride downsamples (32 -> 16 -> 8); `valid` padding shrinks the map (32 -> 30), while zero padding keeps the size but creates border artefacts (dark/bright edges in the Sobel outputs).

Effect on a CNN (only the first conv layer changes; 6,000 training images, 8 epochs, 1 seed):

| First conv | Output | MACs (M) | s/epoch | Test acc |
|---|---|---|---|---|
| k3 s1 p1 (base) | 32x32 | 1.75 | 5.0 | 0.541 |
| k5 s1 p2 | 32x32 | 2.54 | 6.9 | 0.525 |
| k7 s1 p3 | 32x32 | 3.72 | 9.6 | 0.539 |
| k3 s2 p1 | 16x16 | 0.44 | 1.4 | 0.504 |
| k3 s3 p1 | 11x11 | 0.18 | 0.6 | 0.436 |
| k3 s1 p0 (valid) | 30x30 | 1.53 | 4.3 | 0.542 |
| k5 s1 p0 (valid) | 28x28 | 1.94 | 5.4 | 0.515 |

![study](figures/p2_kernel_stride_padding.png)

- **Kernel size:** larger kernels cost more compute (MACs about 2x from 3x3 to 7x7) with no clear accuracy gain.
- **Stride:** stride 2 cuts compute about 4x and the epoch time from 5.0 s to 1.4 s for about 4 points of accuracy; stride 3 loses about 10 points because it skips input positions.
- **Padding:** `same` vs `valid` made no clear difference at this scale.
- With one seed and 2,000 test images (standard error about 1.1 points), differences of 1-2 points between configurations are not meaningful.

## 4. CIFAR-10 CNN
![curves](figures/p3_training_curves.png)

| Model | Parameters | Train acc | Best val acc | Test acc |
|---|---|---|---|---|
| CNN | 136,874 | 0.921 | 0.605 | **0.577** |
| MLP (3072-256-10) | 789,258 | 0.870 | 0.448 | 0.426 |

- The CNN beats the MLP by about 15 points with 5.8x fewer parameters, because shared 3x3 filters exploit local structure.
- It overfits: training accuracy keeps rising while validation accuracy peaks around epoch 7 (the checkpoint used).
- Best classes: horse (0.75), frog (0.73), airplane (0.69). Worst: cat (0.30), bird (0.42), dog (0.49).

![filters](figures/p3_filters_featuremaps.png)
![predictions](figures/p3_sample_predictions.png)

## Limitations
- 20% of CIFAR-10, a single seed, and no augmentation or regularisation: full-data training, flips/crops, dropout or weight decay would improve accuracy substantially.
- Part 2 used 6,000 training images and 8 epochs to keep the study fast.
- Hub download and upload were not tested here (see section 1).
