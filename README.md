# Deep-Learning-Lab_1BF24AI143

> **Name:** [Ritsika Lenka] &nbsp;|&nbsp; **USN:** [1BF24AI143] &nbsp;|&nbsp; 
> **Class** [5C] &nbsp;|&nbsp; 

## About this repository
This repository contains six programs for the Deep Learning lab. Each program is self-contained in its own folder with the code, a README that explains the aim, method, results and limitations, the result tables, and the figures it produces. The programs progress from the basics (gradient descent and optimizers) through convolutional and recurrent networks to transfer learning and explainability, and every program ends with measured results and an honest list of limitations.

Everything runs on a single CPU core, so experiments use data subsets and short training runs; the numbers show relative behaviour, not state-of-the-art accuracy.

## Programs

| # | Folder | Topic | Built with | Main finding |
|---|---|---|---|---|
| 1 | [`01_optimizers_fashion_mnist`](01_optimizers_fashion_mnist) | Batch/stochastic/mini-batch GD; momentum and adaptive optimizers with LR schedules; overfitting, dropout, L2, augmentation, early stopping; plain vs residual MLPs | NumPy | Optimizers and schedules end within noise in test accuracy; regularization reduces overfitting (validation loss) but not accuracy; residual MLPs train better with Adam at 24 blocks |
| 2 | [`02_cnn_cifar10_numpy_hf`](02_cnn_cifar10_numpy_hf) | Hugging Face Hub, datasets and model cards; convolution and max-pooling from scratch; kernel size, stride, padding; a basic CIFAR-10 CNN | NumPy, `datasets`, `huggingface_hub` | CNN 57.7% vs MLP 42.6% with 5.8x fewer parameters; stride trades accuracy for compute, kernel size changes little |
| 3 | [`03_residual_transfer_gradcam`](03_residual_transfer_gradcam) | Residual CNNs, batch norm, augmentation; pretrained MobileNetV2 frozen vs partial fine-tuning; feature maps and Grad-CAM | TensorFlow/Keras | Batch norm and augmentation give the biggest gains for from-scratch nets; frozen pretrained features reach 73.7% vs 51.3% from scratch; fine-tuning adds little |
| 4 | [`04_text_cnn_ag_news`](04_text_cnn_ag_news) | Multi-kernel 1D CNN vs mean-pooled embedding on AG News; character-word fusion extension for spelling-error robustness with an ablation | TensorFlow/Keras | The CNN does not beat the baseline (89.2% vs 89.6%); fusion gives a small robustness gain at 30% typos (+0.6 to +0.8 points) that typo augmentation matches more cheaply |
| 5 | [`05_rnn_bptt_spoken_digits`](05_rnn_bptt_spoken_digits) | Basic RNN and BPTT; numerical gradient check; hidden-state visualization; spoken-digit classification from MFCCs | NumPy (+SciPy) | Gradients verified to about 1e-9; RNN 91.6% (96.0% with mean-pooled readout) on the official split, but 75-79% across speakers, below a simple 3-segment baseline (86%) |
| 6 | [`06_rnn_lstm_gru_sentiment`](06_rnn_lstm_gru_sentiment) | SimpleRNN vs LSTM vs GRU on a memory task; vanishing/exploding gradients; gradient clipping; stacked/bidirectional sentiment models with masking | TensorFlow/Keras | LSTM/GRU beat SimpleRNN on long delays only when the memory gate is initialised to keep information; global-norm clipping rescues training with gradient spikes; deeper sentiment models gave no gain |

Each folder's README has the full tables, figures and the exact command to reproduce its results.

## Repository layout
```
.
├── README.md                 this file
├── requirements.txt
├── .gitignore
├── 01_optimizers_fashion_mnist/   (code, README, results_tables.md, figures/)
├── 02_cnn_cifar10_numpy_hf/       (+ hub_upload/: model card and weights)
├── 03_residual_transfer_gradcam/
├── 04_text_cnn_ag_news/
├── 05_rnn_bptt_spoken_digits/
└── 06_rnn_lstm_gru_sentiment/
```

## Setup
Python 3.12 was used (3.10+ should work). From the repository root:
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```
Programs 1, 2 and 5 need only NumPy, SciPy, scikit-learn, Matplotlib and Pillow. Programs 3, 4 and 6 additionally need TensorFlow (CPU build is enough), tested with TensorFlow 2.22 / Keras 3.16.

Then run a program from inside its folder, for example:
```bash
cd 01_optimizers_fashion_mnist && python optimizers_lab.py --parts 1 2 3 4 5
```
Datasets are downloaded by the commands in each folder's README (they are not stored in this repository).

## Datasets and external resources

| Program | Data | Source used |
|---|---|---|
| 1 | Fashion-MNIST (2,000 / 1,000 / 2,000 subset) | Zalando Research GitHub repository |
| 2, 3 | CIFAR-10 (10,000 / 1,000 / 2,000 subset) | JPEG image mirror on GitHub (`YoongiKim/CIFAR-10-images`); the Hugging Face Hub loader in Program 2 is provided and tested only offline |
| 3 | MobileNetV2 (width 0.35, 96 px) ImageNet weights | GitHub release of `JonathanCMitchell/mobilenet_v2_keras` |
| 4 | AG News | `mhjabreel/CharCnn_Keras` GitHub repository |
| 5 | Free Spoken Digit Dataset | `Jakobovski/free-spoken-digit-dataset` GitHub repository |
| 6 | Rotten Tomatoes movie-review sentences | `dennybritz/cnn-text-classification-tf` GitHub repository |

Program 3 reuses the CIFAR-10 subset cache created by Program 2, so run Program 2 first.

## Notes on method and honesty
- **Evaluation protocol:** hyperparameters were chosen on validation data only; the test set was used only for the reported numbers.
- **Statistics:** most experiments use 1-5 seeds and small test sets, so each folder states which differences are within noise. Several results are negative or modest (for example the CNN not beating the baseline in Program 4, deeper sentiment models in Program 6, fine-tuning in Program 3); they are reported as measured.
- **Limitations common to all programs:** data subsets and short training because of CPU-only compute; some datasets come from GitHub mirrors rather than the original hosts (for example CIFAR-10 as JPEG images).
- **Reproducibility:** seeds are fixed in the code; results can still vary slightly across library versions and machines.

## Acknowledgements and tools
[Add the references your course expects: lecture material, papers (for example Kim 2014 for the multi-kernel text CNN, He et al. 2016 for residual networks, Selvaraju et al. 2017 for Grad-CAM, Pascanu et al. 2013 for gradient clipping), and any tools or AI assistance used, following your course's policy.]
