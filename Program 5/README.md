# Program 5: Basic RNN and Backpropagation Through Time in NumPy, Spoken-Digit Classification from MFCCs

## Aim
1. Implement a basic (Elman) RNN and backpropagation through time (BPTT) using NumPy only
2. Verify the gradients numerically
3. Visualize hidden-state evolution
4. Classify spoken digits using MFCC sequences

## Implementation
Everything is NumPy (plus SciPy for wav reading and the DCT, and scikit-learn for the baselines).

**RNN:** `h_t = tanh(x_t Wxh + h_(t-1) Whh + bh)`, `h_0 = 0`, then a softmax output layer. Two readouts: **last** (basic many-to-one RNN, `logits = h_T Why + by`) and **mean** (`logits = mean_t(h_t) Why + by`). Utterances have different lengths, so batches are padded and a mask keeps `h` unchanged after an utterance ends.

**BPTT:** the loss gradient enters at the output and flows backwards through time: `da_t = dh_t * (1 - h_t^2) * mask_t`, `dWxh += x_t^T da_t`, `dWhh += h_(t-1)^T da_t`, `dh_(t-1) = da_t Whh^T`. For the mean readout the loss gradient also enters at every real frame.

**Data:** Free Spoken Digit Dataset (FSDD): 3,000 recordings of digits 0-9 by 6 speakers at 8 kHz. No prepared MFCC file came with the assignment text I was given, so MFCCs are computed in NumPy (`mfcc()`): pre-emphasis, 25 ms Hamming frames every 12.5 ms, 26 mel filters, log, DCT, 12 cepstral coefficients + log-energy, plus delta features = **26 features per frame**; leading and trailing silence trimmed; per-utterance cepstral mean subtraction; normalisation statistics from the training set only. If you have your own prepared MFCC sequences, pass `--mfcc_npz file.npz` with arrays `X` (object array of (T, D) float arrays), `y` (labels), and optionally `spk` and `idx`.

**Training:** Adam (3e-3), batch 32, 30 epochs, gradient clipping at global norm 5, orthogonal recurrent initialization, best-validation-epoch checkpoint. 64 hidden units (6,474 parameters) unless stated.

**Two evaluation protocols**
- **Official FSDD split:** recordings with index 0-4 are the test set (300 utterances); 10% of the rest is validation. The same 6 speakers appear in training and test (speaker-dependent).
- **Speaker-independent:** test = all recordings of speaker "theo" (500), validation = speaker "yweweler" (500), training = the other 4 speakers (2,000). Harder, and more realistic.

## How to run
```bash
pip install numpy scipy matplotlib scikit-learn
git clone --depth 1 https://github.com/Jakobovski/free-spoken-digit-dataset.git fsdd
python rnn_bptt_lab.py --parts 1 2 3 4 5     # 1 gradient check, 2 training, 3 ablations, 4 figures, 5 tables
```
Total run time is about 7 minutes on one CPU core (a 30-epoch training run takes 3-8 seconds); MFCC extraction takes about a second.

## 1. Numerical gradient check
Every entry of every parameter was compared with a centred finite difference (eps = 1e-5, float64) on a batch of variable-length sequences whose padding contained large random values.

| Readout | Parameter | Max relative error |
|---|---|---|
| last | Wxh / Whh / bh / Why / by | 2.6e-10 / 3.5e-9 / 1.1e-10 / 4.8e-9 / 2.3e-10 |
| mean | Wxh / Whh / bh / Why / by | 2.6e-9 / 1.7e-9 / 3.4e-10 / 4.3e-9 / 7.9e-11 |

Analytic and numerical gradients agree to about 1e-9, and changing the padded frames changes the output by exactly 0.

## 2. Hidden-state evolution
![hidden](figures/p2_hidden_state_evolution.png)

Top: MFCCs of four utterances. Middle: the 64 hidden units over time, sorted by when each peaks; a diagonal "wave" of activity appears, so different units respond at different moments of the word, but most units sit at the saturated ends (+1/-1) of the tanh. Bottom: the network's class probabilities if the output layer is applied to the state at every frame. The model is trained only on the last state, so the true digit (red) jumps to high probability only near the end of the utterance; earlier values are not meaningful predictions.

![pca](figures/p3_hidden_state_pca.png)

In the top-2 PCA plane (left) the trajectories of different words overlap heavily, so two dimensions do not show the dynamics clearly. The final states `h_T` (right) do cluster by digit: digits 0, 1, 3, 5 and 9 are well separated, while 2, 6, 7 and 8 overlap.

## 3. Gradient flow through time
![bptt](figures/p4_bptt_gradient_flow.png)

`||dL/dh_t||` relative to the last step, as a function of the number of frames before the end of the utterance (averaged over 150 test utterances):

| Network | lag 10 | lag 20 | lag 39 |
|---|---|---|---|
| untrained, recurrent weights scaled 0.5 | 2.6e-05 | 9.4e-10 | 1.7e-18 |
| untrained, orthogonal (scale 1.0) | 1.5e-02 | 3.0e-04 | 6.8e-08 |
| untrained, scale 1.5 | 0.33 | 0.12 | 9.4e-03 |
| untrained, scale 2.5 | 6.1 | 33 | 512 |
| trained (official split) | 0.42 | 0.11 | 6.2e-03 |

Gradients vanish when the recurrent weights are small and explode when they are large. The trained network's gradient shrinks by about 9x over 20 frames and about 160x over 39 frames (the median utterance is 31 frames long), so the loss signal reaches the early frames of an utterance only weakly; this limits what the last-state readout can learn from the start of a word.

## 4. Spoken-digit classification
![curves](figures/p5_training_and_confusion.png)

Test accuracy (mean ± std over 5 seeds for the RNNs):

| Model | Official FSDD split | Speaker-independent |
|---|---|---|
| logistic regression, mean + std of MFCCs (no order) | 0.823 | 0.740 |
| logistic regression, 3-segment means (coarse order) | 0.900 | 0.860 |
| basic RNN, last hidden state | 0.916 ± 0.012 | 0.752 ± 0.019 |
| basic RNN, mean of hidden states | **0.960 ± 0.008** | 0.786 ± 0.032 |

- **Order matters:** a classifier that sees only per-utterance statistics gets 0.82, while one that sees three time segments gets 0.90.
- **The basic RNN reaches 0.92** on the official split, and **mean-pooling the hidden states** (so every frame receives gradient directly, which sidesteps the vanishing-gradient problem above) lifts it to 0.96.
- **Across speakers the picture changes:** the RNNs drop to 0.75-0.79 and do **not** beat the simple 3-segment logistic regression (0.86). With only 4 training speakers, a recurrent model overfits speaker-specific characteristics. The official-split numbers are speaker-dependent and overestimate real-world performance. The single test speaker also makes these estimates noisy.

## 5. Ablations (basic RNN, last-hidden readout, 3 seeds, test accuracy)

| Setting | Parameters | Official split | Mean grad norm | Speaker-independent | Mean grad norm |
|---|---|---|---|---|---|
| main: hidden 64, clip 5, lr 3e-3 | 6,474 | 0.913 ± 0.005 | 2.2 | 0.749 ± 0.024 | 2.0 |
| hidden 32 | 2,218 | 0.861 ± 0.013 | 2.4 | 0.671 ± 0.036 | 2.4 |
| hidden 128 | 21,130 | 0.922 ± 0.007 | 2.0 | 0.732 ± 0.015 | 1.9 |
| hidden 256 | 75,018 | 0.926 ± 0.010 | 3.4 | 0.749 ± 0.018 | 2.6 |
| no clipping | 6,474 | 0.917 ± 0.014 | 2.2 | 0.711 ± 0.034 | 2.0 |
| clip at 1 | 6,474 | 0.922 ± 0.004 | 2.3 | 0.719 ± 0.032 | 2.5 |
| lr 1e-2, no clipping | 6,474 | 0.772 ± 0.007 | 81.8 | 0.692 ± 0.062 | 25.5 |
| recurrent weights x2.0, no clipping | 6,474 | 0.422 ± 0.025 | 869 | 0.650 ± 0.011 | 8.3 |
| recurrent weights x0.5 | 6,474 | 0.936 ± 0.004 | 1.8 | 0.703 ± 0.016 | 1.8 |

- **Hidden size:** 32 units is clearly too small (0.86); beyond 64 the gain is small (about +1 point).
- **Clipping:** at the standard setting it makes no measurable difference, because gradient norms stay around 2. When training is made unstable (large learning rate, or recurrent weights that are too large) the mean gradient norm explodes to 80-870 and accuracy collapses to 0.77 and 0.42. I did not run those unstable settings with clipping, so I can't say how much of the loss clipping would recover.
- **Small recurrent weights** (x0.5) worked best on the official split (0.936) but not across speakers; differences of 1-3 points in the speaker-independent column are within noise.

## Limitations
- One held-out test speaker for the speaker-independent protocol, and 3-5 seeds; small differences are not reliable.
- The model is a plain tanh RNN. LSTM/GRU or bidirectional models, which handle long dependencies better, were not part of this task and were not tested.
- Hidden-state figures describe one trained model (official split, seed 0) and the "class probability at each frame" curves are not trained predictions.
- MFCCs are my own NumPy implementation (not compared against a reference library), with silence trimming and cepstral mean subtraction as preprocessing choices.

## Files
- `rnn_bptt_lab.py`: MFCC extraction, RNN + BPTT, gradient check, training, ablations, figures, tables
- `results_tables.md`: all result tables
- `figures/`: the 4 figures used above
