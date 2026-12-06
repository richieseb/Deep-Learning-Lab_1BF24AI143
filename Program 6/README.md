# Program 6: SimpleRNN vs LSTM vs GRU: Memory, Gradients, Clipping, and Stacked/Bidirectional Sentiment Models

## Aim
1. Compare SimpleRNN, LSTM and GRU on a synthetic memory task
2. Investigate vanishing/exploding gradients and gradient clipping
3. Extend a sentiment classifier to stacked and bidirectional recurrent layers, with masking for padded sequences
4. Compare performance, parameter count and training time

## Implementation
TensorFlow/Keras (CPU). Training loops for Parts 1-3 are custom (`tf.GradientTape`) so gradient norms can be recorded and clipping controlled.

| Item | Choice |
|---|---|
| Memory task | A sequence of length T over 8 "key" and 8 "distractor" symbols (one-hot). Position 0 holds a key; every other position is a random distractor. The label is that key (chance 12.5%). Fresh random data every step, hidden size 32, Adam 3e-3 with global-norm clipping 1.0, up to 1,000 steps (stops early at 99% held-out accuracy), 3 seeds |
| Gate-bias variants | `gate5`: LSTM forget-gate bias / GRU update-gate bias initialised to 5 (Keras default is 1 for the LSTM forget gate and 0 for the GRU update gate), so the gate starts out keeping its memory |
| Gradient flow | Untrained networks, T=60: norm of dL/dx_t (gradient reaching the input t steps back, loss at the last step), relative to the last step |
| Clipping study | T=40, SGD with momentum (lr 0.05), 600 steps, 5 seeds; none vs global-norm 1.0 vs value 0.5 |
| Sentiment data | Rotten Tomatoes movie-review sentences (5,331 positive / 5,331 negative), random 80/10/10 split (1,067 test sentences), 40 tokens max, words seen at least twice |
| Sentiment models | Embedding(64, from scratch) -> recurrent block (64 units per layer) -> dropout 0.4 -> Dense(1). Adam 2e-3, 6 epochs, best-validation checkpoint, 2 seeds |
| Masking | The padding mask (token id 0) is passed **explicitly** to every recurrent layer (see section 5) |

## How to run
```bash
pip install tensorflow-cpu matplotlib
mkdir -p data && cd data
curl -LO https://raw.githubusercontent.com/dennybritz/cnn-text-classification-tf/master/data/rt-polaritydata/rt-polarity.pos
curl -LO https://raw.githubusercontent.com/dennybritz/cnn-text-classification-tf/master/data/rt-polaritydata/rt-polarity.neg
cd ..
python rnn_gated_lab.py --parts 1 2 3 4 4b 5   # 1 memory, 2 gradient flow, 3 clipping, 4 sentiment, 4b masking, 5 figures + tables
```
Results are cached in `outputs/` and long parts resume where they stopped. On one CPU core Part 1 takes about 15 minutes, Part 4 about 7 minutes, the rest about 5 minutes in total.

## 1. Memory task
![memory](figures/p1_memory_and_gradients.png)

Final held-out accuracy (mean of 3 seeds; chance = 0.125):

| Model | Parameters | T=10 | T=20 | T=40 | T=80 | T=160 | T=320 |
|---|---|---|---|---|---|---|---|
| SimpleRNN (32) | 1,832 | 1.00 | 1.00 | 0.55 | 0.45 | 0.13 | 0.11 |
| LSTM (32), Keras defaults | 6,536 | 1.00 | 1.00 | 0.24 | 0.13 | 0.12 | 0.13 |
| GRU (32), Keras defaults | 5,064 | 1.00 | 1.00 | 0.14 | 0.13 | 0.13 | 0.12 |
| LSTM (32), forget bias 5 | 6,536 | 1.00 | 1.00 | 1.00 | 1.00 | 0.58 | 0.16 |
| GRU (32), update bias 5 | 5,064 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | **1.00** |
| SimpleRNN (128), more parameters | 19,592 | 1.00 | 1.00 | 1.00 | 0.36 | 0.27 | 0.31 |

- **Everything solves short delays (T up to 20).** The SimpleRNN is also the cheapest and fastest to learn them (about 66 steps vs 330-400 for default LSTM/GRU at T=20).
- **With Keras defaults, LSTM and GRU fail from T=40 on**, worse than the SimpleRNN, within 1,000 steps (a longer 2,000-step run of one seed also failed). The SimpleRNN is seed-dependent: at T=40 one of 3 seeds solved it (1.00, 0.52, 0.14), at T=80 one of 3.
- **Gating helps only when the gate starts out keeping memory.** With the memory-gate bias set to 5, the GRU solved T=320 in all 3 seeds and the LSTM solved up to T=80 reliably (T=160: 1 of 3 seeds fully, 0.58 on average; T=320: failed). A default LSTM forget gate keeps about 73% of its memory per step (sigmoid(1)), which leaves about 4e-6 of the first symbol after 40 steps.
- **It is not just capacity:** the SimpleRNN with 128 units (more parameters than the LSTM) solves T=40 but not longer delays.

## 2. Vanishing and exploding gradients
Gradient reaching the input t steps before the end, relative to the last step (untrained, T=60):

| Network | lag 10 | lag 30 | lag 59 |
|---|---|---|---|
| SimpleRNN tanh, orthogonal | 2.7e-01 | 1.9e-02 | 5.8e-04 |
| SimpleRNN tanh, recurrent gain 0.5 | 5.8e-04 | 2.1e-10 | 9.0e-20 |
| SimpleRNN ReLU, gain 1.0 | 3.6e-02 | 1.9e-04 | 2.3e-07 |
| SimpleRNN ReLU, gain 2.0 | 45 | 2.7e+06 | 4.4e+13 |
| LSTM, Keras default (forget bias 1) | 1.0e-01 | 3.3e-03 | 3.9e-05 |
| LSTM, forget bias 5 | 0.38 | 0.70 | 7.2 |
| GRU, Keras default | 5.1e-03 | 6.5e-07 | 2.4e-12 |
| GRU, update-gate bias 5 | 0.93 | 0.81 | 0.67 |

Small recurrent weights make the gradient vanish exponentially, large ones make it explode (ReLU, gain 2.0). The default gated cells still lose most of the gradient over 60 steps (the default GRU is worse than the tanh SimpleRNN); with the memory gate initialised near 1 the gradient is carried across the whole sequence, which matches the memory-task results.

## 3. Gradient clipping
![clip](figures/p2_clipping.png)

T=40, SGD with momentum lr 0.05, 5 seeds (final accuracy; chance 0.125):

| Run | Diverged (NaN) | Final accuracy | Median / max gradient norm |
|---|---|---|---|
| tanh SimpleRNN, no clipping | 0/5 | 0.19 ± 0.05 | 0.82 / 59 |
| tanh SimpleRNN, clip global norm 1.0 | 0/5 | **0.88 ± 0.10** | 0.79 / 330 |
| tanh SimpleRNN, clip value 0.5 | 0/5 | 0.32 ± 0.17 | 0.75 / 260 |
| ReLU SimpleRNN (gain 1.4), no clipping | 1/5 | 0.12 | - / 8e4 |
| ReLU SimpleRNN (gain 1.4), clip norm 1.0 | 0/5 | 0.12 | 0.15 / 8e4 |
| LSTM (forget bias 5), no clipping | 0/5 | 0.13 | 0.31 / 6 |

- Gradient norms are usually around 1 but occasionally spike by two orders of magnitude. **Global-norm clipping turned a failing run (0.19) into a mostly successful one (0.88)**, and was much better than value clipping.
- Clipping **prevents divergence but does not fix a network whose forward pass explodes**: the ReLU network (gain 1.4) stopped producing NaNs with clipping but did not learn either.
- The LSTM control had stable gradients (max norm 6) but did not learn in 600 steps of plain SGD at this learning rate, so it is not a successful baseline here.
- I chose this regime after trying a few SGD learning rates: at lr 0.2, clipping did not help. The benefit is therefore specific to a learning rate that is high enough to hit gradient spikes but not so high that training is hopeless.

## 4. Sentiment classification: stacked and bidirectional models
![sent](figures/p3_sentiment_comparison.png)

Test accuracy (mean ± std over 2 seeds; 1,067 test sentences, so the standard error of one accuracy is about 1.3 points):

| Model | Parameters | Test accuracy | Seconds / epoch |
|---|---|---|---|
| SimpleRNN | 583,937 | 0.718 ± 0.002 | 2.8 |
| LSTM | 608,705 | 0.740 ± 0.004 | 3.0 |
| GRU | 600,641 | **0.754 ± 0.017** | 3.2 |
| BiLSTM | 641,793 | 0.742 ± 0.005 | 6.3 |
| BiGRU | 625,665 | 0.735 ± 0.004 | 6.3 |
| Stacked LSTM (2 layers) | 641,729 | 0.731 ± 0.011 | 6.3 |
| Stacked GRU (2 layers) | 625,601 | 0.735 ± 0.008 | 6.3 |
| Stacked BiLSTM (2 layers) | 740,609 | 0.724 ± 0.011 | 12.5 |

- **Extra depth or direction did not help here.** All gated models are within about 3 points of each other (about the noise level); the best result is the plain single-layer GRU. Bidirectional and stacked variants cost 2x (and the stacked bidirectional LSTM 4x) the training time per epoch for no accuracy gain.
- **Parameter counts barely differ** (584k to 741k) because 575k of them are the word embedding (8,994 words x 64); recurrent layers add only 9k-165k.
- The SimpleRNN is the weakest (0.718), the gated cells about 2-4 points better.
- All models overfit quickly (best validation epoch 2.5-4.5 of 6), because embeddings are trained from scratch on 8.5k sentences; with pretrained embeddings or more data, deeper models might behave differently.

## 5. Masking padded sequences
Padding positions (token id 0) must not influence the result. Keras' automatic mask propagation (`mask_zero=True`) worked for single-layer models, but a padding-invariance test showed it did **not** reach the second recurrent layer of stacked models (the logit changed by about 1e-2 when only the amount of padding changed). I therefore pass the mask explicitly to every recurrent layer. Max change of the logit when the same sentence is padded to 40 vs 70 tokens (random-weight models, output layer amplified):

| Model | masking on | masking off |
|---|---|---|
| LSTM | 0 | 7.6e-03 |
| BiLSTM | 0 | 6.8e-03 |
| Stacked LSTM | 0 | 2.2e-03 |
| Stacked BiLSTM | 0 | 1.5e-02 |
| Stacked GRU | 0 | 2.1e-06 |

Effect on accuracy (seed 0, one run each; about 1.3 points of noise):

| Model | masking | padding side | Test accuracy |
|---|---|---|---|
| LSTM | on | post or pre | 0.744 (identical) |
| LSTM | off | post | 0.681 |
| LSTM | off | pre | 0.755 |
| BiLSTM | on | post or pre | 0.738 (identical) |
| BiLSTM | off | post | 0.746 |
| BiLSTM | off | pre | 0.748 |

Without masking, a unidirectional LSTM with post-padding loses about 6 points (the final state is computed after many padding steps). Pre-padding avoids the problem because the real words sit next to the final state, and the bidirectional model is robust either way; with masking, results do not depend on padding at all. The differences between masked and unmasked BiLSTM are within noise.

## Limitations
- One sentiment dataset of 10.7k short sentences, a single random split, 2 seeds and 6 epochs; differences of about 2 points are not reliable.
- The memory task is synthetic and the gate bias value (5) was tried but not tuned; only hidden size 32 (plus one 128-unit control) and up to 1,000 training steps were used.
- The clipping regime was selected after exploring a few settings (see section 3).
- Embeddings are trained from scratch (no pretrained vectors).

## Files
- `rnn_gated_lab.py`: all experiments, figures and tables
- `results_tables.md`: all result tables
- `figures/`: the 3 figures used above
