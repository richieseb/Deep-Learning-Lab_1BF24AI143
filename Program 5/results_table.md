## Numerical gradient check (float64, centred differences eps=1e-5, variable-length batch; every entry of every parameter checked)
| Readout | Parameter | entries | max relative error | mean relative error |
|---|---|---|---|---|
| last hidden state | Wxh | 30 | 2.64e-10 | 6.78e-11 |
| last hidden state | Whh | 36 | 3.54e-09 | 2.20e-10 |
| last hidden state | bh | 6 | 1.07e-10 | 3.22e-11 |
| last hidden state | Why | 24 | 4.79e-09 | 2.30e-10 |
| last hidden state | by | 4 | 2.26e-10 | 9.39e-11 |
| mean of hidden states | Wxh | 30 | 2.56e-09 | 2.98e-10 |
| mean of hidden states | Whh | 36 | 1.65e-09 | 1.78e-10 |
| mean of hidden states | bh | 6 | 3.42e-10 | 7.70e-11 |
| mean of hidden states | Why | 24 | 4.29e-09 | 3.48e-10 |
| mean of hidden states | by | 4 | 7.94e-11 | 3.30e-11 |

Padding invariance (garbage in padded frames changes the logits by at most): 0.0e+00

Frames per utterance: min 10, median 31, max 181 (12.5 ms hop; 3000 utterances).

## Spoken-digit classification, test accuracy (mean ± std over 5 seeds; 64 hidden units)
| Model | official FSDD split | speaker-independent (test speaker 'theo') |
|---|---|---|
| logistic regression, mean+std of MFCCs (no order) | 0.823 | 0.740 |
| logistic regression, 3-segment means (coarse order) | 0.900 | 0.860 |
| basic RNN, last hidden state | 0.916 ± 0.012 | 0.752 ± 0.019 |
| basic RNN, mean of hidden states | 0.960 ± 0.008 | 0.786 ± 0.032 |

## Ablations of the basic RNN (last-hidden readout; 3 seeds; test accuracy and mean gradient norm before clipping)
| Setting | parameters | official split | grad norm | speaker-independent | grad norm |
|---|---|---|---|---|---|
| main: hidden 64, clip 5, lr 3e-3, orthogonal Whh | 6,474 | 0.913 ± 0.005 | 2.2 | 0.749 ± 0.024 | 2.0 |
| hid32 | 2,218 | 0.861 ± 0.013 | 2.4 | 0.671 ± 0.036 | 2.4 |
| hid128 | 21,130 | 0.922 ± 0.007 | 2.0 | 0.732 ± 0.015 | 1.9 |
| hid256 | 75,018 | 0.926 ± 0.010 | 3.4 | 0.749 ± 0.018 | 2.6 |
| noclip | 6,474 | 0.917 ± 0.014 | 2.2 | 0.711 ± 0.034 | 2.0 |
| clip1 | 6,474 | 0.922 ± 0.004 | 2.3 | 0.719 ± 0.032 | 2.5 |
| lr1e-2_noclip | 6,474 | 0.772 ± 0.007 | 81.8 | 0.692 ± 0.062 | 25.5 |
| whh_scale2.0_noclip | 6,474 | 0.422 ± 0.025 | 869.1 | 0.650 ± 0.011 | 8.3 |
| whh_scale0.5 | 6,474 | 0.936 ± 0.004 | 1.8 | 0.703 ± 0.016 | 1.8 |
