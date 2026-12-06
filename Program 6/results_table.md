## Part 1 - memory task: final accuracy (hidden 32 unless stated; mean of 3 seeds; up to 1000 steps; chance = 0.125)
| Model | params | T=10 | T=20 | T=40 | T=80 | T=160 | T=320 | longest T solved (99%) by all 3 seeds: mean steps |
|---|---|---|---|---|---|---|---|---|
| simple32 | 1,832 | 1.000 | 1.000 | 0.553 | 0.452 | 0.130 | 0.114 | T=20: 66 |
| lstm32 | 6,536 | 1.000 | 1.000 | 0.244 | 0.129 | 0.123 | 0.125 | T=20: 333 |
| gru32 | 5,064 | 1.000 | 1.000 | 0.136 | 0.127 | 0.132 | 0.121 | T=20: 400 |
| lstm32_gate5 | 6,536 | 1.000 | 1.000 | 1.000 | 0.999 | 0.577 | 0.164 | T=80: 133 |
| gru32_gate5 | 5,064 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | T=320: 383 |
| simple128 | 19,592 | 1.000 | 1.000 | 1.000 | 0.360 | 0.269 | 0.313 | T=40: 50 |

## Part 2 - gradient reaching the input at lag 10 / 30 / 59, relative to the last step (untrained, T=60)
| Network | lag 10 | lag 30 | lag 59 |
|---|---|---|---|
| SimpleRNN tanh, orthogonal | 2.72e-01 | 1.88e-02 | 5.75e-04 |
| SimpleRNN tanh, recurrent gain 0.5 | 5.82e-04 | 2.08e-10 | 9.04e-20 |
| SimpleRNN ReLU, gain 1.0 | 3.56e-02 | 1.88e-04 | 2.33e-07 |
| SimpleRNN ReLU, gain 2.0 | 4.54e+01 | 2.72e+06 | 4.44e+13 |
| LSTM (forget bias 1, Keras default) | 1.01e-01 | 3.33e-03 | 3.85e-05 |
| LSTM (forget bias 5) | 3.77e-01 | 6.97e-01 | 7.20e+00 |
| GRU (Keras default) | 5.13e-03 | 6.48e-07 | 2.40e-12 |
| GRU (update-gate bias 5) | 9.29e-01 | 8.11e-01 | 6.74e-01 |

## Part 3 - exploding gradients and clipping (T=40, SGD momentum lr 0.05, 600 steps, 5 seeds)
| Run | diverged (NaN/inf loss) | final accuracy | median grad norm | max grad norm |
|---|---|---|---|---|
| tanh SimpleRNN, no clipping | 0/5 | 0.193 ± 0.052 | 0.82 | 5.94e+01 |
| tanh SimpleRNN, clip norm 1.0 | 0/5 | 0.875 ± 0.102 | 0.79 | 3.30e+02 |
| tanh SimpleRNN, clip value 0.5 | 0/5 | 0.321 ± 0.172 | 0.75 | 2.61e+02 |
| ReLU SimpleRNN (gain 1.4), no clipping | 1/5 | 0.123 ± 0.011 | 0.16 | 8.00e+04 |
| ReLU SimpleRNN (gain 1.4), clip norm 1.0 | 0/5 | 0.122 ± 0.011 | 0.15 | 8.00e+04 |
| LSTM (forget bias 5), no clipping | 0/5 | 0.131 ± 0.007 | 0.31 | 5.98e+00 |

## Part 4 - sentiment classification (test accuracy, mean ± std over 2 seeds; 6 epochs; best-validation checkpoint)
| Model | params | val acc | test acc | s / epoch | best epoch |
|---|---|---|---|---|---|
| SimpleRNN | 583,937 | 0.722 | 0.718 ± 0.002 | 2.8 | 6.0 |
| LSTM | 608,705 | 0.742 | 0.740 ± 0.004 | 3.0 | 2.5 |
| GRU | 600,641 | 0.753 | 0.754 ± 0.017 | 3.2 | 3.5 |
| BiLSTM | 641,793 | 0.744 | 0.742 ± 0.005 | 6.3 | 2.5 |
| BiGRU | 625,665 | 0.757 | 0.735 ± 0.004 | 6.3 | 2.5 |
| Stacked LSTM (2) | 641,729 | 0.743 | 0.731 ± 0.011 | 6.3 | 2.5 |
| Stacked GRU (2) | 625,601 | 0.743 | 0.735 ± 0.008 | 6.3 | 3.0 |
| Stacked BiLSTM (2) | 740,609 | 0.750 | 0.724 ± 0.011 | 12.5 | 4.5 |

## Part 4b - masking and padding side (seed 0)
| Model | masking | padding | val acc | test acc |
|---|---|---|---|---|
| LSTM | True | post | 0.745 | 0.744 |
| LSTM | True | pre | 0.745 | 0.744 |
| LSTM | False | post | 0.697 | 0.681 |
| LSTM | False | pre | 0.760 | 0.755 |
| BiLSTM | True | post | 0.747 | 0.738 |
| BiLSTM | True | pre | 0.747 | 0.738 |
| BiLSTM | False | post | 0.740 | 0.746 |
| BiLSTM | False | pre | 0.748 | 0.748 |

Padding invariance of random-weight models (max change of the logit when the same sentence is padded to 40 vs 70 tokens; 0 = padding has no effect):
| Model | masking on | masking off |
|---|---|---|
| LSTM | 0.0e+00 | 7.6e-03 |
| BiLSTM | 0.0e+00 | 6.8e-03 |
| Stacked LSTM (2) | 0.0e+00 | 2.2e-03 |
| Stacked GRU (2) | 0.0e+00 | 2.1e-06 |
| Stacked BiLSTM (2) | 0.0e+00 | 1.5e-02 |
