## Part 1 - correctness checks
| Check | Value |
|---|---|
| conv_fast_vs_naive_max_abs_err | 7.11e-15 |
| conv_vs_scipy_max_abs_err | 3.55e-15 |
| pool_fast_vs_naive_max_abs_err | 0.00e+00 |
| cnn_gradcheck_max_rel_err | 5.69e-10 |
| conv 4x3x32x32 batch: naive loops vs im2col (s) | 0.076 vs 0.00036 |

### Output size of a conv on 32x32 input: floor((32+2p-k)/s)+1 (verified against the implementation)
| k | stride | pad | output | params/filter (3 ch) |
|---|---|---|---|---|
| 3 | 1 | 0 | 30x30 | 28 |
| 3 | 1 | 1 | 32x32 | 28 |
| 3 | 2 | 0 | 15x15 | 28 |
| 3 | 2 | 1 | 16x16 | 28 |
| 3 | 3 | 0 | 10x10 | 28 |
| 3 | 3 | 1 | 11x11 | 28 |
| 5 | 1 | 0 | 28x28 | 76 |
| 5 | 1 | 2 | 32x32 | 76 |
| 5 | 2 | 0 | 14x14 | 76 |
| 5 | 2 | 2 | 16x16 | 76 |
| 5 | 3 | 0 | 10x10 | 76 |
| 5 | 3 | 2 | 11x11 | 76 |
| 7 | 1 | 0 | 26x26 | 148 |
| 7 | 1 | 3 | 32x32 | 148 |
| 7 | 2 | 0 | 13x13 | 148 |
| 7 | 2 | 3 | 16x16 | 148 |
| 7 | 3 | 0 | 9x9 | 148 |
| 7 | 3 | 3 | 11x11 | 148 |

## Part 2 - first-layer kernel/stride/padding (8 epochs, 6000 train images, 1 seed)
| Config | conv1 output | params | MACs (M) | s/epoch | best val acc | test acc |
|---|---|---|---|---|---|---|
| k=3 s=1 p=1 (base) | 32x32 | 136,874 | 1.75 | 5.0 | 0.545 | 0.541 |
| k=5 s=1 p=2 | 32x32 | 137,642 | 2.54 | 6.9 | 0.543 | 0.525 |
| k=7 s=1 p=3 | 32x32 | 138,794 | 3.72 | 9.6 | 0.543 | 0.539 |
| k=3 s=2 p=1 | 16x16 | 38,570 | 0.44 | 1.4 | 0.519 | 0.504 |
| k=3 s=3 p=1 | 11x11 | 13,994 | 0.18 | 0.6 | 0.448 | 0.436 |
| k=3 s=1 p=0 (valid) | 30x30 | 106,154 | 1.53 | 4.3 | 0.554 | 0.542 |
| k=5 s=1 p=0 (valid) | 28x28 | 106,922 | 1.94 | 5.4 | 0.538 | 0.515 |

## Part 3 - final models (20 epochs, 10000 train images)
| Model | params | train acc | best val acc | test acc |
|---|---|---|---|---|
| CNN | 136,874 | 0.921 | 0.605 | 0.577 |
| MLP (3072-256-10) | 789,258 | 0.870 | 0.448 | 0.426 |

### CNN per-class test accuracy
| Class | accuracy |
|---|---|
| airplane | 0.690 |
| automobile | 0.650 |
| bird | 0.415 |
| cat | 0.300 |
| deer | 0.505 |
| dog | 0.490 |
| frog | 0.725 |
| horse | 0.750 |
| ship | 0.665 |
| truck | 0.580 |
