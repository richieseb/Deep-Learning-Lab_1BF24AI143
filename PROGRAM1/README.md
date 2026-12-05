# Program 1: Gradient Descent, Optimizers, Regularization and Residual MLPs on Fashion-MNIST

## Aim
Study how training choices affect an MLP on a small Fashion-MNIST subset:

1. Batch, stochastic and mini-batch gradient descent
2. Momentum-based and adaptive optimizers with constant and scheduled learning rates
3. Overfitting, and the effect of dropout, L2 regularization, data augmentation and early stopping
4. Plain vs residual MLPs under controlled training conditions

## Implementation
Everything is written from scratch in **NumPy** (no deep-learning framework): the MLP with manual back-propagation, the optimizers, learning-rate schedules, dropout, L2, augmentation, early stopping and residual blocks. Back-propagation was verified against numerical gradients (relative error about 1e-8 for the plain MLP, 1e-9 median for the residual MLP).

| Item | Choice |
|---|---|
| Data | Class-balanced subset of Fashion-MNIST: 2000 train / 1000 validation / 2000 test |
| Optimizers | SGD, Momentum, Nesterov, Adagrad, RMSprop, Adam |
| Schedules | Constant, step decay (x0.3 every third of training), cosine |
| Regularization | Dropout (0.2, 0.5), L2 (1e-4, 1e-3), augmentation (random shift of up to 2 px + horizontal flip), early stopping (patience 10 on validation loss, best weights restored) |
| Residual block | `h <- h + dropout(relu(Wh + b))`, branch weights scaled by 1/sqrt(depth) |
| Protocol | Hyperparameters chosen on validation only; test used only for reporting. Same data, initial weights and batch order for every comparison; 3 seeds (mean +/- std) |

## How to run
```bash
pip install -r ../requirements.txt     # numpy, matplotlib
python optimizers_lab.py --parts 1 2 3 4 5
```
Fashion-MNIST is downloaded automatically on first run. Parts can be run separately (1: GD variants, 2: optimizers, 3: regularization, 4: residual, 5: tables). A full run takes about 6 minutes on one CPU core. Outputs are written to `outputs/`. The file uses `# %%` cell markers, so it also opens as a notebook in VS Code, or via `jupytext --to ipynb optimizers_lab.py`.

## Results

### 1. Batch vs stochastic vs mini-batch GD
![linear](figures/p1a_gd_variants_linear.png)
![mlp](figures/p1b_gd_variants_mlp.png)

- On linear regression all three reach w ~ 2, b ~ -1. Batch GD makes 1 update per epoch, mini-batch (B=16) 13 and SGD (B=1) 200.
- On the MLP (10 epochs): batch GD 0.676 validation accuracy, SGD 0.782 (2.7 s), mini-batch 0.790 (0.1 s). Mini-batch gives the best accuracy/time trade-off.

### 2. Optimizers x learning-rate schedules
![curves](figures/p2_optimizer_curves.png)
![heatmap](figures/p2_test_acc_heatmap.png)

- Test accuracy is 0.805-0.816 for every combination, about the size of the seed noise, so no optimizer or schedule is clearly best on accuracy.
- Training loss differs clearly: Nesterov (0.004) and Adam (0.026) with a constant rate fit the data fastest; plain SGD ends near 0.08. Decayed schedules end with higher training loss than constant rates and do not change test accuracy.

### 3. Overfitting and regularization
![overfit](figures/p3_overfitting_curves.png)
![acc](figures/p3_test_accuracy.png)

- The baseline reaches 100% training accuracy; validation loss is lowest at epoch ~4 and then rises from about 0.57 to 1.22.
- Dropout 0.5, L2, augmentation and their combination keep validation loss from rising (down to 0.56 for the combination) and shrink the train-validation gap (0.166 to 0.047), but do not raise test accuracy (baseline 0.818, combination 0.799). Augmentation costs about 2 points on this small MLP.
- Early stopping on validation loss halts at epoch ~14 (best epoch ~4) with 0.805 test accuracy, lower than the unstopped baseline, because accuracy keeps improving after loss starts to rise.

### 4. Plain vs residual MLP
![resnet](figures/p4_plain_vs_residual.png)

- With Adam, residual MLPs reach lower training loss at every depth (24 blocks: 0.085 vs 0.293) and higher test accuracy at 24 blocks (0.804 vs 0.787); differences at 2-12 blocks are small.
- With SGD+momentum at a fixed learning rate (0.005), the 24-block residual net trains poorly (test 0.610). A follow-up check showed a smaller learning rate (0.001) recovers it, so this reflects untuned learning rate, not a flaw of residual connections.

Full tables are in [`results_tables.md`](results_tables.md).

## Limitations
- Small subset and only 3 seeds: most test-accuracy differences are within noise.
- Learning rates were tuned on the constant schedule only, and the SGD+momentum residual runs used one learning rate for every depth.

## Files
- `optimizers_lab.py`: all experiments, plots and tables
- `results_tables.md`: all result tables
- `figures/`: plots used above
