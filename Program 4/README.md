# Program 4: Multi-kernel 1D CNN for AG News, with a Character-Word Fusion Extension

## Aim
1. Build a multi-kernel 1D CNN for AG News topic classification (World, Sports, Business, Sci/Tech) and compare it with a mean-pooled embedding baseline
2. Implement one student-designed extension and evaluate its contribution with an ablation

**Extension:** robustness to spelling errors through **character-word feature fusion**. A word-level model sees a misspelled word ("econmy") as an unknown token. A small character CNN reads each word's letters and produces a word feature that survives small typos; it is concatenated with the word embedding before the multi-kernel CNN. The ablation compares word-only, character-only and fused models, each trained on clean text or with random typo augmentation, on clean and increasingly noisy test sets.

## Implementation
TensorFlow/Keras (CPU). Embeddings are trained from scratch (pretrained vectors could not be downloaded in my environment).

| Item | Choice |
|---|---|
| Data | AG News (title + description). 20,000 random training articles, 2,000 validation articles (disjoint, from the official train set), the full official test set of 7,600 articles |
| Text processing | Lowercase, alphanumeric tokens, up to 40 words per article, vocabulary of the 20,000 most frequent training words (words seen at least twice; unknown words map to one UNK id) |
| Baseline | Embedding(64) -> masked mean over words -> dropout -> Dense(4) |
| Multi-kernel CNN | Embedding(64) -> parallel Conv1D with kernel widths 2, 3, 4, 5 (64 filters each, ReLU) -> global max-pool -> concatenate -> dropout 0.5 -> Dense(4) |
| Character branch | Each word's first 12 letters -> char embedding(16) -> Conv1D(32, width 3) -> max-pool over letters = one 32-d feature per word |
| Fusion | Concatenate word embedding and character feature for every word, then the same multi-kernel CNN |
| Training | Adam 2e-3, batch 128, 5 epochs, best-validation checkpoint, word dropout 0.5 for all models (rate chosen on validation accuracy; same for every model) |
| Typo noise | Each word of 3+ letters is corrupted with probability p by one random edit (swap two adjacent letters, delete, insert or substitute a letter). Test sets at p = 0, 10%, 20%, 30% are generated once and shared by all models. "Typo augmentation" resamples typos (p = 15%) every training epoch |

## How to run
```bash
pip install tensorflow-cpu matplotlib
mkdir -p data && cd data
curl -LO https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/master/data/ag_news_csv/train.csv
curl -LO https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/master/data/ag_news_csv/test.csv
cd ..
python text_cnn_lab.py --parts 1 2 5 3 4     # 1 baseline vs CNN, 2 ablation, 5 second-seed check, 3 figures, 4 tables
```
Results are cached in `outputs/` and each part resumes where it stopped. On one CPU core, Part 1 takes about 1 minute, Part 2 about 15 minutes (the character models are about 6x slower) and Part 5 about 4 minutes.

## 1. Baseline vs multi-kernel CNN
![p1](figures/p1_baseline_vs_cnn.png)

| Model | Parameters | Val acc | Test acc | Test macro-F1 |
|---|---|---|---|---|
| Mean-pooled embedding | 1,280,388 | 0.901 | **0.896** | 0.896 |
| CNN, kernel 3 only | 1,292,740 | 0.893 | 0.894 | 0.894 |
| CNN, kernels 2-3-4-5 | 1,338,756 | 0.895 | 0.892 | 0.892 |

- **The CNN did not beat the baseline** in this setting; the three models are within about half a point (standard error about 0.36 points on 7,600 articles). Multiple kernel widths did not beat a single width either.
- Likely reasons: AG News topics are mostly decided by keywords, which a bag of embeddings captures well; with 20,000 training articles and embeddings learned from scratch, the CNN overfits within 1-3 epochs (about 99% training accuracy while validation peaks early), so its extra ability to use word order does not pay off. The CNN's advantage would need more data or pretrained embeddings, which I could not test here.

## 2. Extension and ablation
![p2](figures/p2_typo_robustness.png)

Test accuracy at different test-time typo rates (seed 0):

| Model | Training | Clean | 10% | 20% | 30% |
|---|---|---|---|---|---|
| mean-pool baseline | clean | 0.896 | 0.896 | 0.890 | 0.879 |
| mean-pool baseline | typo aug | 0.897 | 0.895 | 0.889 | 0.886 |
| word CNN | clean | 0.892 | 0.887 | 0.878 | 0.871 |
| word CNN | typo aug | 0.899 | 0.894 | 0.886 | 0.880 |
| **char-word fusion CNN** | clean | 0.898 | 0.892 | 0.886 | 0.877 |
| char-word fusion CNN | typo aug | 0.892 | 0.887 | 0.882 | 0.868 |
| char-only CNN | clean | 0.728 | 0.720 | 0.703 | 0.691 |
| char-only CNN | typo aug | 0.676 | 0.668 | 0.653 | 0.644 |

Second seed (clean-trained models, 30% typos): word CNN 0.866, fusion CNN 0.874, mean-pool 0.871.

- **Why word-only models degrade:** the fraction of tokens unknown to the word vocabulary rises from 3.3% on clean text to 24% at 30% typos (right panel).
- **Contribution of the fusion:** with clean training, fusion beats the word-only CNN at 30% typos by +0.6 points (seed 0) and +0.8 points (seed 1), and by +0.6 / +0.1 points on clean text. The direction is consistent across both seeds, but the size is close to the noise level, so this is suggestive, not conclusive.
- **Typo augmentation is as good for far less cost:** training the word-only CNN with typo augmentation gives 0.880 at 30% typos (+0.9 over clean training), matching fusion without any extra model. Combining the two did not help (0.868), so the two are not additive here.
- **Character-only model:** it is robust (drops about 4 points from clean to 30% typos) but weak overall (0.73), because letters alone lose word identity at this model size (32k parameters); typo augmentation hurt it.
- **Cost:** the fusion model trains about 6x slower than the word CNN (207 s vs 32 s per run on one CPU core) for a gain of at most a point at high noise.
- **The mean-pool baseline is also robust** (0.879 at 30% typos), because a topic is signalled by many words and a typo only removes some of them: accuracy falls only about 2 points while a quarter of the tokens become unknown.

![cm](figures/p3_confusion.png)

**Conclusion:** the extension gives a small, consistent robustness gain at high typo rates but is not clearly worth its cost compared with simple typo augmentation. This is a modest or negative result for the extension, reported as measured.

## Limitations
- Subset of 20,000 training articles, 5 epochs, one seed for most runs and two seeds only for the key comparison (clean-trained word CNN, fusion CNN and baseline). Gains below about 1 point are within noise.
- Typos are synthetic random edits, not real human spelling errors, and only words of 3+ letters are corrupted.
- No pretrained embeddings; results may differ with GloVe or fastText vectors.
- Word dropout (0.5) was chosen on validation accuracy and applied to every model; other regularisation settings were not explored.

## Files
- `text_cnn_lab.py`: data, models, noise generation, experiments, plots and tables
- `results_tables.md`: all result tables
- `figures/`: the 3 figures used above
