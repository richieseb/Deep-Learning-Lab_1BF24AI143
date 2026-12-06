## Part 1 - baseline vs CNN (20,000 train articles, 7,600 test, 5 epochs, 1 seed)
| Model | params | val acc | test acc | test macro-F1 |
|---|---|---|---|---|
| mean_pool | 1,280,388 | 0.901 | 0.896 | 0.896 |
| cnn_word_k3 | 1,292,740 | 0.893 | 0.894 | 0.894 |
| cnn_word_k2345 | 1,338,756 | 0.895 | 0.892 | 0.892 |

## Part 2 - extension ablation: test accuracy at different test-time typo rates
| Model | training | params | clean | 10% | 20% | 30% | avg over noisy |
|---|---|---|---|---|---|---|---|
| cnn_char | clean | 32,116 | 0.728 | 0.720 | 0.703 | 0.691 | 0.705 |
| cnn_char | typo | 32,116 | 0.676 | 0.668 | 0.653 | 0.644 | 0.655 |
| cnn_fusion | clean | 1,369,588 | 0.898 | 0.892 | 0.886 | 0.877 | 0.885 |
| cnn_fusion | typo | 1,369,588 | 0.892 | 0.887 | 0.882 | 0.868 | 0.879 |
| cnn_word | clean | 1,338,756 | 0.892 | 0.887 | 0.878 | 0.871 | 0.879 |
| cnn_word | typo | 1,338,756 | 0.899 | 0.894 | 0.886 | 0.880 | 0.887 |
| mean_pool | clean | 1,280,388 | 0.896 | 0.896 | 0.890 | 0.879 | 0.888 |
| mean_pool | typo | 1,280,388 | 0.897 | 0.895 | 0.889 | 0.886 | 0.890 |

## Seed check (seed 0 and seed 1, trained on clean text): test accuracy
| Model | seed | clean | 10% | 20% | 30% |
|---|---|---|---|---|---|
| cnn_word | 0 | 0.892 | 0.887 | 0.878 | 0.871 |
| cnn_word | 1 | 0.891 | 0.886 | 0.880 | 0.866 |
| cnn_fusion | 0 | 0.898 | 0.892 | 0.886 | 0.877 |
| cnn_fusion | 1 | 0.892 | 0.885 | 0.881 | 0.874 |
| mean_pool | 0 | 0.896 | 0.896 | 0.890 | 0.879 |
| mean_pool | 1 | 0.899 | 0.895 | 0.889 | 0.871 |

Fraction of tokens that are unknown to the word vocabulary: 0% typos -> 0.033, 10% typos -> 0.102, 20% typos -> 0.171, 30% typos -> 0.242
