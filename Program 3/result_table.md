## Part 1 - plain vs residual CNN (5000 train images, 8 epochs, Adam 2e-3, 1 seed)
| Network | BN | params | train acc | best val acc | test acc | grad norm first/last conv at init | time (s) |
|---|---|---|---|---|---|---|---|
| plain8 | no | 19,098 | 0.412 | 0.381 | 0.382 | 0.230 | 41 |
| plain8 | yes | 19,458 | 0.530 | 0.469 | 0.472 | 0.566 | 82 |
| res8 | no | 19,786 | 0.460 | 0.417 | 0.426 | 1.299 | 46 |
| res8 | yes | 20,290 | 0.560 | 0.472 | 0.435 | 2.022 | 78 |
| plain20 | no | 67,706 | 0.346 | 0.331 | 0.361 | 0.378 | 164 |
| plain20 | yes | 68,738 | 0.515 | 0.434 | 0.436 | 3.345 | 180 |
| res20 | no | 68,394 | 0.418 | 0.398 | 0.404 | 0.428 | 156 |
| res20 | yes | 69,570 | 0.632 | 0.446 | 0.391 | 0.819 | 184 |

## Part 2 - augmentation (ResNet-8+BN, 16 epochs) and batch-norm robustness (ResNet-8, 6 epochs)
| Setting | train acc | best val acc | test acc |
|---|---|---|---|
| no augmentation | 0.694 | 0.472 | 0.434 |
| flip + shift augmentation | 0.567 | 0.524 | 0.513 |

| Adam learning rate | no BN: best val acc | with BN: best val acc |
|---|---|---|
| 0.002 | 0.398 | 0.445 |
| 0.01 | 0.395 | 0.480 |
| 0.03 | 0.100 | 0.478 |

## Part 3 - MobileNetV2 (ImageNet, 0.35, 96 px): frozen vs partial fine-tuning (12 epochs, flip augmentation, best-val checkpoint)
| Setting | trainable params | n=500 | n=2000 | n=5000 | (test accuracy) |
|---|---|---|---|---|---|
| frozen | 12,810 | 0.620 | 0.697 | 0.737 | |
| ft_last2 | 256,298 | 0.642 | 0.717 | 0.742 | |
| ft_last4 | 315,578 | 0.629 | 0.697 | 0.744 | |

Linear probe sanity check (standardised pooled features + logistic regression, 2000 train images): pretrained weights 0.682 vs random weights 0.230 test accuracy.
From-scratch ResNet-8+BN+aug (5000 images): 0.513 test accuracy.

## Part 4 - Grad-CAM faithfulness on 200 test images
| Model | accuracy | average drop | % confidence increases |
|---|---|---|---|
| scratch ResNet-8 | 0.510 | 0.522 | 0.130 |
| MobileNetV2 frozen | 0.745 | 0.745 | 0.035 |
| MobileNetV2 ft_last4 | 0.765 | 0.778 | 0.015 |
