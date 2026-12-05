# Program 3: Residual CNNs, Batch Norm, Augmentation, Transfer Learning and Grad-CAM

## Aim
1. Implement residual connections and compare plain vs residual CNNs
2. Apply data augmentation and batch normalization
3. With a pretrained lightweight CNN, compare frozen feature extraction with partial fine-tuning on a CIFAR-10 subset
4. Visualize feature maps and Grad-CAM explanations

## Implementation
Written in **TensorFlow/Keras (CPU)**, unlike Programs 1-2 (NumPy): pretrained ImageNet weights and automatic differentiation make this the practical choice. The code has not been run under PyTorch.

| Item | Choice |
|---|---|
| Data | Same class-balanced CIFAR-10 subset as Program 2: 10,000 train / 1,000 val / 2,000 test. Parts 1-2 use the first 5,000 training images |
| From-scratch nets | 3 stages (widths 8-16-32), 2 conv layers per block; plain or residual (identity / 1x1-conv shortcut), with or without batch norm; 8 layers (1 block per stage) and 20 layers (3 blocks per stage) |
| Augmentation | Random horizontal flip + random shift of up to 2 px (reflect fill), applied only during training |
| Pretrained model | MobileNetV2, width 0.35, 96x96 input, ImageNet weights (no classifier), ~0.4M parameters; CIFAR images are resized from 32x32 to 96x96 |
| Transfer settings | **frozen**: only a new head (GAP-Dropout-Dense) trains; **ft_last2**: + blocks 15-16 and the final 1x1 conv; **ft_last4**: + blocks 13-16 and the final 1x1 conv. BatchNorm layers stay in inference mode |
| Transfer protocol | Features at `block_12_add` are cached once for original and flipped training images (flip = augmentation), so fine-tuning only runs the last blocks. Adam (1e-3 head only, 3e-4 fine-tuning), 12 epochs, best-validation checkpoint; test set used only for reporting |
| Grad-CAM | Gradient-weighted class activation maps for the predicted class; target layers: last conv block of the scratch ResNet (8x8) and `block_13_expand_relu` of MobileNetV2 (6x6) |

## How to run
```bash
pip install tensorflow-cpu matplotlib scikit-learn pillow
# 1. data: reuse Program 2's subset cache (written by `python cnn_lab.py --parts 1`)
mkdir -p .cache && cp ../02_cnn_cifar10_numpy_hf/.cache/cifar_subset.npz .cache/
# 2. pretrained weights (MobileNetV2 0.35 / 96 px, ImageNet, no top)
mkdir -p weights && curl -L -o weights/mnv2_035_96.h5 \
  https://github.com/JonathanCMitchell/mobilenet_v2_keras/releases/download/v1.1/mobilenet_v2_weights_tf_dim_ordering_tf_kernels_0.35_96_no_top.h5
python program3_lab.py --parts 1 2 3 4a 4 5
```
Parts: 1 plain vs residual, 2 augmentation and BN robustness, 3 transfer learning, 4a trains the scratch model to explain, 4 feature maps and Grad-CAM, 5 tables. Results are cached in `outputs/` and each part resumes where it stopped. On one CPU core, Part 1 takes about 15 min, Part 2 about 12 min, Part 3 about 5 min, Parts 4a + 4 about 4 min. The pretrained weights come from the file downloaded in step 2, so no Hugging Face or Google access is needed.

## 1. Plain vs residual, with and without batch norm
![p1](figures/p1_plain_vs_residual.png)

5,000 train images, 8 epochs, Adam 2e-3, single seed:

| Network | BN | params | train acc | test acc |
|---|---|---|---|---|
| plain-8 | no | 19,098 | 0.412 | 0.382 |
| plain-8 | yes | 19,458 | 0.530 | 0.472 |
| residual-8 | no | 19,786 | 0.460 | 0.426 |
| residual-8 | yes | 20,290 | 0.560 | 0.435 |
| plain-20 | no | 67,706 | 0.346 | 0.361 |
| plain-20 | yes | 68,738 | 0.515 | 0.436 |
| residual-20 | no | 68,394 | 0.418 | 0.404 |
| residual-20 | yes | 69,570 | 0.632 | 0.391 |

- **Batch norm** helps the plain nets most (+9 points at 8 layers, +7 at 20).
- **Residual connections** help without BN (+4 points at both depths). With BN they make the network fit the training set faster (residual-20: 0.63 vs 0.52 train accuracy) but do not generalize better here.
- 20-layer nets are not better than 8-layer ones at this data size and training budget. This study does not reproduce the textbook "very deep plain nets fail" result; that would need deeper nets and longer training.
- The ratio of first-layer to last-layer gradient norm at initialization is larger for residual-8 than plain-8 without BN (1.30 vs 0.23), but nearly equal at 20 layers (0.43 vs 0.38), so this evidence is mixed.

## 2. Augmentation and batch-norm robustness
![p2](figures/p2_augmentation_bn.png)

- **Augmentation** (residual-8 + BN, 16 epochs): test accuracy 0.434 -> **0.513** (+8 points), while training accuracy falls from 0.694 to 0.567, which is the sign of reduced overfitting.
- **Batch norm and learning rate** (residual-8, Adam, 6 epochs, best validation accuracy):

| Learning rate | no BN | with BN |
|---|---|---|
| 0.002 | 0.398 | 0.445 |
| 0.01 | 0.395 | 0.480 |
| 0.03 | 0.100 (diverged) | 0.478 |

BN keeps training stable at a learning rate 15x larger, where the net without BN fails.

## 3. Pretrained MobileNetV2: frozen vs partial fine-tuning
![p3](figures/p3_transfer_frozen_vs_finetune.png)

Test accuracy by number of training images:

| Setting | trainable params | n=500 | n=2000 | n=5000 |
|---|---|---|---|---|
| frozen (head only) | 12,810 | 0.620 | 0.697 | 0.737 |
| fine-tune last 2 blocks | 256,298 | 0.642 | 0.717 | 0.742 |
| fine-tune last 4 blocks | 315,578 | 0.629 | 0.697 | 0.744 |
| *scratch ResNet-8+BN+aug* | 20,290 | | | 0.513 |

- **Pretraining is the big effect:** frozen ImageNet features beat the best from-scratch network by 22 points (0.737 vs 0.513) with 12.8k trainable parameters.
- **Fine-tuning adds little** here: +0.5 to +2 points, which is within noise (standard error about 1.1 points on 2,000 test images, single seed). The fine-tuned nets overfit (about 93% training accuracy vs about 75% validation) and their validation curves are noisy.
- **Sanity check that the pretrained weights carry information:** a standardised linear probe on 2,000 images reaches 0.682 with pretrained weights vs 0.230 with random weights.

## 4. Feature maps and Grad-CAM
![gradcam](figures/p4_gradcam.png)
![fm1](figures/p4_featuremaps_resnet.png)
![fm2](figures/p4_featuremaps_mobilenet.png)

- **Feature maps:** early layers respond to edges and the object's silhouette at high resolution; deeper layers become coarser and more abstract (MobileNetV2: 48x48 -> 3x3).
- **Grad-CAM:** the pretrained models focus on class-typical parts (truck wheels, animal heads and bodies) more compactly than the scratch ResNet, whose maps are blobby. For the tiny airplane image, the fine-tuned model is correct but its heat-map highlights the sky corners, suggesting it uses background context. Heat-maps are coarse (6x6 and 8x8 grids upsampled).
- I also computed the "average drop" in confidence when an image is multiplied by its heat-map on 200 test images (0.52 scratch, 0.75 frozen, 0.78 fine-tuned; see `results_tables.md`). These numbers are **not comparable across models**, because masking creates out-of-distribution images and the masking baseline differs by model, so I draw no conclusion from them.

## Limitations
- Single seed, a 5,000-image training subset and short training: differences of 1-3 points are not reliable. Test accuracy for Part 1 is at the final epoch; for Part 3 it is at the best-validation epoch, which favours noisy curves slightly.
- Learning rates were not tuned per setting. MobileNetV2 is a very small variant (0.35 width, 96 px), so absolute accuracy is below what a larger pretrained model would achieve.
- Grad-CAM is a qualitative tool; heat-maps are sensitive to the chosen layer and resolution.

## Files
- `program3_lab.py`: all experiments, plots and tables
- `results_tables.md`: all result tables
- `figures/`: the 6 figures used above
