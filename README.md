# Retinal Vessel Segmentation with Domain Shift Analysis

> Code accompanying the paper submitted to **ICDIP 2026**
> *Optimizing multi-dimensional retinal segmentation: a performance-practicality analysis*

## Overview

This repository benchmarks three deep learning architectures — **UNet**, **SegNet**, and **DeepLabV3** — for retinal blood vessel segmentation on fundus images. The core research question is **domain shift**: how much does segmentation performance degrade when a model trained on one retinal dataset is tested on a different one?

Experiments are conducted across two public benchmark datasets (DRIVE and STARE) in six training/testing combinations, measuring both in-domain and cross-domain performance.

---

## Datasets

| Dataset | Images | Split used |
|---------|--------|------------|
| [DRIVE](https://drive.grand-challenge.org/) | 40 fundus images | train / val / test |
| [STARE](https://cecas.clemson.edu/~ahoover/stare/) | 20 annotated images | train / val / test |
| DRIVE+STARE (combined) | 60 images | train / val / test |

Place each dataset in the corresponding folder under the project root:

```
DRIVE_color_ttv/
  train/  image/  mask/
  val/    image/  mask/
  test/   image/  mask/
STARE_color_ttv/
  train/  image/  mask/
  val/    image/  mask/
  test/   image/  mask/
DRIVE+STARE_color_ttv/
  train/  image/  mask/
  val/    image/  mask/
  test/   image/  mask/
```

---

## Models

### UNet
A deep encoder-decoder with 5 down-sampling stages (64 → 128 → 256 → 512 → 1024 → 2048 bottleneck) and symmetric skip connections. **138 M parameters.**

### SegNet
VGG16-based encoder-decoder that reuses max-pooling indices for upsampling. **29 M parameters.**

### DeepLabV3 (ResNet50)
Atrous Spatial Pyramid Pooling (ASPP) on a pretrained ResNet50 backbone with output stride 16. **42 M parameters.**

---

## Preprocessing Pipeline

All models share the same input pipeline:

1. **Resize** to 512 × 512
2. **CLAHE** applied to the L channel in LAB color space (clip limit 2.0, tile 8×8) — enhances local contrast without color distortion
3. Convert to RGB and normalize to \[0, 1\]
4. **Data augmentation** (training only): random horizontal/vertical flip, random rotation ±15°

---

## Training Details

| Setting | Value |
|---------|-------|
| Input size | 512 × 512 |
| Batch size | 8 |
| Optimizer | Adam (lr = 1e-4) |
| Loss | BCE + Dice |
| Max epochs | 1,000 |
| Early stopping patience | 50 epochs |
| Model selection | Best val Dice with `\|train_dice − val_dice\| < 0.02` |
| Threshold | 0.5 |
| Random seed | 42 |

---

## Results — Domain Shift Benchmark

Format: `train_model_test` — e.g., `DRIVE_unet_STARE` means UNet trained on DRIVE, tested on STARE.

| Model config | Dice | IoU | Recall | Precision | Specificity | Accuracy |
|---|---|---|---|---|---|---|
| DRIVE_segnet_DRIVE | 0.7322 | 0.5813 | 0.7472 | 0.7217 | 0.9739 | 0.9542 |
| DRIVE_unet_DRIVE | 0.7710 | 0.6304 | 0.7734 | 0.7739 | 0.9796 | 0.9616 |
| DRIVE_deeplab_DRIVE | 0.3166 | 0.1895 | 0.4357 | 0.2767 | 0.8792 | 0.8407 |
| DRIVE_segnet_STARE | 0.4559 | 0.3075 | 0.3618 | 0.6767 | 0.9838 | 0.9274 |
| DRIVE_unet_STARE | 0.3761 | 0.2452 | 0.2780 | 0.6304 | 0.9876 | 0.9231 |
| DRIVE_deeplab_STARE | 0.1035 | 0.0572 | 0.0857 | 0.3734 | 0.9746 | 0.8918 |
| STARE_segnet_STARE | 0.6162 | 0.4500 | 0.6334 | 0.6206 | 0.9619 | 0.9306 |
| STARE_unet_STARE | 0.6105 | 0.4437 | 0.6143 | 0.6253 | 0.9642 | 0.9309 |
| STARE_deeplab_STARE | 0.4606 | 0.3022 | 0.4999 | 0.4427 | 0.9359 | 0.8956 |
| STARE_segnet_DRIVE | 0.6745 | 0.5100 | 0.6805 | 0.6729 | 0.9694 | 0.9445 |
| STARE_unet_DRIVE | 0.6354 | 0.4667 | 0.6181 | 0.6593 | 0.9707 | 0.9403 |
| STARE_deeplab_DRIVE | 0.4367 | 0.2799 | 0.4565 | 0.4254 | 0.9435 | 0.9016 |
| DRIVE+STARE_segnet_DRIVE | 0.7412 | 0.5895 | 0.7810 | 0.7069 | 0.9702 | 0.9541 |
| **DRIVE+STARE_unet_DRIVE** | **0.7839** | **0.6458** | **0.7903** | **0.7790** | 0.9793 | 0.9632 |
| DRIVE+STARE_deeplab_DRIVE | 0.4833 | 0.3192 | 0.5330 | 0.4448 | 0.9373 | 0.9035 |
| DRIVE+STARE_segnet_STARE | 0.6139 | 0.4477 | 0.6373 | 0.6143 | 0.9605 | 0.9294 |
| DRIVE+STARE_unet_STARE | 0.6102 | 0.4436 | 0.6240 | 0.6180 | 0.9623 | 0.9298 |
| DRIVE+STARE_deeplab_STARE | 0.4518 | 0.2944 | 0.4701 | 0.4556 | 0.9425 | 0.8984 |

**Key findings:**
- UNet achieves the highest in-domain Dice on DRIVE (0.7710) and the best overall Dice with combined training (0.7839).
- All models show severe cross-domain degradation — e.g., UNet Dice drops from 0.7710 to 0.3761 when trained on DRIVE and tested on STARE.
- Combined (DRIVE+STARE) training consistently improves cross-domain robustness.
- DeepLabV3 underperforms SegNet and UNet in this low-data regime.

---

## File Structure

```
├── unet.py                  # UNet training script
├── segnet_nogray.py         # SegNet training script
├── deeplab.py               # DeepLabV3 training script
├── predict/
│   ├── unet_predict.py      # UNet inference
│   ├── segnet_predict.py    # SegNet inference
│   └── deeplab_predict.py   # DeepLabV3 inference
├── DRIVE_color_ttv/         # DRIVE dataset (train/val/test)
├── STARE_color_ttv/         # STARE dataset (train/val/test)
├── DRIVE+STARE_color_ttv/   # Combined dataset
├── DRIVE_test_8/            # DRIVE cross-domain test set
├── STARE_test_20/           # STARE cross-domain test set
├── final_test/              # Final evaluation set
├── domain_shift.csv         # Full benchmark results
├── ICBDA_final.xlsx         # Summary result table
└── ICBDA_train.xlsx         # Per-run training logs
```

---

## Requirements

```
torch
torchvision
opencv-python
numpy
matplotlib
pandas
```

Install with:
```bash
pip install torch torchvision opencv-python numpy matplotlib pandas
```

---

## Usage

**Training:**
```bash
# Edit DATASET_PATH and MODEL_SAVE_PATH at the top of each script first
python unet.py
python segnet_nogray.py
python deeplab.py
```

**Inference:**
```bash
python predict/unet_predict.py
python predict/segnet_predict.py
python predict/deeplab_predict.py
```

---

## Citation

If you use this code, please cite the corresponding ICDIP paper.
