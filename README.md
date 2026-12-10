# Vision Transformer (ViT) from Scratch with Dynamic Erf (Derf) Normalization

A complete, from-scratch PyTorch implementation of a **Vision Transformer (ViT)** for binary image classification (Cats vs. Dogs), featuring **Dynamic Erf (Derf)**—a normalization-free alternative to standard LayerNorm.

Trained entirely from scratch without pre-trained weights, this model achieves **89% validation accuracy** and a **0.3607 validation loss** over 84,000 training iterations.

---

## Table of Contents
1. [Project Overview](#project-overview)
2. [Key Architectural Features](#key-architectural-features)
3. [Model Specifications & Hyperparameters](#model-specifications--hyperparameters)
4. [Dataset & Augmentation Pipeline](#dataset--augmentation-pipeline)
5. [Training & Optimization Strategy](#training--optimization-strategy)
6. [Results & Evaluation](#results--evaluation)
7. [Installation & Usage](#installation--usage)
8. [Acknowledgments & References](#acknowledgments--references)

---

## Project Overview
Standard Vision Transformers rely heavily on Layer Normalization (`LayerNorm`) to stabilize gradients during training. Inspired by recent research into normalization-free Transformer architectures (*"Stronger Normalization-Free Transformers"*), this repository replaces all `LayerNorm` layers with **Dynamic Erf (Derf)**.

The entire pipeline—from patch embedding and multi-head self-attention to learning rate scheduling, checkpoint resumption, and inference—is implemented cleanly in PyTorch.

---

## Key Architectural Features

### 1. Dynamic Erf (`Derf`) Layer
Instead of computing batch or channel statistics (mean and variance) at runtime, `Derf` applies a learnable, element-wise scaled and shifted Gaussian error function (`torch.erf`):

\[\text{Derf}(x) = \gamma \cdot \text{erf}(\alpha x + s) + \beta\]

Where:
* α (`self.alpha`) is a learnable scalar initialized to `0.5`.
* s (`self.s`) is a learnable shift parameter initialized to `0.0`.
* γ (`self.weight`) and β (`self.bias`) are learnable per-dimension affine parameters.

### 2. Patch Embedding & Positional Encoding
* **Patchification:** Uses a 2D convolution (`nn.Conv2d`) with `kernel_size=8` and `stride=8` to split 128 × 128 RGB images into 256 non-overlapping 8 × 8 patches projected into a 256-dimensional embedding space.
* **CLS Token & Embeddings:** Prepends a learnable `[CLS]` token (1 × 1 × 256) and adds learnable 1D positional embeddings (`nn.Embedding`) across the 257 sequence tokens.

### 3. Pre-Norm Transformer Encoder Blocks
* Built with **6 stacked Transformer blocks** using a Pre-Norm residual structure (`x = x + Attention(Derf(x))`).
* Includes custom **Multi-Head Self-Attention** (4 heads, head dimension 64) and a **Position-wise Feed-Forward Network** with a 4× expansion ratio and `GELU` activation.

---

## Model Specifications & Hyperparameters

| Parameter | Value | Description |
| :--- | :--- | :--- |
| **Total Parameters** | `4,850,460` | ~4.85M trainable parameters |
| **Image Size** | `128 × 128` | Input spatial resolution (RGB) |
| **Patch Size** | `8 × 8` | Yields 256 image patches per frame |
| **Embedding Dimension** | `256` | Hidden representation size (`n_embd`) |
| **Transformer Layers** | `6` | Number of encoder blocks (`n_layers`) |
| **Attention Heads** | `4` | Number of self-attention heads (`n_heads`) |
| **Dropout** | `0.1` | Applied to embeddings, attention, and FFN |
| **Batch Size** | `32` | Number of images per training step |
| **Max Iterations** | `84,000` | Total gradient update steps |

---

## Dataset & Augmentation Pipeline

### Microsoft Kaggle Cats and Dogs Dataset
* Automatically downloads and extracts the official Microsoft archive (`kagglecatsanddogs_5340.zip`, ~25,000 images).
* **Data Sanitization:** Automatically scans and removes corrupted image files and system artifacts (`Cat/666.jpg`, `Dog/11702.jpg`, `Thumbs.db`) using `PIL.Image.verify()` prior to dataset splitting.
* **Train / Validation Split:** Split 90% Training (~22,498 images) and 10% Validation (2,500 images) using a fixed random seed (`42`) for reproducibility.

### Data Augmentation
To prevent overfitting when training a ViT from scratch on a medium-sized dataset, strong regularization and augmentation are applied to the training split:
* `RandomResizedCrop(128, scale=(0.7, 1.0))`
* `RandomHorizontalFlip()`
* `TrivialAugmentWide()`
* ImageNet mean/std normalization (`[0.485, 0.456, 0.406]`, `[0.229, 0.224, 0.225]`)
* `RandomErasing(p=0.5)`

---

## Training & Optimization Strategy
* **Optimizer:** `AdamW` with a peak learning rate of `3e-4` and weight decay of `0.05`.
* **Learning Rate Schedule:** `SequentialLR` combining a `LinearLR` warmup (`start_factor=0.01` over the first `7,500` steps) followed by `CosineAnnealingLR` decaying down to `1e-6`.
* **Loss Function:** Cross-Entropy Loss with **Label Smoothing (`0.1`)** to improve calibration and generalization.
* **Gradient Clipping:** Global norm clipped at `1.0` (`clip_grad_norm_`).
* **Fault-Tolerant Checkpointing:** Evaluates smoothed train/val loss every 100 steps, saves `best_model.pt` whenever validation loss improves, and saves full training state (`checkpoint.pt`) every 1,000 steps for seamless Colab session resumption.

---

## Results & Evaluation

Evaluated on the held-out **2,500-image validation set** using `best_model.pt` (`Best Val Loss: 0.3607`):

```text
              precision    recall  f1-score   support

         Cat       0.90      0.88      0.89      1260
         Dog       0.88      0.90      0.89      1240

    accuracy                           0.89      2500
   macro avg       0.89      0.89      0.89      2500
weighted avg       0.89      0.89      0.89      2500
```

* **Validation Accuracy:** **89.0%**
* **Best Validation Loss:** **0.3607**
* Includes smoothed training/validation loss curves and live URL inference testing on unseen Wikimedia Commons images.

---

## Installation & Usage

### 1. Clone the Repository
```bash
git clone https://github.com shyamganesh555 / VisionTransformer_from_Scratch.git
cd VisionTransformer_from_Scratch
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run Training or Inference
Open `Vision_Transformer_Cat_and_Dogs_scratch.ipynb` in Jupyter Notebook or Google Colab (GPU runtime recommended).

* To **train from scratch**, run all cells sequentially.
* To **run inference only**, ensure `best_model.pt` is in your working directory, instantiate `VisionTransformer`, load the state dictionary, and pass any transformed 128 × 128 image tensor:

```python
model = VisionTransformer(
    img_size=128, patch_size=8, n_embd=256, n_heads=4, n_layers=6, dropout=0.1
).to(device)
model.load_state_dict(torch.load("best_model.pt", map_location=device))
model.eval()
```

---

## Acknowledgments & References
* **An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale** — Dosovitskiy et al. (ICLR 2021)
* **Stronger Normalization-Free Transformers (Dynamic Erf / Derf)** — Normalization-free architecture formulation replacing LayerNorm with learnable `erf` activations
* **Andrej Karpathy (`nanoGPT`)** — Training loop, batch sampling, and checkpointing design inspiration
