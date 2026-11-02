<div align="center">

# Quantum-ViT-LLM

**Quantum-Enhanced Vision Transformer with LLM Fusion for Explainable Medical Image Diagnosis**

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-orange?logo=pytorch)
![PennyLane](https://img.shields.io/badge/PennyLane-0.35-blueviolet)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

*Mogulluri Karthikeya Venkata Raghava · Upendra Surya Narayana Jonnalagadda · Amritpal Singh*
*Lovely Professional University, Punjab, India*

</div>

---

## Overview

This repository contains the full implementation for the paper:

> **"Quantum-Enhanced Vision Transformer with LLM Fusion for Explainable Medical Image Diagnosis"**

We present a hybrid quantum-classical architecture that replaces classical modules in a multimodal ViT-LLM pipeline with 6-qubit PennyLane variational circuits. The model is benchmarked against a structurally identical classical baseline on the **Indiana University Chest X-Ray (IU X-Ray)** dataset.

---

## Results (updated November 2026)

> **Short version:** the quantum modules give **no benefit** on this task, and the ~97% accuracy this
> README used to report was **not a real diagnostic result**: the radiology report text leaks the label.

### 1. The earlier 97.52% numbers measured text reading, not diagnosis

The first version of this README reported 97.52% accuracy for both the quantum and classical models.
Follow-up experiments showed why both scored so high: the label comes from the `Problems` column, which is
derived from the same radiology report the model reads. A plain bag-of-words model with **no image at all**
(TF-IDF + logistic regression, patient-grouped split) can read the answer straight from the text:

| Text field given to the model | Rows | Text-only AUC (no image) | Verdict |
|---|---|---|---|
| findings + impression | 7,426 | **0.9893** | leaks the label |
| findings | 6,469 | **0.9821** | leaks the label |
| impression | 7,414 | 0.8614 | leaks the label |
| **indication** | 7,307 | **0.5941** | usable |
| *(image only, ViT-Small, for reference)* | | *0.7954* | |

So the old table compared two models that were both reading the answer. That table has been removed. The
code in this repository is the **original pipeline** (report text from findings + impression, stratified
split) and reproduces the leak. Treat it as a record of that setup, not as a diagnostic model.

### 2. Controlled comparison on the leak-free field

All later experiments used only the `indication` field, patient-grouped splits, and controls designed so
that a null result could be reported:

| Arm (5 seeds, quantum and classical cores matched at 180 parameters) | AUC | Train time |
|---|---|---|
| classical core | **0.7463** | 0.11 min |
| quantum core, frozen at random init | 0.7435 | 4.00 min |
| quantum core, trained | 0.7391 | 5.21 min |

- **Matched classical twin:** the quantum core lost on **5/5** seeds.
- **Frozen random circuit:** training the circuit was no better than leaving it random (5/5 seeds).
- **No effect anywhere else either:** a 6-configuration architecture sweep, 60 → 360 circuit
  parameters, ViT-Small vs ViT-Base, and 255 → 5,111 training rows all gave the same flat result.
- **One false positive, explained:** a 3-seed "quantum win" (6/6 runs, sign test p = 0.031)
  disappeared at 10 seeds against scale-matched classical controls (p = 1.00).
- **Cost:** the quantum version trained **46.5x slower** for the same accuracy.

**Conclusion:** on IU X-Ray, the 6-qubit variational circuits add nothing over matched classical
modules. The leakage finding matters more widely: multimodal IU X-Ray results that feed findings or
impression text to the model mostly measure text classification. A manuscript reporting this
negative result is in preparation.

---

## Architecture

```
Chest X-ray (224x224)                  Radiology Report (text)
      |                                          |
ViT-Small/16 (pretrained)            DistilBERT [CLS] token
      |                                          |
QuantumFeatureEncoder                            |
      |                                          |
   img_proj (256) ────────────────────────── txt_proj (256)
      |                                          |
      └──── QuantumCrossAttention ───────────────┘
      └──── QuantumGatedFusion ──────────────────┘
                     |
               fused (256)
                     |
             QuantumFusion
                     |
       QuantumPositionalEncoding
                     |
           QuantumAttention
                     |
            Linear(256 → 2)
                     |
            Normal / Abnormal
```

### Quantum modules (5 total)

| Module | Role | Replaces |
|--------|------|----------|
| `QuantumFeatureEncoder` | Encode ViT features through qubit space | Classical MLP encoder |
| `QuantumCrossAttention` | Cross-modal image ↔ text interaction | MultiheadAttention |
| `QuantumGatedFusion` | Sigmoid gate blending image and text | Learned sigmoid gate |
| `QuantumFusion` | Refine fused representation | MLP fusion |
| `QuantumAttention` | Self-attention via PauliZ expectation scores | MultiheadAttention |

Each quantum circuit: `AngleEmbedding` → `StronglyEntanglingLayers(n_layers=2)` → `PauliZ` expectation values. Backend: `lightning.qubit` (3–5× faster than `default.qubit`, identical results).

---

## Project Structure

```
quantum-vit-llm/
├── run.py                          # Entry point — trains and evaluates both models
├── requirements.txt
│
├── models/
│   ├── quantum_circuits.py         # PennyLane QNode definitions
│   ├── quantum_model.py            # QuantumModel (5 quantum modules)
│   └── classical_model.py         # ClassicalModel (identical structure, no quantum)
│
├── dataset/
│   ├── dataset.py                  # XrayDataset + load_data()
│   └── transforms.py              # ViT image preprocessing
│
├── training/
│   ├── config.py                   # Hyperparameters, paths, device
│   └── train.py                   # train_model(), evaluate(), run_benchmark()
│
├── explainability/
│   ├── gradcam.py                  # GradCAM heatmaps for chest X-rays
│   └── shap_explainer.py          # SHAP token attribution for radiology reports
│
├── utils/
│   └── metrics.py                 # Confusion matrix, ROC curve, loss plots
│
└── results/                        # Saved plots and CSV (git-ignored by default)
```

---

## Setup

### 1. Install dependencies

```bash
git clone https://github.com/KarthikeyaMogulluri/quantum-vit-llm.git
cd quantum-vit-llm

python -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Get the dataset

Download the **Indiana University Chest X-Ray** dataset from Kaggle:
```
https://www.kaggle.com/datasets/raddar/chest-xrays-indiana-university
```

Update `DATA_DIR` in `training/config.py` to point to the downloaded folder.

On Kaggle, the default path is already set:
```
/kaggle/input/datasets/raddar/chest-xrays-indiana-university
```

---

## Usage

### Train both models and run explainability

```bash
python run.py
```

### Train quantum model only

```bash
python run.py --model quantum
```

### Train classical model only

```bash
python run.py --model classical
```

### Skip explainability (faster run)

```bash
python run.py --skip-explainability
```

### Custom dataset path

```bash
python run.py --data-dir /path/to/iu-xray
```

All outputs (confusion matrix, ROC curve, GradCAM PNG, SHAP HTML) are saved to `results/`.

---

## Explainability

### GradCAM — image attribution

Highlights which regions of the chest X-ray the model focuses on.
Applies GradCAM to the last ViT block's LayerNorm with a reshape transform
that converts ViT token sequences into 14×14 spatial heatmaps.

### SHAP — text attribution

Shows which words in the radiology report most influence the Abnormal prediction.
Uses `shap.maskers.Text` with the DistilBERT tokenizer for token-level attribution.

---

## Dataset

| Property | Value |
|----------|-------|
| Name | Indiana University Chest X-Ray |
| Samples | 7,466 (image + radiology report pairs) |
| Classes | Normal (0) / Abnormal (1) |
| Split | 80% train / 20% test (stratified) in this code; the later controlled experiments used patient-grouped splits |
| Label source | `Problems` column — "normal" → 0, anything else → 1 (derived from the same report text, which is why findings/impression leak the label; see Results) |

---

## Tech Stack

| Layer | Tools |
|-------|-------|
| Quantum circuits | PennyLane 0.35, lightning.qubit |
| Image backbone | ViT-Small/16 via timm (pretrained ImageNet) |
| Text backbone | DistilBERT-base-uncased via HuggingFace |
| Training | PyTorch 2.0, Adam, CrossEntropyLoss |
| Explainability | pytorch-grad-cam, SHAP |
| Metrics | scikit-learn |

---

## Citation

```bibtex
@article{quantum_vit_llm_2026,
  title   = {Quantum-Enhanced Vision Transformer with LLM Fusion for Explainable Medical Image Diagnosis},
  author  = {Mogulluri, Karthikeya Venkata Raghava and Jonnalagadda, Upendra Surya Narayana and Singh, Amritpal},
  note    = {Manuscript in preparation (negative result and label-leakage finding)},
  year    = {2026}
}
```

---

<div align="center">

Lovely Professional University · School of AI and Emerging Technologies

</div>
