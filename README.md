# Hate Speech Detection using BERT

[![Python 3.7+](https://img.shields.io/badge/python-3.7+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.11+-ee4c2c.svg)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/🤗_Transformers-4.19+-yellow.svg)](https://huggingface.co/transformers/)
[![HASOC 2020](https://img.shields.io/badge/HASOC-2020-orange.svg)](https://hasocfire.github.io/hasoc/2020/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**BE Project by Team DADS** — Binary hate speech classification in English tweets containing emojis and special characters, fine-tuned on BERT. Submitted to the **HASOC 2020** shared task (Task A).

> **88% accuracy | 0.88 Macro F1** on the HASOC 2020 English test set.

---

## Overview

This project fine-tunes `bert-base-uncased` on a merged corpus of HASOC 2019 + 2020 datasets (~10.7K tweets) to classify tweets as:

| Label | Meaning |
|-------|---------|
| **NOT** | Non-hateful / Non-offensive |
| **HOF** | Hateful or Offensive |

The pipeline converts emojis and emoticons to their textual meanings before tokenization (e.g., `😂` → `face with tears of joy`), allowing BERT to better handle social media text.

---

## Results

### Test Set (814 samples, HASOC 2020 English Task A)

```
              precision    recall  f1-score   support

     NOT       0.86      0.91      0.88       402
     HOF       0.91      0.86      0.88       412

micro avg       0.88      0.88      0.88       814
macro avg       0.88      0.88      0.88       814
```

### Training History (10 epochs)

| Epoch | Train Loss | Train Acc | Val Loss | Val Acc | Macro F1 |
|-------|-----------|-----------|---------|---------|----------|
| 1     | 0.509     | 75.81%    | 0.462   | **78.54%** | **0.78** |
| 2     | 0.408     | 83.11%    | 0.483   | 76.63%  | 0.76     |
| 3     | 0.310     | 89.95%    | 0.763   | 76.04%  | 0.76     |
| 4     | 0.211     | 94.33%    | 1.124   | 75.77%  | 0.76     |
| 5     | 0.124     | 97.06%    | 1.492   | 76.30%  | 0.76     |
| 6     | 0.084     | 98.16%    | 1.621   | 76.89%  | 0.76     |
| 7     | 0.063     | 98.61%    | 1.532   | 75.63%  | 0.76     |
| 8     | 0.037     | 99.13%    | 1.827   | 76.45%  | 0.75     |
| 9     | 0.030     | 99.33%    | 1.897   | 76.26%  | 0.75     |
| 10    | 0.020     | 99.44%    | 2.021   | 75.89%  | 0.75     |

Model overfits after epoch 1 (best checkpoint saved via Macro F1). Regularization (weight decay, dropout tuning) would likely improve generalization.

---

## Project Structure

```
hate-speech-detection-bert/
├── notebooks/
│   └── DADS_BE_Project.ipynb    # Main training notebook (Colab)
├── src/
│   ├── train.py                  # Standalone training script
│   ├── predict.py                # Inference / prediction script
│   └── frontend.py               # Tkinter GUI desktop app
├── results/
│   └── README.md                 # Detailed results & findings
├── requirements.txt
└── README.md
```

---

## Usage

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Training

```bash
python src/train.py
```

The script will:
- Load HASOC 2019 + 2020 datasets (update paths in the script)
- Preprocess text (emoji/emoticon → text conversion)
- Fine-tune BERT for 10 epochs
- Save the best model as `model_english_task_a.pt`

### 3. Inference

```python
from src.predict import is_hate

result = is_hate("You are such an idiot 🤬")
print(result)  # True (HOF)
```

### 4. Desktop App

```bash
python src/frontend.py
```

Launches a Tkinter GUI to type sentences and get real-time classification.

---

## Datasets

The model was trained on a merged corpus from:

| Dataset | Source | Samples |
|---------|--------|---------|
| HASOC 2020 English (Train) | [HASOC 2020](https://hasocfire.github.io/hasoc/2020/) | 3,708 |
| HASOC 2019 English | [HASOC 2019](https://hasocfire.github.io/hasoc/2019/) | 5,852 |
| HASOC 2019 English (Test) | [HASOC 2019](https://hasocfire.github.io/hasoc/2019/) | 1,153 |
| **Total (Training)** | | **10,713** |

---

## Reference

- Inspired by [AndryRafam/Hate-Speech-Detection](https://github.com/AndryRafam/Hate-Speech-Detection) (GRU/BiLSTM approach)
- HASOC shared task: [HASOC 2020](https://hasocfire.github.io/hasoc/2020/)

---

## Team DADS

Bachelor of Engineering final year project.
