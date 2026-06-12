# Results Summary

## Test Set Performance (HASOC 2020 English Task A)

**814 samples** | **88% Accuracy** | **0.88 Macro F1**

```
              precision    recall  f1-score   support

     NOT       0.86      0.91      0.88       402
     HOF       0.91      0.86      0.88       412

micro avg       0.88      0.88      0.88       814
macro avg       0.88      0.88      0.88       814
```

**Key takeaways:**
- HOF (Hateful/Offensive) class: high precision (0.91) — low false positives
- NOT class: high recall (0.91) — low false negatives (few hateful tweets missed)
- Balanced F1 across both classes

---

## Training History

| Epoch | Train Loss | Train Acc | Val Loss | Val Acc | Macro F1 |
|-------|-----------|-----------|---------|---------|----------|
| 01    | 0.509     | 75.81%    | 0.462   | **78.54%** | **0.78** |
| 02    | 0.408     | 83.11%    | 0.483   | 76.63%  | 0.76     |
| 03    | 0.310     | 89.95%    | 0.763   | 76.04%  | 0.76     |
| 04    | 0.211     | 94.33%    | 1.124   | 75.77%  | 0.76     |
| 05    | 0.124     | 97.06%    | 1.492   | 76.30%  | 0.76     |
| 06    | 0.084     | 98.16%    | 1.621   | 76.89%  | 0.76     |
| 07    | 0.063     | 98.61%    | 1.532   | 75.63%  | 0.76     |
| 08    | 0.037     | 99.13%    | 1.827   | 76.45%  | 0.75     |
| 09    | 0.030     | 99.33%    | 1.897   | 76.26%  | 0.75     |
| 10    | 0.020     | 99.44%    | 2.021   | 75.89%  | 0.75     |

**Observation:** Clear overfitting from epoch 2 onward — training loss drops to near zero while validation loss climbs. The best checkpoint (Epoch 1, Macro F1=0.78) was saved.

---

## Model Architecture

- **Base model:** `bert-base-uncased` (12 layers, 768 hidden, 12 heads, ~110M params)
- **Classification head:** Dropout(p=0.1) → Linear(768 → 2)
- **Training:** AdamW (lr=2e-5), linear warmup, 10 epochs, batch size 8
- **Max sequence length:** 128 tokens (padding/truncation)
- **Gradient clipping:** max norm = 1.0

---

## Dataset Composition

| Dataset | Source | Samples |
|---------|--------|---------|
| HASOC 2020 English (Train) | `hasoc_2020_en_train_new_a.xlsx` | 3,708 |
| HASOC 2019 English | `english_dataset.tsv` | 5,852 |
| HASOC 2019 English (Test) | `hasoc2019_en_test-2919.tsv` | 1,153 |
| **Total Training** | | **10,713** |
| HASOC 2020 English (Test) | `english_test_1509.csv` | 814 (filtered) |

Train/val split: 75/25 (8,034 / 2,679)

---

## Preprocessing Pipeline

1. Clean newlines from text
2. Replace emoticons (e.g., `:)` → `smiling face`)
3. Replace emojis (e.g., `😂` → `face with tears of joy`)
4. Label encode (`NOT`=0, `HOF`=1)
5. Tokenize with BERT tokenizer (max_length=128)

---

## Known Issues & Improvements

### Bug (Fixed)
`predict.py` originally had `return not pred.numpy()[0]` which inverted the label mapping — it returned `True` (hateful) when the model predicted `NOT`. Fixed to `return bool(pred.numpy()[0])`.

### Potential Improvements
1. **Weight decay** (AdamW `weight_decay=0.01`) to reduce overfitting
2. **Early stopping** with patience=2 instead of full 10 epochs
3. **Dropout tuning** — increase BERT's default 0.1 dropout
4. **Layer-wise learning rates** — lower LR for BERT layers, higher for classifier head
5. **Data augmentation** for the minority HOF class
6. **Try RoBERTa / ALBERT** — more robust on social media text

---

## Team DADS

BE Project — Hate Speech Detection in text containing emojis and special characters using transformer networks.
