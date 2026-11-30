# SMS Spam Detection: Bidirectional LSTM vs Bidirectional SimpleRNN

A text-classification project that compares two recurrent architectures, a **Bidirectional LSTM** and a **Bidirectional SimpleRNN**, for detecting spam SMS messages. Both models are trained on the UCI *SMS Spam Collection* dataset under identical conditions, so that any difference in results comes from the recurrent cell alone.

**Notebook:** `sms_spam_code.ipynb`

---

## 1. Introduction

Spam SMS messages are more than an annoyance: they are a common channel for phishing, prize scams, and fraudulent premium-rate services. Automatic filtering needs a model that catches as much spam as possible (high recall) without blocking legitimate messages (high precision).

Recurrent neural networks are a natural fit for text because they read a message token by token and carry context forward. This project asks a simple question:

> Does the more complex **LSTM** (with a cell state and three gates) actually outperform a plain **SimpleRNN** on short SMS messages?

In theory, LSTM handles long-range dependencies better and suffers less from vanishing gradients. SMS messages are short, though, so the benefit may be small in practice. The notebook tests this empirically instead of assuming the answer.

**Tech stack:** Python, TensorFlow/Keras 2.21, scikit-learn, pandas, NumPy, matplotlib, seaborn.

### Repository workflow

| Step | Description |
|------|-------------|
| 1. Setup & data | Imports, global hyperparameters, dataset download |
| 2. EDA | Duplicate removal, class distribution, message length |
| 3. Preprocessing | Stratified split, tokenization, padding |
| 4. Training configuration | Class weights, early stopping, model builder |
| 5. Training | Each model trained with 3 random seeds |
| 6. Results | Comparison table, training curves, confusion matrices |
| 7. Error analysis | Misclassified messages and a prediction demo |
| 8. Conclusion | Automatic summary and interpretation |

### How to run

```bash
pip install tensorflow scikit-learn pandas numpy matplotlib seaborn jupyter
jupyter notebook sms_spam_code.ipynb
```

Run the cells from top to bottom. The notebook downloads the dataset automatically from the UCI repository. If the download fails, get the file manually from <https://archive.ics.uci.edu/dataset/228/sms+spam+collection> and place `SMSSpamCollection` in a folder named `sms_spam_data/`. The notebook also works on Google Colab, and a GPU is not required (all reported results were produced on CPU).

---

## 2. Case Description

### Problem statement

Binary classification of an SMS message as **ham** (legitimate, label `0`) or **spam** (label `1`).

### Why this is not a trivial accuracy problem

The data is imbalanced. Only about 12.6% of messages are spam, so a model that always predicts "ham" already reaches **87.4% accuracy** while catching zero spam. For this reason the main evaluation metrics are **precision, recall, and F1 of the spam class**, not accuracy.

The two error types have different costs:

- **False Negative (spam missed):** the user receives a scam message. This is the most harmful error.
- **False Positive (ham blocked):** a legitimate message is hidden from the user.

### Experimental design

To make the comparison fair and trustworthy:

- **Identical setup.** Both models share the same data, preprocessing, architecture, class weights, optimizer, and early-stopping rule. Only the recurrent layer differs (`LSTM(64)` vs `SimpleRNN(64)`).
- **No data leakage.** Duplicates are removed before splitting. The tokenizer is fit on the training set only. The test set is used only for the final evaluation, while early stopping uses the validation set.
- **Multiple seeds.** Each model is trained with seeds `42`, `7`, and `123`, and results are reported as mean ± standard deviation, so that a difference is not mistaken for a lucky run.
- **Fresh callbacks.** A new `EarlyStopping` object is created for every run. Reusing one object would carry the best value over from the previous run and could stop the next model too early.
- **Padding is masked.** `mask_zero=True` makes the recurrent layers ignore padding tokens.
- **One preprocessing function.** The same `preprocess()` is used in training and in the prediction demo.

### Model architecture

```
Input (50)
 → Embedding (vocab 10,000, dim 64, mask_zero=True)
 → Bidirectional( LSTM(64) | SimpleRNN(64) )
 → Dropout (0.5)
 → Dense (32, ReLU)
 → Dropout (0.5)
 → Dense (1, sigmoid)
```

| Hyperparameter | Value |
|----------------|-------|
| Vocabulary size | 10,000 (with `<OOV>` token) |
| Max sequence length | 50 (post-padding, post-truncation) |
| Embedding dimension | 64 |
| Recurrent units | 64 (per direction) |
| Loss / optimizer | Binary cross-entropy / Adam |
| Batch size | 64 |
| Max epochs | 15 |
| Early stopping | Monitor `val_loss`, patience 3, restore best weights |
| Class weights | Ham 0.572, Spam 3.958 (`balanced`) |
| Decision threshold | 0.5 |

---

## 3. Data Description

### Source

**SMS Spam Collection** from the UCI Machine Learning Repository (<https://archive.ics.uci.edu/dataset/228/sms+spam+collection>). Each row is one SMS message with a label (`ham` or `spam`). The messages are in English.

### Raw data

| Property | Value |
|----------|-------|
| Total messages | 5,572 |
| Ham | 4,825 |
| Spam | 747 |

### After cleaning

403 exact duplicate messages were removed. Without this step, a copy of the same message in both train and test would make the test score overly optimistic.

| Property | Value |
|----------|-------|
| Messages after de-duplication | 5,169 |
| Ham | 4,516 (87.37%) |
| Spam | 653 (12.63%) |

### Message length (words)

| Class | Mean | Std | Median | Max |
|-------|------|-----|--------|-----|
| Ham | 14.24 | 11.18 | 11 | 171 |
| Spam | 23.74 | 5.93 | 25 | 35 |

Spam messages are longer on average and much more uniform in length. Ham messages vary widely, from a single word to very long texts. Based on this, `max_length = 50` was chosen: **98.92%** of training messages have 50 tokens or fewer.

### Train / validation / test split

A **stratified** 70/15/15 split (`random_state=42`) keeps the spam proportion the same in every subset.

| Subset | Messages | Spam share |
|--------|----------|------------|
| Train | 3,618 | 12.63% |
| Validation | 775 | 12.65% |
| Test | 776 (98 spam, 678 ham) | 12.63% |

### Preprocessing

1. Keras `Tokenizer` (fit on training data only): lowercases text, strips punctuation, keeps the top 10,000 words, and maps unseen words to `<OOV>`.
2. Texts are converted to integer sequences, then padded/truncated to length 50 (`padding='post'`, `truncating='post'`).
3. Labels are encoded as `ham → 0`, `spam → 1`.

---

## 4. Performance Analysis

All numbers below are from the **test set** (776 messages, 98 of them spam). Spam is the positive class.

### 4.1 Main comparison (mean ± std over 3 seeds)

| Model | Accuracy | Precision (spam) | Recall (spam) | F1 (spam) |
|-------|----------|------------------|---------------|-----------|
| **BiLSTM** | 0.9845 ± 0.0013 | 0.9485 ± 0.0182 | 0.9286 ± 0.0306 | 0.9380 ± 0.0068 |
| **BiSimpleRNN** | 0.9854 ± 0.0058 | 0.9400 ± 0.0603 | 0.9490 ± 0.0270 | 0.9431 ± 0.0201 |

| Model | Parameters | Mean epochs | Mean training time |
|-------|-----------|-------------|--------------------|
| BiLSTM | 710,209 | 9.0 | 56.6 s |
| BiSimpleRNN | 660,673 | 8.3 | 28.8 s |

### 4.2 Results per run

| Model | Seed | Epochs | Accuracy | Precision | Recall | F1 |
|-------|------|--------|----------|-----------|--------|-----|
| LSTM | 42 | 10 | 0.9845 | 0.9479 | 0.9286 | 0.9381 |
| LSTM | 7 | 6 | 0.9858 | 0.9307 | 0.9592 | 0.9447 |
| LSTM | 123 | 11 | 0.9832 | 0.9670 | 0.8980 | 0.9312 |
| SimpleRNN | 42 | 8 | 0.9794 | 0.8727 | 0.9796 | 0.9231 |
| SimpleRNN | 7 | 10 | 0.9910 | 0.9892 | 0.9388 | 0.9634 |
| SimpleRNN | 123 | 7 | 0.9858 | 0.9579 | 0.9286 | 0.9430 |

### 4.3 Confusion matrices (seed 42)

| | LSTM: pred. Ham | LSTM: pred. Spam | SimpleRNN: pred. Ham | SimpleRNN: pred. Spam |
|---|---|---|---|---|
| **Actual Ham** | 673 | 5 | 664 | 14 |
| **Actual Spam** | 7 | 91 | 2 | 96 |

- **LSTM** made 12 errors (7 missed spam, 5 blocked ham).
- **SimpleRNN** made 16 errors (2 missed spam, 14 blocked ham).

### 4.4 Interpretation

**1. The two models perform about the same.** SimpleRNN has a slightly higher mean spam F1 (0.9431 vs 0.9380), but the gap of 0.0051 is smaller than the variation across seeds (std 0.0068 for LSTM and 0.0201 for SimpleRNN). With only 3 seeds, **there is no evidence that either architecture is better**.

**2. The theoretical LSTM advantage does not show up.** This is consistent with the data: SMS messages are short (median 11 words for ham, 25 for spam), so the dependencies are short-range and a SimpleRNN can capture them well. The LSTM's gates mainly help on long sequences.

**3. Precision/recall trade-off differs by model.** On average LSTM is more conservative (higher precision, lower recall), while SimpleRNN catches more spam but is less stable in precision (std 0.0603). Which is preferable depends on the application: a filter that must never miss a scam favors recall, while one that must never hide a real message favors precision.

**4. Results depend on the seed.** SimpleRNN produced both the worst run (seed 42, F1 0.9231, 14 false positives) and the best run (seed 7, F1 0.9634). Conclusions drawn from a single seed, such as the confusion matrices above, can therefore be misleading. LSTM was more stable across seeds in F1.

**5. Cost.** SimpleRNN trains about twice as fast (28.8 s vs 56.6 s on CPU) and has about 7% fewer parameters. If performance is equal, it is the cheaper choice.

**6. Accuracy is misleading here.** Both models reach about 98.5% accuracy, against a baseline of 87.4% for always predicting ham. The differences between the models are only visible in the spam-class metrics.

### 4.5 Error analysis (seed 42)

**Missed spam (false negatives)** are mostly messages that lack the typical spam vocabulary or look conversational, for example:

- *"Money i have won wining number 946 wot do i do next"*: written like a personal message, and missed by both models.
- *"Hello. We need some posh birds and chaps to user trial prods for champneys..."*: missed by both models.
- Voucher and promotion messages with unusual formatting (LSTM only).

**Blocked ham (false positives)** are mostly short or informal messages with slang, odd spelling, or words that overlap with spam, for example *"Whens your radio show?"*, *"Ryder unsold.now gibbs."*, and *"Cps is causing the outages to conserve energy."* Both models also blocked a real bank warning about phishing, because it uses the same vocabulary as a scam. SimpleRNN produced far more of these errors on this seed.

### 4.6 Prediction demo

Predictions on six new messages (seed 42 models):

| Message (shortened) | Expected | LSTM | SimpleRNN |
|---------------------|----------|------|-----------|
| "Hey, are we still meeting for lunch today?" | Ham | Ham (0.002) | Ham (0.004) |
| "URGENT! You have won a 1-week free camera phone..." | Spam | Spam (1.000) | Spam (1.000) |
| "Dear customer, your account security may be compromised..." | Spam | **Ham (0.388)** | Spam (1.000) |
| "Hey mate, can you borrow me some cash?..." | Ham | Ham (0.012) | Ham (0.006) |
| "Congratulations! You have been selected to receive a 500 pound voucher..." | Spam | Spam (1.000) | Spam (1.000) |
| "Ok, I will call you when I get home tonight." | Ham | Ham (0.002) | Ham (0.003) |

Obvious spam and obvious ham are handled correctly by both. The phishing-style message ("account security... reset your PIN") is the hard case: the LSTM missed it, while the SimpleRNN caught it. This kind of modern phishing text is rare in the training data.

### 4.7 Limitations

- **Old, English-only data.** The dataset was collected around the 2000s in English, so it may not represent current SMS scams, especially in Indonesia or other languages.
- **Small test set.** With only 98 spam messages in the test set, one wrong message changes recall by about 1 percentage point.
- **Few seeds.** Only 3 seeds were used, and the data split is fixed (`random_state=42`), so the reported variation covers weight initialization only, not different data splits. Cross-validation would give stronger evidence.
- **No tuning.** Hyperparameters were not tuned, and tokenization is simple (no special handling of numbers, URLs, or slang).
- **Near-duplicates remain.** Only exact duplicates were removed. Nearly identical spam messages that differ in a phone number or amount may still appear in both train and test, which can make scores slightly optimistic.
- **Fixed threshold.** The 0.5 decision threshold was not tuned for the precision/recall trade-off.
