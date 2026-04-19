# Credit Card Fraud Detection

Detecting fraudulent credit card transactions from a severely imbalanced dataset, with full model comparison and feature-level explainability.

## Overview

Fraud accounts for only **0.17%** of transactions — making accuracy a useless metric. A model that always predicts "normal" scores 99.83% accuracy while catching zero fraud. This project evaluates models using **Precision, Recall, F1-score, and ROC-AUC**, and investigates why standard imbalance techniques (SMOTE, class_weight) did not help in this case.

## Dataset

**ULB Machine Learning Group** — [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

- 284,807 transactions, 31 features
- Target: `Class` (0 = Normal, 1 = Fraud) — **0.17% fraud rate**
- V1–V28: PCA-transformed features (anonymized for privacy), Time, Amount

---

## Project Steps

### Step 1 — EDA

- Class distribution: 284,315 normal / 492 fraud — severely imbalanced
- `Amount` and `Time` are right-skewed and unscaled compared to V1–V28
- Fraud transactions show **no daily time pattern**, unlike normal transactions which peak during daytime hours
- Top correlated features with fraud: **V17 (−0.33), V14 (−0.30), V12 (−0.26)**

### Step 2 — Preprocessing

- **StandardScaler** on `Amount` and `Time` — V1–V28 are already PCA-scaled (~−3 to 3), but Amount reaches 25,691
- **Stratified train/test split** (80/20) — preserves 0.17% fraud ratio in both sets
- SMOTE applied only on train set to prevent data leakage into test

### Step 3 — Baseline: Decision Tree

| Metric | Score |
|---|---|
| F1 (fraud) | 0.74 |
| Precision | 0.73 |
| Recall | 0.74 |

### Step 4 — Better Models

**Random Forest**

| Metric | Score |
|---|---|
| F1 (fraud) | **0.87** |
| Precision | 0.94 |
| Recall | 0.81 |
| ROC-AUC | 0.95 |

**XGBoost**

| Metric | Score |
|---|---|
| F1 (fraud) | 0.83 |
| Precision | 0.87 |
| Recall | 0.80 |

### Step 5 — Handle Class Imbalance

Tested two common approaches — neither improved on the default Random Forest:

| Model | F1 (fraud) |
|---|---|
| Random Forest (default) | **0.87** ✓ |
| Random Forest + class_weight='balanced' | 0.84 |
| Random Forest + SMOTE | 0.82 |

> **Finding:** When features already carry strong signal (V17, V14 have high correlation with fraud), reweighting or oversampling can hurt Precision without meaningfully improving Recall.

### Step 6 — Evaluation: ROC-AUC

ROC-AUC = **0.95** — the model separates fraud from normal across all thresholds.

ROC curve and threshold selection:
- **ROC/AUC** evaluates the model's overall discriminative ability
- **Threshold** is a business decision: lower threshold → higher Recall (catch more fraud) but more false alarms

### Step 7 — Feature Importance

Top features identified by Random Forest — consistent with EDA correlation findings:

| Rank | Feature | Importance |
|---|---|---|
| 1 | V17 | 0.19 |
| 2 | V14 | 0.14 |
| 3 | V12 | 0.10 |
| 4 | V10 | 0.10 |
| 5 | V11 | 0.09 |

> EDA insight validated: features with highest correlation to `Class` in the heatmap (V17, V14, V12) are exactly what the model relies on most.

---

## Results Summary

| Model | F1 (Fraud) | ROC-AUC |
|---|---|---|
| Decision Tree (baseline) | 0.74 | — |
| XGBoost | 0.83 | — |
| Random Forest + class_weight | 0.84 | — |
| Random Forest + SMOTE | 0.82 | — |
| **Random Forest (default)** | **0.87** | **0.95** |

**Best model: Random Forest (default)** — no imbalance handling needed when signal is strong.

---

## Tech Stack

- **Python** — pandas, numpy, matplotlib, seaborn
- **scikit-learn** — RandomForestClassifier, DecisionTreeClassifier, StandardScaler, SMOTE, metrics
- **XGBoost** — gradient boosting classifier
- **imbalanced-learn** — SMOTE oversampling

## Setup

```bash
git clone https://github.com/klasanpetch/credit-card-fraud-detection.git
cd credit_card_fraud_detection
uv sync
jupyter notebook credit-card-fraud-detection.ipynb
```

---

## Reference

- [Fraud Detection Handbook — ML for Credit Card Fraud Detection](https://fraud-detection-handbook.github.io/fraud-detection-handbook/)
