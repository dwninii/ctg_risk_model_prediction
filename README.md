# CTG Fetal Acidosis Risk Model

A machine learning pipeline for predicting fetal acidosis risk (umbilical cord pH < 7.15) from Cardiotocography (CTG) recordings taken during labour. The model outputs a per-patient risk score alongside a plain-English explanation of which physiological signals drove the prediction.

---

## Overview

Early identification of at-risk patients enables timely clinical intervention. Rather than training a single model on all raw features, this project uses a **Branch Stacking** architecture — splitting features into four physiological domains, training an independent LightGBM model on each, and combining predictions via a final meta-learner.

---

## Architecture

### Branch Stacking
- Features are grouped into **4 physiological domains**
- An independent **LightGBM** model is trained on each branch
- A **meta-learner** combines branch probabilities into a final risk score
- Feature selection is applied per branch using importance-based filtering

### Models Evaluated
- **Branch-Stacked LightGBM** (primary model)
- **Logistic Regression** (baseline comparison)
- Statistical paired t-test cross-validation was used to assess whether differences were meaningful

---

## Dataset

Data is drawn from **4 linked CTG data sources**:
- **552 total cases**: 177 positive (fetal acidosis) and 375 normal
- Target condition present in **32.1%** of cases
- Raw feature space: **349 features** before selection

> ⚠️ Datasets are not included in this repository due to size and confidentiality. Place data files in the `data/` directory before running.

---

## Project Structure
```
├── data/                  # Raw data (not tracked)
├── features/
│   ├── branches.py        # Branch feature definitions
│   ├── feature_engineering.py
│   ├── explainability.py
│   ├── model_lr.py        # Logistic regression model
│   └── model.py           # LightGBM branch models
├── outputs/               # Generated plots, metrics, reports (not tracked)
├── src/
├── train.py               # Main training script
├── threshold_sweep.py     # Threshold optimisation
├── eda.py                 # Exploratory data analysis
└── .gitignore
```

---

## Getting Started

### 1. Clone the repository
```bash
git clone https://github.com/dwninii/ctg_risk_model_prediction.git
cd ctg_risk_model_prediction
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Add your data
Place CTG data files in the `data/` directory.

### 4. Train the model
```bash
python train.py
```

### 5. Run threshold sweep
```bash
python threshold_sweep.py
```

---

## Key Metrics

The model is evaluated on **sensitivity and specificity** rather than accuracy alone, given class imbalance. A naive classifier predicting all-negative would achieve ~68% accuracy — illustrating why accuracy is a misleading metric here.

Key focus areas:
- Minimising **false negatives** (missed acidosis cases)
- Reducing **false alarms** without sacrificing sensitivity
- Threshold tuning to optimise clinical utility



