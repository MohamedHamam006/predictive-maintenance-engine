# Predictive Maintenance & Anomaly Detection Engine

An end-to-end Machine Learning and Software Engineering pipeline built in Python using **Object-Oriented Programming (OOP)**, **scikit-learn**, and **pytest**. The system analyzes industrial milling sensor data from the **AI4I 2020 Predictive Maintenance Dataset** to detect anomalous operating conditions and predict equipment failures before they occur.

---

## Project Overview

Unplanned downtime in industrial manufacturing leads to significant operational costs. This engine addresses predictive maintenance through a dual-modeling approach:
1. **Unsupervised Anomaly Detection (`IsolationForest`):** Identifies unusual sensor readings without relying on historical failure labels.
2. **Supervised Failure Classification (`RandomForestClassifier`):** Predicts binary machine failures (`Machine failure`) while handling severe class imbalance (`class_weight="balanced"`).

### Dataset Summary
- **Source:** AI4I 2020 Predictive Maintenance Dataset (Kaggle)
- **Dimensions:** 10,000 rows × 14 columns
- **Data Quality:** 0 missing values (`NaN`), 0 duplicate rows
- **Class Distribution:** 9,661 healthy operations (`0`) vs. 339 actual failures (`1` — ~3.39% failure rate)
- **Product Quality Breakdown (`Type`):** Low (`L`: 6,000), Medium (`M`: 2,997), High (`H`: 1,003)

---

## Repository Structure

```text
predictive-maintenance-engine/
├── data/
│   └── ai4i2020.csv          # Raw dataset (ignored by Git via .gitignore)
├── src/
│   ├── __init__.py           # Package initializer
│   ├── explore.py            # Exploratory Data Analysis (EDA) script
│   ├── data_preparer.py      # OOP data loading, schema validation, cleaning, and feature engineering
│   ├── models.py             # MaintenanceEngine encapsulating Isolation Forest & Random Forest
│   └── train.py              # End-to-end training and evaluation pipeline
├── tests/
│   └── test_pipeline.py      # Automated unit tests for data integrity and data leakage prevention
├── .gitignore                # Excludes virtual environments, cache files, and raw CSV data
└── README.md                 # Project documentation
```

---

## Key Engineering & ML Practices

- **Strict Data Leakage Prevention:** Specific failure-mode columns (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`), target labels (`Machine failure`), and non-predictive identifiers (`UDI`, `Product ID`) are explicitly stripped from the feature matrix `X`.
- **Reproducibility:** Fixed random seeds (`random_state=42`) and stratified train/test splitting (`80%` train / `20%` test) ensure consistent evaluation across runs.
- **Automated Testing:** Unit tests verify deduplication logic, index resetting, missing-file error handling, and strict feature isolation.

---

## Quickstart & Setup

### 1. Create and Activate Virtual Environment (Windows PowerShell)
```bash
py -m venv .venv
.venv\Scripts\Activate.ps1
```

### 2. Install Dependencies
```bash
pip install pandas scikit-learn pytest
```

### 3. Download Dataset
Place `ai4i2020.csv` inside the `data/` directory (`data/ai4i2020.csv`).

### 4. Run Exploratory Analysis & Model Training
```bash
python src/explore.py
python -m src.train
```

### 5. Run Automated Unit Tests
```bash
python -m pytest -v
```

---

## Experimental Results (20% Stratified Test Set — 2,000 Samples)

| Model | Precision | Recall | True Negatives | False Positives | False Negatives | True Positives |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Isolation Forest** | 0.1471 | 0.1471 | 1874 | 58 | 58 | 10 |
| **Random Forest** | 0.7213 | 0.6471 | 1915 | 17 | 24 | 44 |

### Key Takeaways
- **Random Forest** achieves strong predictive performance on an imbalanced industrial dataset, catching **44 out of 68** real failures with only **17** false alarms.
- **Isolation Forest** operates purely unsupervised (without seeing failure labels during training), resulting in lower direct classification precision/recall as expected when used without threshold tuning.

---

## Future Improvements
- Hyperparameter tuning and precision-recall threshold optimization for cost-sensitive maintenance alerts.
- Model serialization (`joblib`) and REST API deployment using **FastAPI** for real-time sensor inference.

---
Built by **Mohamed Hamam**