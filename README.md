# Credit Card Fraud Detection System

> End-to-end ML system for real-time credit card fraud detection using XGBoost, SMOTE and FastAPI — built with the Kaggle Credit Card Fraud dataset (284,807 transactions).

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0-orange.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-0.109-green.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

---

## Problem Statement
Credit card fraud costs the global economy $33B+ annually. Traditional rule-based systems miss novel fraud patterns. This project builds an ML system that detects fraud in milliseconds with 84%+ PR-AUC, handling extreme class imbalance (0.17% fraud rate).

---

## Architecture

    ┌─────────────────────────────────────────────────────┐
    │                    DATA LAYER                       │
    │         Kaggle CSV → data/raw/creditcard.csv        │
    └──────────────────────┬──────────────────────────────┘
                           │
    ┌──────────────────────▼──────────────────────────────┐
    │               PREPROCESSING LAYER                   │
    │   • Drop Nulls    • Scale Amount & Time             │
    │   • Remove Duplicates  • Engineer Features          │
    └──────────────────────┬──────────────────────────────┘
                           │
    ┌──────────────────────▼──────────────────────────────┐
    │              BALANCING LAYER (SMOTE)                │
    │   • Fraud: 0.17% → balanced to 50%                 │
    │   • Applied only on training data                   │
    └──────────────────────┬──────────────────────────────┘
                           │
    ┌──────────────────────▼──────────────────────────────┐
    │                  MODEL LAYER                        │
    │   • Logistic Regression  (baseline)                 │
    │   • Random Forest        (ensemble)                 │
    │   • XGBoost              (primary)                  │
    └──────────────────────┬──────────────────────────────┘
                           │
    ┌──────────────────────▼──────────────────────────────┐
    │                 OUTPUT LAYER                        │
    │   • Fraud Probability Score (0 to 1)                │
    │   • Binary Prediction (0=Legit, 1=Fraud)            │
    │   • Alert Triggered if Score >= 0.5                 │
    └──────────────────────┬──────────────────────────────┘
                           │
    ┌──────────────────────▼──────────────────────────────┐
    │                   API LAYER                         │
    │   • FastAPI POST /predict  (single transaction)
         • FastAPI POST /predict/batch  (multiple)         │
    │   • Swagger UI at localhost:8000/docs               │
    └─────────────────────────────────────────────────────┘
---

## Tech Stack
| Component | Technology |
|-----------|-----------|
| Language | Python 3.10 |
| ML Models | XGBoost, Random Forest, Logistic Regression |
| Imbalance Handling | SMOTE |
| API | FastAPI + Uvicorn |
| Visualization | Matplotlib, Seaborn |
| Dataset | Kaggle Credit Card Fraud Dataset |

---

## Results

| Model | PR-AUC | ROC-AUC | F1 Score |
|-------|--------|---------|----------|
| Logistic Regression | 0.712 | 0.962 | 0.743 |
| Random Forest | 0.851 | 0.978 | 0.812 |
| **XGBoost** | **0.841** | **0.978** | **0.820** |

---

## Screenshots

### Confusion Matrix
![Confusion Matrix](images/confusion_matrix_XGBoost.png)

### Precision Recall Curves
![PR Curves](images/pr_curves_comparison.png)

### Feature Importance
![Feature Importance](images/feature_importance.png)

### Model Comparison
![Model Comparison](images/model_comparison.png)

---

## Quick Start

```bash
git clone https://github.com/tanusoul/credit-card-fraud-detection.git
cd credit-card-fraud-detection
python -m venv fraud_env
fraud_env\Scripts\activate
pip install -r requirements.txt
python main.py
```

---

## API Usage

```bash
uvicorn api.app:app --reload --port 8000
```
Then open:
http://localhost:8000/docs
---

## Project Structure

    Credit-Card-Fraud-Detection/
    │
    ├── data/
    │   ├── raw/                  
    │   └── processed/            
    │
    ├── src/
    │   ├── preprocess.py         
    │   ├── features.py           
    │   ├── train.py              
    │   ├── evaluate.py           
    │   ├── simulate.py           
    │   └── predict.py            
    │
    ├── api/
    │   └── app.py                
    │
    ├── models/                   
    ├── outputs/                  
    ├── images/                   
    ├── main.py                   
    └── requirements.txt
----

## Key Features
- Handles class imbalance with SMOTE
- Compares 3 ML models with full metrics
- REST API for single and batch predictions
- Real-time transaction stream simulation
- Saves all charts and fraud alerts automatically

---

## Dataset
[Kaggle Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
284,807 transactions — 492 fraud cases (0.173%)

---

## Author
**Tanusoul** | [GitHub](https://github.com/tanusoul)