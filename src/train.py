import numpy as np
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
import time

def train_logistic_regression(X_train, y_train):
    print("\n🔵 Training Logistic Regression (baseline)...")
    model = LogisticRegression(max_iter=1000, random_state=42, class_weight='balanced')
    t0 = time.time()
    model.fit(X_train, y_train)
    print(f"   Done in {time.time()-t0:.1f}s")
    joblib.dump(model, "models/lr_model.pkl")
    return model

def train_random_forest(X_train, y_train):
    print("\n🟢 Training Random Forest...")
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        class_weight='balanced',
        random_state=42,
        n_jobs=-1
    )
    t0 = time.time()
    model.fit(X_train, y_train)
    print(f"   Done in {time.time()-t0:.1f}s")
    joblib.dump(model, "models/rf_model.pkl")
    return model

def train_xgboost(X_train, y_train):
    print("\n🔴 Training XGBoost (primary model)...")
    neg = (y_train == 0).sum()
    pos = (y_train == 1).sum()
    spw = neg / pos
    model = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=spw,
        eval_metric='aucpr',
        random_state=42,
        n_jobs=-1,
        verbosity=0
    )
    t0 = time.time()
    model.fit(X_train, y_train,
              eval_set=[(X_train, y_train)],
              verbose=False)
    print(f"   Done in {time.time()-t0:.1f}s")
    joblib.dump(model, "models/xgb_fraud_model.pkl")
    print("✅ XGBoost model saved to models/xgb_fraud_model.pkl")
    return model

def train_all(X_train, y_train):
    models = {}
    models['logistic_regression'] = train_logistic_regression(X_train, y_train)
    models['random_forest']       = train_random_forest(X_train, y_train)
    models['xgboost']             = train_xgboost(X_train, y_train)
    print("\n✅ All models trained.")
    return models