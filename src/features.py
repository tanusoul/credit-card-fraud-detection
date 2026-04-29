import pandas as pd
import numpy as np
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
import joblib

def add_engineered_features(df):
    df = df.copy()
    if 'Amount_scaled' in df.columns:
        df['Amount_log'] = np.sign(df['Amount_scaled']) * np.log1p(np.abs(df['Amount_scaled']))
    if 'Time_scaled' in df.columns:
        df['Hour_sin'] = np.sin(2 * np.pi * df['Time_scaled'] / 24)
        df['Hour_cos'] = np.cos(2 * np.pi * df['Time_scaled'] / 24)
    if 'V1' in df.columns and 'V2' in df.columns:
        df['V1_V2_interact'] = df['V1'] * df['V2']
    print(f"✅ Engineered features added. Shape: {df.shape}")
    return df

def split_and_balance(X, y, test_size=0.2, random_state=42):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y
    )
    print(f"   Train: {X_train.shape[0]:,} | Test: {X_test.shape[0]:,}")
    print(f"   Train fraud before SMOTE: {y_train.sum():,} ({y_train.mean()*100:.2f}%)")
    sm = SMOTE(random_state=random_state, k_neighbors=5)
    X_train_res, y_train_res = sm.fit_resample(X_train, y_train)
    print(f"✅ After SMOTE — Train: {X_train_res.shape[0]:,} | Fraud: {y_train_res.sum():,} ({y_train_res.mean()*100:.1f}%)")
    joblib.dump((X_test, y_test), "models/test_data.pkl")
    return X_train_res, X_test, y_train_res, y_test