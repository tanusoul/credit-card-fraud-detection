import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import joblib
import os

def load_data(path="data/raw/creditcard.csv"):
    df = pd.read_csv(path)
    print(f"✅ Loaded data: {df.shape[0]:,} rows, {df.shape[1]} columns")
    print(f"   Fraud cases: {df['Class'].sum():,} ({df['Class'].mean()*100:.3f}%)")
    return df

def clean_data(df):
    null_count = df.isnull().sum().sum()
    print(f"   Null values: {null_count}")
    df = df.dropna()
    before = len(df)
    df = df.drop_duplicates()
    print(f"   Removed {before - len(df)} duplicates")
    return df

def scale_features(df):
    scaler_amount = StandardScaler()
    scaler_time   = StandardScaler()
    df = df.copy()
    df['Amount_scaled'] = scaler_amount.fit_transform(df[['Amount']])
    df['Time_scaled']   = scaler_time.fit_transform(df[['Time']])
    df = df.drop(columns=['Amount', 'Time'])
    os.makedirs("models", exist_ok=True)
    joblib.dump(scaler_amount, "models/scaler_amount.pkl")
    joblib.dump(scaler_time,   "models/scaler_time.pkl")
    print("✅ Features scaled and scalers saved")
    return df

def get_X_y(df):
    X = df.drop(columns=['Class'])
    y = df['Class']
    return X, y

if __name__ == "__main__":
    df = load_data()
    df = clean_data(df)
    df = scale_features(df)
    X, y = get_X_y(df)
    print(f"\nFeature matrix shape: {X.shape}")
    print(f"Class distribution:\n{y.value_counts()}")