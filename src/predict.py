import pandas as pd
import numpy as np
import joblib

def load_pipeline():
    model     = joblib.load("models/xgb_fraud_model.pkl")
    sc_amount = joblib.load("models/scaler_amount.pkl")
    sc_time   = joblib.load("models/scaler_time.pkl")
    return model, sc_amount, sc_time

def predict_transaction(transaction_dict: dict, threshold=0.5):
    model, sc_amount, sc_time = load_pipeline()
    df = pd.DataFrame([transaction_dict])
    df['Amount_scaled'] = sc_amount.transform(df[['Amount']])
    df['Time_scaled']   = sc_time.transform(df[['Time']])
    df = df.drop(columns=['Amount', 'Time'], errors='ignore')
    score = model.predict_proba(df)[0][1]
    label = int(score >= threshold)
    return {
        'fraud_probability': round(float(score), 6),
        'prediction':        label,
        'label':             'FRAUD' if label else 'LEGITIMATE',
        'alert':             score >= threshold
    }

if __name__ == "__main__":
    sample = {f'V{i}': np.random.randn() for i in range(1, 29)}
    sample['Amount'] = 150.75
    sample['Time']   = 43200
    result = predict_transaction(sample)
    print(f"\nSample Prediction:")
    print(f"  Fraud Probability : {result['fraud_probability']}")
    print(f"  Decision          : {result['label']}")
    print(f"  Alert Triggered   : {result['alert']}")