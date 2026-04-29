import numpy as np
import pandas as pd
import joblib
import time
import os

def load_model_and_scaler():
    model         = joblib.load("models/xgb_fraud_model.pkl")
    scaler_amount = joblib.load("models/scaler_amount.pkl")
    scaler_time   = joblib.load("models/scaler_time.pkl")
    return model, scaler_amount, scaler_time

def generate_synthetic_transaction(is_fraud=False):
    np.random.seed()
    if is_fraud:
        v_features = np.random.normal(loc=-2.0, scale=2.5, size=28)
        amount     = np.random.choice([0.01, 4999.99, np.random.uniform(500, 5000)])
    else:
        v_features = np.random.normal(loc=0.0, scale=1.0, size=28)
        amount     = np.random.uniform(1, 300)
    time_val = np.random.uniform(0, 172800)
    txn = {f'V{i+1}': v_features[i] for i in range(28)}
    txn['Amount'] = round(amount, 2)
    txn['Time']   = round(time_val, 2)
    return txn

def preprocess_transaction(txn, scaler_amount, scaler_time):
    df = pd.DataFrame([txn])
    df['Amount_scaled'] = scaler_amount.transform(df[['Amount']])
    df['Time_scaled']   = scaler_time.transform(df[['Time']])
    df = df.drop(columns=['Amount', 'Time'])
    return df

def run_simulation(n_transactions=50, fraud_rate=0.1, threshold=0.5):
    model, sc_amt, sc_time = load_model_and_scaler()
    alerts = []
    print("\n" + "="*65)
    print("   REAL-TIME FRAUD DETECTION SIMULATION")
    print("="*65)
    print(f"{'TXN#':<6} {'Amount':>8} {'Score':>8} {'Actual':<12} {'Status'}")
    print("-"*65)
    for i in range(1, n_transactions + 1):
        is_fraud        = np.random.rand() < fraud_rate
        txn             = generate_synthetic_transaction(is_fraud=is_fraud)
        df              = preprocess_transaction(txn, sc_amt, sc_time)
        try:
            score       = model.predict_proba(df)[0][1]
        except Exception:
            score       = 0.5
        predicted_fraud = score >= threshold
        status          = "FRAUD ALERT" if predicted_fraud else "Legitimate"
        actual          = "FRAUD" if is_fraud else "legit"
        print(f"TXN{i:<3} ${txn['Amount']:>8.2f} {score:>8.4f} {actual:<12} {status}")
        if predicted_fraud:
            alerts.append({
                'txn_id':      f'TXN{i}',
                'amount':      txn['Amount'],
                'fraud_score': round(score, 4),
                'alert':       'BLOCKED'
            })
        time.sleep(0.08)
    print("-"*65)
    print(f"\nSummary: {len(alerts)} transactions flagged out of {n_transactions}")
    os.makedirs("outputs", exist_ok=True)
    pd.DataFrame(alerts).to_csv("outputs/fraud_alerts.csv", index=False)
    print("✅ Alerts saved to outputs/fraud_alerts.csv")
    return alerts

if __name__ == "__main__":
    run_simulation(n_transactions=100, fraud_rate=0.15)