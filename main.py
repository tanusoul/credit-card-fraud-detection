import os

print("\n" + "="*50)
print("  CREDIT CARD FRAUD DETECTION SYSTEM")
print("="*50 + "\n")

# Step 1: Load and preprocess
from src.preprocess import load_data, clean_data, scale_features, get_X_y

df = load_data()
df = clean_data(df)
df = scale_features(df)
X, y = get_X_y(df)

# Step 2: Feature engineering and split
from src.features import add_engineered_features, split_and_balance

df_feat              = add_engineered_features(df)
X_feat, y            = get_X_y(df_feat)
X_train, X_test, y_train, y_test = split_and_balance(X_feat, y)

# Step 3: Train all models
from src.train import train_all

models = train_all(X_train, y_train)

# Step 4: Evaluate all models
from src.evaluate import (
    evaluate_model,
    plot_confusion_matrix,
    plot_precision_recall_curves,
    plot_feature_importance,
    compare_models_bar
)

results = []
for name, model in models.items():
    res = evaluate_model(
        model, X_test, y_test,
        model_name=name.replace('_',' ').title()
    )
    results.append(res)

xgb_result = [r for r in results if 'Xgboost' in r['name']][0]
xgb_model  = models['xgboost']

plot_confusion_matrix(y_test, xgb_result['y_pred'], "XGBoost")
plot_precision_recall_curves(results, y_test)
plot_feature_importance(xgb_model, list(X_feat.columns))
compare_models_bar(results)

# Step 5: Run simulation
print("\n Running real-time simulation...")
from src.simulate import run_simulation

run_simulation(n_transactions=50, fraud_rate=0.12)

print("\n✅ Pipeline complete!")
print("   Check outputs/ folder for all charts and alerts")
print("   To start API run: uvicorn api.app:app --reload --port 8000")