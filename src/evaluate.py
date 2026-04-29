import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.metrics import (
    classification_report, confusion_matrix,
    precision_recall_curve, roc_auc_score,
    average_precision_score, f1_score
)
import joblib

os.makedirs("outputs", exist_ok=True)

def evaluate_model(model, X_test, y_test, model_name="Model", threshold=0.5):
    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= threshold).astype(int)
    pr_auc  = average_precision_score(y_test, y_prob)
    roc_auc = roc_auc_score(y_test, y_prob)
    f1      = f1_score(y_test, y_pred)
    print(f"\n{'='*50}")
    print(f"📊 {model_name} Evaluation (threshold={threshold})")
    print(f"{'='*50}")
    print(f"  PR-AUC  : {pr_auc:.4f}")
    print(f"  ROC-AUC : {roc_auc:.4f}")
    print(f"  F1 Score: {f1:.4f}")
    print(f"\nClassification Report:\n")
    print(classification_report(y_test, y_pred, target_names=['Legit', 'Fraud']))
    return {
        'name': model_name,
        'pr_auc': pr_auc,
        'roc_auc': roc_auc,
        'f1': f1,
        'y_prob': y_prob,
        'y_pred': y_pred
    }

def plot_confusion_matrix(y_test, y_pred, model_name="Model"):
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Reds',
                xticklabels=['Legit', 'Fraud'],
                yticklabels=['Legit', 'Fraud'], ax=ax)
    ax.set_title(f'Confusion Matrix — {model_name}', fontsize=14, fontweight='bold')
    ax.set_ylabel('Actual')
    ax.set_xlabel('Predicted')
    plt.tight_layout()
    path = f"outputs/confusion_matrix_{model_name.replace(' ','_')}.png"
    plt.savefig(path, dpi=150)
    plt.show()
    print(f"✅ Saved: {path}")

def plot_precision_recall_curves(results_list, y_test):
    fig, ax = plt.subplots(figsize=(9, 6))
    colors = ['#E63946', '#2A9D8F', '#F4A261']
    for i, res in enumerate(results_list):
        prec, rec, _ = precision_recall_curve(y_test, res['y_prob'])
        ax.plot(rec, prec, color=colors[i], lw=2,
                label=f"{res['name']} (PR-AUC={res['pr_auc']:.3f})")
    baseline = y_test.mean()
    ax.axhline(y=baseline, color='gray', linestyle='--', label=f'Baseline ({baseline:.3f})')
    ax.set_xlabel('Recall', fontsize=12)
    ax.set_ylabel('Precision', fontsize=12)
    ax.set_title('Precision-Recall Curves — All Models', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("outputs/pr_curves_comparison.png", dpi=150)
    plt.show()
    print("✅ Saved: outputs/pr_curves_comparison.png")

def plot_feature_importance(model, feature_names, top_n=20):
    importances = model.feature_importances_
    indices = np.argsort(importances)[-top_n:]
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(range(top_n), importances[indices], color='#E63946', alpha=0.8)
    ax.set_yticks(range(top_n))
    ax.set_yticklabels([feature_names[i] for i in indices], fontsize=10)
    ax.set_xlabel('Feature Importance (XGBoost)', fontsize=12)
    ax.set_title(f'Top {top_n} Most Important Features', fontsize=14, fontweight='bold')
    ax.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    plt.savefig("outputs/feature_importance.png", dpi=150)
    plt.show()
    print("✅ Saved: outputs/feature_importance.png")

def compare_models_bar(results_list):
    names    = [r['name'] for r in results_list]
    pr_aucs  = [r['pr_auc'] for r in results_list]
    roc_aucs = [r['roc_auc'] for r in results_list]
    f1s      = [r['f1'] for r in results_list]
    x = np.arange(len(names))
    width = 0.25
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(x - width, pr_aucs,  width, label='PR-AUC',  color='#E63946', alpha=0.85)
    ax.bar(x,         roc_aucs, width, label='ROC-AUC', color='#2A9D8F', alpha=0.85)
    ax.bar(x + width, f1s,      width, label='F1 Score', color='#F4A261', alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=11)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title('Model Comparison — All Metrics', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(axis='y', alpha=0.3)
    for bar in ax.patches:
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + 0.01,
                f'{bar.get_height():.3f}',
                ha='center', va='bottom', fontsize=8)
    plt.tight_layout()
    plt.savefig("outputs/model_comparison.png", dpi=150)
    plt.show()
    print("✅ Saved: outputs/model_comparison.png")