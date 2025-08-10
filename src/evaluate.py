# src/evaluate.py
import argparse
from pathlib import Path
import joblib
import pandas as pd
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import json

def main(args):
    art = Path(args.artifacts)
    X_test = pd.read_csv(art / 'X_test_processed.csv')
    y_test = pd.read_csv(art / 'y_test.csv', header=0).squeeze()
    model = joblib.load(art / 'best_model.joblib')

    preds = model.predict(X_test)
    probs = model.predict_proba(X_test)[:,1] if hasattr(model, 'predict_proba') else None

    report = classification_report(y_test, preds, output_dict=True)
    auc = roc_auc_score(y_test, probs) if probs is not None else None

    with open(art / 'test_metrics.json','w') as f:
        json.dump({'classification_report': report, 'roc_auc': auc}, f, indent=2)

    cm = confusion_matrix(y_test, preds)
    plt.figure(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.xlabel('Predicted'); plt.ylabel('Actual'); plt.title('Confusion Matrix')
    plt.savefig(art / 'confusion_matrix.png', bbox_inches='tight')
    print("Evaluation saved to", art)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--artifacts', default='artifacts')
    args = parser.parse_args()
    main(args)
