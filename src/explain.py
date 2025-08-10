# src/explain.py
import argparse
from pathlib import Path
import joblib
import pandas as pd
import shap
import matplotlib.pyplot as plt
import numpy as np

def main(args):
    art = Path(args.artifacts)
    preprocessor = joblib.load(art / 'preprocessor.joblib')
    X_train = pd.read_csv(art / 'X_train_processed.csv')
    model = joblib.load(art / 'best_model.joblib')

    # use a background sample
    background = X_train.sample(n=min(200, len(X_train)), random_state=42)

    # Choose explainer based on model type
    try:
        explainer = shap.Explainer(model, background)
        # compute shap values for background (or for a subset)
        shap_values = explainer(background)
        plt.figure(figsize=(8,6))
        shap.plots.bar(shap_values, max_display=15, show=False)
        plt.tight_layout()
        plt.savefig(art / 'shap_summary.png', dpi=200)
        print("Saved SHAP summary to", art / 'shap_summary.png')
    except Exception as e:
        print("SHAP explanation failed:", e)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--artifacts', default='artifacts')
    args = parser.parse_args()
    main(args)
