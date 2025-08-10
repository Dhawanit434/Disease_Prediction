# src/data_preprocessing.py
import argparse
from pathlib import Path
import json
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer

def load_data(path):
    df = pd.read_csv(path)
    return df

def fix_missing_zeros(df, cols):
    # In Pima dataset, zeros in certain columns mean missing
    for c in cols:
        df[c] = df[c].replace(0, np.nan)
    return df

def main(args):
    p = Path(args.input)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    df = load_data(p)
    # expected columns for Pima dataset
    # ['Pregnancies','Glucose','BloodPressure','SkinThickness','Insulin','BMI','DiabetesPedigreeFunction','Age','Outcome']
    target = args.target or 'Outcome'
    if target not in df.columns:
        raise ValueError(f"Target {target} not found in dataset columns")

    # treat zeros as missing for specific columns
    zero_missing = ['Glucose','BloodPressure','SkinThickness','Insulin','BMI']
    df = fix_missing_zeros(df, zero_missing)

    # Basic imputation for missing values (median)
    numeric_cols = df.drop(columns=[target]).select_dtypes(include=['number']).columns.tolist()

    num_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    preprocessor = ColumnTransformer([
        ('num', num_pipeline, numeric_cols)
    ])

    X = df.drop(columns=[target])
    y = df[target]

    # split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, stratify=y, random_state=args.random_state
    )

    # fit preprocessor on train
    preprocessor.fit(X_train)
    X_train_tr = preprocessor.transform(X_train)
    X_test_tr = preprocessor.transform(X_test)

    # create DataFrames with column names
    feature_names = numeric_cols
    X_train_df = pd.DataFrame(X_train_tr, columns=feature_names)
    X_test_df = pd.DataFrame(X_test_tr, columns=feature_names)

    # save
    X_train_df.to_csv(out / 'X_train_processed.csv', index=False)
    X_test_df.to_csv(out / 'X_test_processed.csv', index=False)
    y_train.to_csv(out / 'y_train.csv', index=False)
    y_test.to_csv(out / 'y_test.csv', index=False)

    joblib.dump(preprocessor, out / 'preprocessor.joblib')

    metadata = {
        'target': target,
        'feature_names': feature_names,
        'numeric_cols': numeric_cols,
        'zero_missing': zero_missing
    }
    with open(out / 'metadata.json', 'w') as f:
        json.dump(metadata, f, indent=2)

    print("Preprocessing done. Artifacts saved to", out)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True)
    parser.add_argument('--out_dir', default='artifacts')
    parser.add_argument('--target', default='Outcome')
    parser.add_argument('--test_size', type=float, default=0.2)
    parser.add_argument('--random_state', type=int, default=42)
    args = parser.parse_args()
    main(args)
