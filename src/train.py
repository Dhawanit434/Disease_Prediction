import pandas as pd
import joblib
import argparse
import os
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score, classification_report
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

def main(args):
    # Paths
    data_path = args.data
    model_dir = os.path.join(args.artifacts, "models")
    os.makedirs(model_dir, exist_ok=True)

    # Load data
    print(f"Loading dataset from {data_path}...")
    df = pd.read_csv(data_path)

    # Assuming last column is target
    X = df.iloc[:, :-1]
    y = df.iloc[:, -1]

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Models & parameters
    models = {
        "RandomForest": RandomForestClassifier(random_state=42),
        "XGBoost": XGBClassifier(random_state=42, eval_metric="logloss", use_label_encoder=False)
    }

    params = {
        "RandomForest": {
            "n_estimators": [100, 200],
            "max_depth": [None, 5, 10]
        },
        "XGBoost": {
            "n_estimators": [50, 100],
            "max_depth": [3, 5],
            "learning_rate": [0.05, 0.1]
        }
    }

    best_model = None
    best_score = 0
    best_name = None

    # Train & evaluate
    for name, model in models.items():
        print(f"\nTraining {name}...")
        clf = GridSearchCV(model, params[name], cv=3, scoring="accuracy", n_jobs=-1)
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        print(f"{name} Accuracy: {acc:.4f}")
        print(classification_report(y_test, y_pred))

        if acc > best_score:
            best_score = acc
            best_model = clf.best_estimator_
            best_name = name

    # Save best model
    model_path = os.path.join(model_dir, "best_model.joblib")
    joblib.dump(best_model, model_path)
    print(f"\nBest model: {best_name} (Accuracy: {best_score:.4f})")
    print(f"Saved best model to {model_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="data/diabetes.csv", help="Path to dataset")
    parser.add_argument("--artifacts", type=str, default="artifacts", help="Artifacts directory")
    args = parser.parse_args()

    main(args)
