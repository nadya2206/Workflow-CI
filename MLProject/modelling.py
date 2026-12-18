"""
modelling.py (versi MLProject untuk CI)
Dijalankan oleh:  mlflow run MLProject --env-manager=local
- Tracking URI diambil dari environment (MLFLOW_TRACKING_URI) yang diatur di workflow CI,
  sehingga tidak perlu server MLflow terpisah.
- Memakai autolog + log metrik test manual.
"""
import argparse
import os

import mlflow
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

TARGET = "Churn"


def main(args):
    here = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(here, args.data_dir)

    train = pd.read_csv(os.path.join(data_dir, "train.csv"))
    test = pd.read_csv(os.path.join(data_dir, "test.csv"))
    X_train, y_train = train.drop(columns=[TARGET]).astype("float64"), train[TARGET]
    X_test, y_test = test.drop(columns=[TARGET]).astype("float64"), test[TARGET]

    # Autolog mencatat parameter, metrik training, dan model (artifact path: "model")
    mlflow.sklearn.autolog()

    # Saat dijalankan lewat `mlflow run`, run sudah dibuat otomatis dan dipakai di sini
    with mlflow.start_run():
        model = RandomForestClassifier(
            n_estimators=args.n_estimators,
            max_depth=args.max_depth,
            min_samples_split=args.min_samples_split,
            random_state=42,
        )
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]
        mlflow.log_metric("test_accuracy", accuracy_score(y_test, y_pred))
        mlflow.log_metric("test_precision", precision_score(y_test, y_pred))
        mlflow.log_metric("test_recall", recall_score(y_test, y_pred))
        mlflow.log_metric("test_f1", f1_score(y_test, y_pred))
        mlflow.log_metric("test_roc_auc", roc_auc_score(y_test, y_proba))
        print("Test accuracy:", round(accuracy_score(y_test, y_pred), 4))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="telco_churn_preprocessing")
    parser.add_argument("--n_estimators", type=int, default=200)
    parser.add_argument("--max_depth", type=int, default=12)
    parser.add_argument("--min_samples_split", type=int, default=5)
    main(parser.parse_args())
