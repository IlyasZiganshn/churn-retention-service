"""
Baseline для Kaggle Playground Series S6E3 — Predict Customer Churn.
Данные — синтезированный IBM Telco Churn, ~594k train / ~396k test.
Метрика — ROC-AUC. Модель — LightGBM с 5-fold CV.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
import lightgbm as lgb

DATA = Path(__file__).resolve().parent.parent / "data" / "s6e3"
OUT_SUB = DATA / "submission_baseline_v1.csv"

TARGET = "Churn"
ID = "id"

CATEGORICAL = [
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod",
]


def load():
    tr = pd.read_csv(DATA / "train.csv")
    te = pd.read_csv(DATA / "test.csv")
    tr[TARGET] = (tr[TARGET] == "Yes").astype(np.int8)
    for df in (tr, te):
        for c in CATEGORICAL:
            df[c] = df[c].astype("category")
    return tr, te


def cv(tr: pd.DataFrame, te: pd.DataFrame, n_splits: int = 5, seed: int = 42):
    features = [c for c in tr.columns if c not in (ID, TARGET)]
    X, y = tr[features], tr[TARGET].values
    X_test = te[features]

    oof = np.zeros(len(X))
    preds = np.zeros(len(X_test))

    params = dict(
        objective="binary",
        metric="auc",
        learning_rate=0.05,
        num_leaves=63,
        min_data_in_leaf=100,
        feature_fraction=0.9,
        bagging_fraction=0.9,
        bagging_freq=1,
        verbose=-1,
        n_jobs=-1,
        seed=seed,
    )

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for fold, (idx_tr, idx_va) in enumerate(skf.split(X, y), 1):
        d_tr = lgb.Dataset(X.iloc[idx_tr], y[idx_tr], categorical_feature=CATEGORICAL)
        d_va = lgb.Dataset(X.iloc[idx_va], y[idx_va], categorical_feature=CATEGORICAL)
        model = lgb.train(
            params, d_tr, num_boost_round=3000, valid_sets=[d_va],
            callbacks=[lgb.early_stopping(100), lgb.log_evaluation(0)],
        )
        oof[idx_va] = model.predict(X.iloc[idx_va], num_iteration=model.best_iteration)
        preds += model.predict(X_test, num_iteration=model.best_iteration) / n_splits
        print(f"[fold {fold}] AUC = {roc_auc_score(y[idx_va], oof[idx_va]):.5f}, "
              f"best_iter = {model.best_iteration}")

    print(f"\nOOF AUC = {roc_auc_score(y, oof):.5f}")
    return preds


def main():
    print(">> Loading...")
    tr, te = load()
    print(f"   train {tr.shape}, test {te.shape}, positive rate {tr[TARGET].mean():.4f}")

    print(">> CV...")
    preds = cv(tr, te)

    print(">> Saving submission...")
    sub = pd.DataFrame({ID: te[ID].values, TARGET: preds})
    sub.to_csv(OUT_SUB, index=False)
    print(f"   {OUT_SUB} ({sub.shape})")


if __name__ == "__main__":
    main()
