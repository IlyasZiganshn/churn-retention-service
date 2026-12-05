"""
Ablation по группам признаков для Data Fusion Contest 2024.

Скрипт использует функции из baseline_data_fusion.py и по очереди убирает
группы признаков, чтобы понять, какие из них реально дают прирост C-Index.
Синтетический режим:
  python src/ablation_df2024.py --synthetic --model catboost --iterations 100
Реальный запуск:
  python src/ablation_df2024.py --data-dir data/data_fusion_2024 --model catboost
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

import baseline_data_fusion as base


GROUPS = {
    "base_stats": [
        "tx_count", "tx_mean", "tx_std", "tx_per_day", "active_span_days",
    ],
    "amount_logs": [
        "log_tx_sum", "log_tx_abs_sum", "log_tx_max", "log_tx_min", "log_tx_sum_far",
    ],
    "mcc": ["mcc_unique"],
    "recency": ["days_since_last"],
    "windows": [
        "tx_count_last30", "tx_count_prev30", "tx_count_far",
        "log_sum_last30", "log_sum_prev30",
    ],
    "trends": ["log_sum_trend_30_60", "count_trend_30_60"],
    "client": ["customer_age", "employee_count_ord", "bankemplstatus"],
}


def variants():
    yield "all", []
    for name, cols in GROUPS.items():
        yield f"no_{name}", cols


def numeric_frame(feat_train: pd.DataFrame, feat_test: pd.DataFrame):
    """Приводит категориальные колонки к кодам, общим для train и test."""
    train = feat_train.copy()
    test = feat_test.copy()
    for col in train.select_dtypes(include=["object", "category"]).columns:
        combined = pd.concat([train[col].astype(str), test[col].astype(str)], ignore_index=True)
        codes, _ = pd.factorize(combined)
        train[col] = codes[:len(train)]
        test[col] = codes[len(train):]
    return train, test


def score_variant(feat_train, feat_test, train_y, split_mode, model_kind, iterations, drop_cols):
    common = list(feat_train.columns)
    keep = [c for c in common if c not in set(drop_cols)]
    X_tr, y_tr, X_val, y_val = base.time_based_split(feat_train, train_y, mode=split_mode)

    if model_kind == "catboost":
        model = base.fit_catboost(
            X_tr[keep], y_tr, X_val=X_val[keep], y_val=y_val,
            iterations=iterations,
            verbose=False,
        )
        risk = base.predict_catboost(model, X_val[keep])
    elif model_kind == "cox":
        model = base.fit_cox(X_tr[keep], y_tr)
        risk = base.predict_cox(model, X_val[keep])
    elif model_kind == "weibull":
        model = base.fit_weibull(X_tr[keep], y_tr)
        risk = base.predict_weibull(model, X_val[keep])
    else:
        raise ValueError(model_kind)
    return base.eval_cindex(y_val, risk), len(keep)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=str, default=None)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--model", default="catboost", choices=["catboost", "cox", "weibull"])
    ap.add_argument("--split-mode", default="recency", choices=["recency", "report"])
    ap.add_argument("--iterations", type=int, default=1200)
    ap.add_argument("--output", type=str, default=None)
    args = ap.parse_args()

    if args.synthetic:
        train_tx, train_y, test_tx = base.generate_synthetic(n_train=5000, n_test=1000)
    elif args.data_dir:
        train_tx, train_y, test_tx, _ = base.load_real(Path(args.data_dir))
    else:
        ap.error("Нужно указать --data-dir или --synthetic")

    print(">> Feature engineering (один раз на все варианты)...")
    feat_train_raw = base.build_features(train_tx)
    feat_test_raw = base.build_features(test_tx)
    common = sorted(set(feat_train_raw.columns) & set(feat_test_raw.columns))
    feat_train, feat_test = numeric_frame(feat_train_raw[common], feat_test_raw[common])
    print(f"   train features: {feat_train.shape}, test features: {feat_test.shape}")

    rows = []
    for name, drop_cols in variants():
        cindex, n_features = score_variant(
            feat_train, feat_test, train_y, args.split_mode,
            args.model, args.iterations, drop_cols,
        )
        row = {
            "variant": name,
            "dropped_group": ",".join(drop_cols),
            "n_features": n_features,
            "cindex": round(cindex, 4),
        }
        rows.append(row)
        print(f"{name:20s} features={n_features:2d} C-Index={cindex:.4f}")

    out = pd.DataFrame(rows)
    out["delta_vs_all"] = (out.loc[out["variant"] == "all", "cindex"].iloc[0] - out["cindex"]).round(4)

    if args.output:
        out_path = Path(args.output)
    else:
        suffix = "synthetic" if args.synthetic else "real"
        out_path = Path("docs") / f"ablation_{suffix}_{args.model}_{args.split_mode}.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False, encoding="utf-8-sig")
    print("OK:", out_path.resolve())


if __name__ == "__main__":
    main()
