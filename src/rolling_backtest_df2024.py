"""
Скользящий backtest по отчётным когортам Data Fusion 2024.

Для каждого отчёта k модель обучается на всех предыдущих отчётах и отдельно
только на последних --window отчётах. Обе модели оцениваются на отчёте k.
Сравнение показывает, помогает ли ограничение обучающего окна при смене
поведения клиентов. Ранняя остановка не используется: валидация применяется
только для финальной оценки.

Запуск:
  python src/rolling_backtest_df2024.py --data-dir data/data_fusion_2024
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

import baseline_data_fusion as base
from ablation_df2024 import numeric_frame


def fit_and_score(feat_train, y_train, feat_val, y_val, iterations):
    merged = feat_train.merge(y_train, on=base.USER_ID, how="inner")
    X_train = merged.drop(columns=[base.TARGET_TIME, base.TARGET_EVENT, "report"])
    model = base.fit_catboost(
        X_train,
        merged[[base.USER_ID, base.TARGET_TIME, base.TARGET_EVENT]],
        iterations=iterations,
        verbose=False,
    )
    X_val = feat_val.drop(columns=["report"])
    risk = base.predict_catboost(model, X_val)
    return base.eval_cindex(y_val, risk)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=str, required=True)
    ap.add_argument("--window", type=int, default=4)
    ap.add_argument("--iterations", type=int, default=300)
    ap.add_argument("--output", type=str, default="docs/rolling_backtest.csv")
    args = ap.parse_args()

    train_tx, train_y, _, _ = base.load_real(Path(args.data_dir))
    print(">> Feature engineering...")
    feat = base.build_features(train_tx)
    feat, _ = numeric_frame(feat, feat.iloc[:0])
    if "report" not in feat.columns:
        raise RuntimeError("В признаках нет колонки report")

    rows = []
    for cutoff in sorted(feat["report"].unique())[3:]:
        val = feat[feat["report"] == cutoff]
        y_val = val.merge(train_y, on=base.USER_ID, how="inner")[
            [base.USER_ID, base.TARGET_TIME, base.TARGET_EVENT]
        ]
        if len(y_val) < 100:
            continue

        pooled = feat[feat["report"] < cutoff]
        recent = feat[(feat["report"] < cutoff) & (feat["report"] >= cutoff - args.window)]
        c_pooled = fit_and_score(pooled, train_y, val, y_val, args.iterations)
        c_recent = fit_and_score(recent, train_y, val, y_val, args.iterations)
        rows.append({
            "holdout_report": cutoff,
            "n_holdout": len(y_val),
            "n_train_pooled": len(pooled),
            "n_train_recent": len(recent),
            "cindex_pooled": round(c_pooled, 4),
            "cindex_recent": round(c_recent, 4),
            "delta_recent_minus_pooled": round(c_recent - c_pooled, 4),
        })
        print(f"report {cutoff:2d}: pooled={c_pooled:.4f} recent={c_recent:.4f} "
              f"delta={c_recent - c_pooled:+.4f}")

    out = pd.DataFrame(rows)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False, encoding="utf-8-sig")
    print("OK:", out_path.resolve())


if __name__ == "__main__":
    main()
