"""
Когортный анализ дрейфа для Data Fusion Contest 2024.

Для каждой отчётной когорты считает долю событий и средние значения ключевых
признаков, а между соседними когортами — Population Stability Index (PSI).
PSI > 0,1 обычно считается заметным сдвигом, PSI > 0,25 — сильным.

Проверка на синтетике:
  python src/cohort_drift_df2024.py --synthetic
Реальный запуск:
  python src/cohort_drift_df2024.py --data-dir data/data_fusion_2024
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


WATCH_COLUMNS = [
    "days_since_last",
    "tx_count",
    "log_tx_sum",
    "log_sum_last30",
    "log_sum_trend_30_60",
    "mcc_unique",
]


def psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    if len(expected) < bins or len(actual) < bins:
        return float("nan")
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    e = np.histogram(expected, bins=edges)[0] / len(expected)
    a = np.histogram(actual, bins=edges)[0] / len(actual)
    e = np.clip(e, 1e-6, None)
    a = np.clip(a, 1e-6, None)
    return float(np.sum((a - e) * np.log(a / e)))


def build_cohorts(train_tx, train_y):
    feat = base.build_features(train_tx)
    data = feat.merge(train_y, on=base.USER_ID, how="inner")

    if "report" not in data.columns:
        # Синтетика: заменяем отчёт на шесть когорт по давности последней транзакции.
        data["report"] = pd.qcut(
            data["days_since_last"].rank(method="first"),
            6, labels=range(1, 7),
        ).astype(int)

    cohort_rows = []
    for report, group in data.groupby("report", sort=True):
        row = {
            "report": report,
            "n_clients": len(group),
            "event_rate": round(float(group[base.TARGET_EVENT].mean()), 4),
            "mean_time": round(float(group[base.TARGET_TIME].mean()), 2),
        }
        for col in WATCH_COLUMNS:
            if col in group.columns:
                row[f"mean_{col}"] = round(float(group[col].mean()), 4)
        cohort_rows.append(row)
    return data, pd.DataFrame(cohort_rows)


def build_psi(data: pd.DataFrame) -> pd.DataFrame:
    rows = []
    reports = sorted(data["report"].unique())
    for prev, cur in zip(reports, reports[1:]):
        old = data[data["report"] == prev]
        new = data[data["report"] == cur]
        row = {"from_report": prev, "to_report": cur}
        for col in WATCH_COLUMNS:
            if col in data.columns:
                row[f"psi_{col}"] = round(psi(old[col].values, new[col].values), 4)
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=str, default=None)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--output-dir", type=str, default="docs")
    args = ap.parse_args()

    if args.synthetic:
        train_tx, train_y, _ = base.generate_synthetic(n_train=5000, n_test=1000)
    elif args.data_dir:
        train_tx, train_y, _, _ = base.load_real(Path(args.data_dir))
    else:
        ap.error("Нужно указать --data-dir или --synthetic")

    data, cohorts = build_cohorts(train_tx, train_y)
    drift = build_psi(data)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cohorts_path = out_dir / "cohort_summary.csv"
    drift_path = out_dir / "cohort_psi.csv"
    cohorts.to_csv(cohorts_path, index=False, encoding="utf-8-sig")
    drift.to_csv(drift_path, index=False, encoding="utf-8-sig")
    print(cohorts.to_string(index=False))
    print()
    print(drift.to_string(index=False))
    print("OK:", cohorts_path.resolve())
    print("OK:", drift_path.resolve())


if __name__ == "__main__":
    main()
