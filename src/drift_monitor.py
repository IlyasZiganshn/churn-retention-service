"""Мониторинг дрейфа признаков через Population Stability Index.

Эталонные распределения сохраняются в JSON: для каждого признака хранятся
границы интервалов и доли наблюдений. Сервис сравнивает новый поток с эталоном
без доступа к обучающей выборке.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


DEFAULT_COLUMNS = [
    "days_since_last",
    "tx_count",
    "log_tx_sum",
    "log_sum_last30",
    "log_sum_trend_30_60",
    "mcc_unique",
]
DEFAULT_BINS = 10
WARN_PSI = 0.10
CRITICAL_PSI = 0.25


def _edges(values: np.ndarray, bins: int) -> np.ndarray:
    edges = np.unique(np.quantile(values, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        raise ValueError("Недостаточно разброса значений для построения интервалов")
    # np.histogram игнорирует последнюю границу, поэтому расширяем её.
    edges[-1] = np.nextafter(edges[-1], np.inf)
    return edges


def _fractions(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    counts = np.histogram(values, bins=edges)[0].astype(float)
    return np.clip(counts / max(len(values), 1), 1e-6, None)


def build_reference(
    data: pd.DataFrame,
    columns: Iterable[str] = DEFAULT_COLUMNS,
    bins: int = DEFAULT_BINS,
) -> dict:
    """Строит эталонные распределения по историческим наблюдениям."""
    reference = {"bins": bins, "columns": {}}
    for column in columns:
        if column not in data.columns:
            continue
        values = data[column].dropna().to_numpy(dtype=float)
        if len(values) < bins:
            continue
        edges = _edges(values, bins)
        reference["columns"][column] = {
            "edges": edges.tolist(),
            "expected": _fractions(values, edges).tolist(),
        }
    if not reference["columns"]:
        raise ValueError("Не найдено ни одного пригодного признака")
    return reference


def psi(reference_column: dict, actual: np.ndarray) -> float:
    """PSI между сохранённым эталоном и новыми значениями признака."""
    actual = np.asarray(actual, dtype=float)
    actual = actual[np.isfinite(actual)]
    if len(actual) == 0:
        raise ValueError("Пустой поток значений")
    edges = np.asarray(reference_column["edges"], dtype=float)
    expected = np.asarray(reference_column["expected"], dtype=float)
    observed = _fractions(actual, edges)
    return float(np.sum((observed - expected) * np.log(observed / expected)))


def evaluate(reference: dict, current: pd.DataFrame) -> dict:
    """Возвращает PSI по признакам и общий статус тревоги."""
    per_feature = {}
    for column, ref_column in reference["columns"].items():
        if column not in current.columns:
            continue
        values = current[column].dropna().to_numpy(dtype=float)
        if len(values) == 0:
            continue
        per_feature[column] = round(psi(ref_column, values), 4)
    if not per_feature:
        raise ValueError("Нет общих признаков между эталоном и потоком")

    max_psi_value = max(per_feature.values())
    if max_psi_value >= CRITICAL_PSI:
        status = "critical"
    elif max_psi_value >= WARN_PSI:
        status = "warning"
    else:
        status = "ok"
    return {
        "status": status,
        "max_psi": max_psi_value,
        "psi_by_feature": per_feature,
        "thresholds": {"warning": WARN_PSI, "critical": CRITICAL_PSI},
    }


def save_reference(reference: dict, path: Path | str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(reference, file, ensure_ascii=False, indent=2)


def load_reference(path: Path | str) -> dict:
    with Path(path).open("r", encoding="utf-8") as file:
        return json.load(file)
