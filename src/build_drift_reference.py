"""Строит эталон распределений признаков для сервиса мониторинга дрейфа."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

import baseline_data_fusion as base
from drift_monitor import DEFAULT_COLUMNS, build_reference, save_reference


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-dir",
        default=str(Path(__file__).resolve().parents[1] / "data" / "data_fusion_2024"),
    )
    parser.add_argument(
        "--output",
        default=str(Path(__file__).resolve().parents[1] / "docs" / "drift_reference.json"),
    )
    args = parser.parse_args()

    train_tx, _, _, _ = base.load_real(Path(args.data_dir))
    features = base.build_features(train_tx)
    columns = [column for column in DEFAULT_COLUMNS if column in features.columns]
    reference = build_reference(features[columns])
    save_reference(reference, args.output)
    print("OK:", Path(args.output).resolve())
    print("Признаки:", ", ".join(reference["columns"]))


if __name__ == "__main__":
    main()
