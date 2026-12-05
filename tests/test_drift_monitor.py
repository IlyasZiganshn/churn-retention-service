import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from drift_monitor import build_reference, evaluate, load_reference, psi, save_reference  # noqa: E402


def test_psi_zero_for_same_distribution():
    values = np.linspace(0, 100, 1000)
    reference = build_reference(pd.DataFrame({"tx_count": values}), ["tx_count"])
    assert psi(reference["columns"]["tx_count"], values) == pytest.approx(0, abs=1e-3)


def test_psi_detects_strong_shift():
    reference = build_reference(
        pd.DataFrame({"tx_count": np.linspace(0, 100, 1000)}), ["tx_count"]
    )
    shifted = np.linspace(1000, 1100, 1000)
    assert psi(reference["columns"]["tx_count"], shifted) > 0.25


def test_evaluate_statuses():
    reference = build_reference(
        pd.DataFrame({"tx_count": np.linspace(0, 100, 1000)}), ["tx_count"]
    )
    stable = evaluate(reference, pd.DataFrame({"tx_count": np.linspace(0, 100, 1000)}))
    shifted = evaluate(reference, pd.DataFrame({"tx_count": np.linspace(1000, 1100, 1000)}))
    assert stable["status"] == "ok"
    assert shifted["status"] == "critical"


def test_reference_roundtrip(tmp_path):
    reference = build_reference(
        pd.DataFrame({"tx_count": np.linspace(0, 100, 1000)}), ["tx_count"]
    )
    path = tmp_path / "reference.json"
    save_reference(reference, path)
    loaded = load_reference(path)
    assert loaded["columns"].keys() == reference["columns"].keys()
    assert loaded["bins"] == reference["bins"]


def test_real_reference_exists():
    path = ROOT / "docs" / "drift_reference.json"
    assert path.exists()
    reference = load_reference(path)
    assert "days_since_last" in reference["columns"]
    assert "tx_count" in reference["columns"]
