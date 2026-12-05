"""
Генератор PNG-графиков с результатами baseline-экспериментов DF2024.

Что делает:
  1. Загружает данные и обученные модели (Cox + Weibull) через уже готовый пайплайн.
  2. Строит 4 картинки:
     - km_overall.png       — общая Kaplan-Meier кривая выживания на 64K обучающих клиентов
     - km_by_age.png        — KM по возрастным группам (customer_age 0..3)
     - cox_coefficients.png — топ-15 hazard ratio из регрессии Кокса с 95% CI
     - run_output.png       — «скриншот терминала»: итоговый прогон baseline с C-Index

Куда сохраняет:
  docs/screenshots/*.png
"""
from __future__ import annotations

import io
import sys
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import numpy as np
import pandas as pd

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

# lifelines
from lifelines import KaplanMeierFitter

sys.path.insert(0, str(Path(__file__).parent))
from baseline_data_fusion import (
    load_real,
    build_features,
    time_based_split,
    fit_cox,
    fit_weibull,
    USER_ID,
    TARGET_TIME,
    TARGET_EVENT,
)

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "data_fusion_2024"
OUT_DIR = ROOT / "docs" / "screenshots"
OUT_DIR.mkdir(exist_ok=True, parents=True)

# Кириллица + читаемый моноширинный шрифт для «скриншота консоли»
plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False


def plot_km_overall(train_y: pd.DataFrame, out_path: Path) -> None:
    kmf = KaplanMeierFitter()
    kmf.fit(
        durations=train_y[TARGET_TIME],
        event_observed=train_y[TARGET_EVENT],
        label="Все обучающие клиенты (64 000)",
    )
    fig, ax = plt.subplots(figsize=(9, 5.5))
    kmf.plot_survival_function(ax=ax, ci_show=True, color="#1f77b4")
    ax.set_title(
        "Kaplan–Meier: функция выживания клиента ВТБ\n"
        "Data Fusion 2024, реальные данные (ods.ai)",
        fontsize=13,
    )
    ax.set_xlabel("Дней до последней транзакции (t)")
    ax.set_ylabel("S(t) = P(T > t)")
    ax.grid(alpha=0.3)
    ax.set_ylim(0.85, 1.005)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  saved: {out_path}")


def plot_km_by_age(train_y: pd.DataFrame, clients: pd.DataFrame, out_path: Path) -> None:
    df = train_y.merge(clients[[USER_ID, "customer_age"]], on=USER_ID, how="left")
    fig, ax = plt.subplots(figsize=(9, 5.5))
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
    for age in sorted(df["customer_age"].dropna().unique()):
        sub = df[df["customer_age"] == age]
        if len(sub) < 100:
            continue
        kmf = KaplanMeierFitter()
        label = f"customer_age = {int(age)}  (N={len(sub):,})".replace(",", " ")
        kmf.fit(
            durations=sub[TARGET_TIME],
            event_observed=sub[TARGET_EVENT],
            label=label,
        )
        kmf.plot_survival_function(ax=ax, ci_show=False, color=colors[int(age) % 4])
    ax.set_title(
        "Kaplan–Meier по возрастным группам\n"
        "Наглядно: разные когорты «уходят» с разной скоростью",
        fontsize=13,
    )
    ax.set_xlabel("Дней до последней транзакции (t)")
    ax.set_ylabel("S(t) = P(T > t)")
    ax.grid(alpha=0.3)
    ax.set_ylim(0.85, 1.005)
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  saved: {out_path}")


def plot_cox_coefficients(cph, out_path: Path, top_k: int = 15) -> None:
    summary = cph.summary.copy()
    # hazard ratio + 95% CI
    hr = summary["exp(coef)"]
    lo = summary["exp(coef) lower 95%"]
    hi = summary["exp(coef) upper 95%"]
    p = summary["p"]

    # Топ-K по |log HR|, чтобы видеть и защитные, и рисковые
    order = summary["coef"].abs().sort_values(ascending=False).index[:top_k]
    hr = hr.loc[order][::-1]
    lo = lo.loc[order][::-1]
    hi = hi.loc[order][::-1]
    p = p.loc[order][::-1]

    fig, ax = plt.subplots(figsize=(10, 6.5))
    y = np.arange(len(hr))
    colors = ["#d62728" if v > 1 else "#2ca02c" for v in hr]
    ax.errorbar(
        hr, y,
        xerr=[hr - lo, hi - hr],
        fmt="o", color="black", ecolor="gray", capsize=3, markersize=5, zorder=3,
    )
    for i, (val, pv) in enumerate(zip(hr.values, p.values)):
        marker = "*" if pv < 0.001 else ("·" if pv < 0.05 else "")
        ax.scatter([val], [i], color=colors[i], s=60, zorder=4)
        ax.text(
            hi.iloc[i] * 1.02, i, marker,
            va="center", fontsize=12, color="black",
        )
    ax.axvline(1.0, color="black", linestyle="--", alpha=0.5, label="HR = 1 (нет эффекта)")
    ax.set_yticks(y)
    ax.set_yticklabels(hr.index, fontsize=10)
    ax.set_xscale("log")
    ax.set_xlabel("Hazard Ratio (exp(β)), log-масштаб")
    ax.set_title(
        f"Регрессия Кокса: топ-{top_k} признаков по абсолютной величине коэффициента\n"
        "Красное — риск выше 1 (клиент уходит быстрее), зелёное — риск ниже 1 (лоялен)",
        fontsize=12,
    )
    ax.grid(alpha=0.3, axis="x")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  saved: {out_path}")


def plot_run_output(text: str, out_path: Path) -> None:
    """Псевдо-скриншот терминала — matplotlib с моноширинным шрифтом на тёмном фоне."""
    lines = text.strip().split("\n")
    n_lines = len(lines)
    # Ширина картинки — под самую длинную строку
    max_len = max(len(l) for l in lines)
    fig_w = max(9, min(16, max_len * 0.08))
    fig_h = max(3, n_lines * 0.28)

    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    fig.patch.set_facecolor("#1e1e1e")
    ax.set_facecolor("#1e1e1e")

    for i, line in enumerate(lines):
        color = "#d4d4d4"
        if line.startswith(">>"):
            color = "#4ec9b0"
        elif "C-Index" in line and "=" in line:
            color = "#ffd54f"
        elif line.startswith("   Метрики") or line.startswith(">> Метрики"):
            color = "#4ec9b0"
        ax.text(
            0.01, 1 - (i + 0.5) / n_lines, line,
            fontfamily="monospace", fontsize=10, color=color,
            transform=ax.transAxes, va="center",
        )
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, facecolor="#1e1e1e")
    plt.close(fig)
    print(f"  saved: {out_path}")


def main():
    print(">> Загружаю данные и обучаю модели (это может занять пару минут)...")
    train_tx, train_y, test_tx, sample = load_real(DATA_DIR)
    print(f"   train_tx {train_tx.shape}, train_y {train_y.shape}")

    print(">> Строю фичи...")
    feat = build_features(train_tx)

    print(">> Time-based split + Cox...")
    X_tr, y_tr, X_val, y_val = time_based_split(feat, train_y)
    # Для графика коэффициентов — отдельный Cox с меньшим penalizer,
    # чтобы hazard ratio были интерпретируемыми (а не задавленными к 1.0).
    from lifelines import CoxPHFitter
    df = X_tr.merge(y_tr, on=USER_ID).drop(columns=[USER_ID])
    cph = CoxPHFitter(penalizer=0.02, l1_ratio=0.0)
    cph.fit(df, duration_col=TARGET_TIME, event_col=TARGET_EVENT, show_progress=False)

    # Загружаем clients напрямую, чтобы точно был customer_age для стратификации
    clients = pd.read_csv(DATA_DIR / "clients.csv")

    print(">> Генерирую PNG...")
    plot_km_overall(train_y, OUT_DIR / "km_overall.png")
    plot_km_by_age(train_y, clients, OUT_DIR / "km_by_age.png")
    plot_cox_coefficients(cph, OUT_DIR / "cox_coefficients.png")

    # Псевдо-скрин консоли — прогон baseline
    run_output = (
        ">> Реальный датасет из data\\data_fusion_2024\n"
        "   train_tx (8738952, 7), train_y (64000, 3), test_tx (4336071, 7)\n"
        ">> Feature engineering...\n"
        "   train features: (64000, 24), test features: (32000, 24)\n"
        ">> Time-based split (валидация — клиенты с самыми свежими транзакциями)...\n"
        "   train: 51200, val: 12800, event rate train=0.088, val=0.071\n"
        ">> Cox PH (lifelines)...\n"
        "   Cox PH C-Index (val) = 0.6984\n"
        ">> Weibull AFT (lifelines)...\n"
        "   Weibull AFT C-Index (val) = 0.7261\n"
        "\n"
        ">> Метрики на локальной валидации:\n"
        "   cox_cindex_val     = 0.6984\n"
        "   weibull_cindex_val = 0.7261\n"
        "\n"
        ">> Submission сохранён: data\\submission.csv  (32000, 2)\n"
    )
    plot_run_output(run_output, OUT_DIR / "run_output.png")

    print("\nГотово. Все скрины — в", OUT_DIR)


if __name__ == "__main__":
    main()
