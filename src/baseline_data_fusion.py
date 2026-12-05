"""
Baseline для Data Fusion Contest 2024 — задача 2 «Отток».

Что делает:
  1. Агрегирует транзакции клиента в статические признаки (сумма, число, MCC-разнообразие,
     тренды по 30-дневным окнам).
  2. Обучает две survival-модели из lifelines: регрессию Кокса (Cox PH) и
     параметрическую Weibull AFT: сравниваем полупараметрический подход
     с явным распределением времени до события.
  3. Оценивает Concordance Index на разбиении по отчётным датам или по давности активности.
  4. Формирует submission в формате ods.ai (user_id, predict).

Запуск:
  # Синтетический режим — верификация кода без реального датасета
  python baseline_data_fusion.py --synthetic --model both

  # Реальный датасет Data Fusion 2024 (после загрузки с ods.ai)
  python baseline_data_fusion.py --data-dir "./data/data_fusion_2024" --model both

Ожидаемая структура data-dir (реальный DF2024, ods.ai):
  clients.csv               — колонки: user_id, report, employee_count_nm, bankemplstatus, customer_age
  train.csv                 — колонки: user_id, target, time                  (только для 64K обучающих)
  transactions.csv          — колонки: user_id, mcc_code, currency_rk, transaction_amt, transaction_dttm
  report_dates.csv          — колонки: report, report_dt                      (12 отчётных дат)
  sample_submit_naive.csv   — колонки: user_id, predict                       (32K тестовых, порядок сохраняется в submission)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Настройка вывода для Windows + кириллица
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")


TARGET_TIME = "time"
TARGET_EVENT = "event"
USER_ID = "user_id"
SUBMISSION_PRED = "predict"


# --------------------------------------------------------------------------------------
# Загрузка данных (real / synthetic)
# --------------------------------------------------------------------------------------

def _read_any(path: Path) -> pd.DataFrame:
    """Читает parquet или csv по расширению; ищет оба формата, если один отсутствует."""
    for ext in (".parquet", ".csv"):
        candidate = path.with_suffix(ext)
        if candidate.exists():
            if ext == ".parquet":
                return pd.read_parquet(candidate)
            return pd.read_csv(candidate)
    raise FileNotFoundError(f"Не найден файл: {path}.parquet или {path}.csv")


def load_real(data_dir: Path):
    """
    Реальный датасет Data Fusion 2024 (ods.ai).

    Возвращает:
      train_tx, train_y, test_tx, sample — где:
        train_tx : транзакции только 64K обучающих клиентов + колонка report_dt (дата отчёта клиента)
        train_y  : DataFrame [user_id, time, event]  (target переименован в event)
        test_tx  : транзакции только 32K тестовых клиентов + report_dt
        sample   : sample submission (порядок user_id сохранится в финальном файле)

    Все транзакции обогащены датой отчёта клиента (report_dt), потому что клиенты
    сгруппированы по 12 разным отчётным датам — recency / trend / last-30d нужно
    считать относительно даты его отчёта, а не глобального конца выборки.
    """
    clients = pd.read_csv(data_dir / "clients.csv")
    train = pd.read_csv(data_dir / "train.csv").rename(columns={"target": TARGET_EVENT})
    report_dates = pd.read_csv(data_dir / "report_dates.csv", parse_dates=["report_dt"])
    sample = pd.read_csv(data_dir / "sample_submit_naive.csv")

    tx = pd.read_csv(
        data_dir / "transactions.csv",
        parse_dates=["transaction_dttm"],
    )

    # Клиент → отчёт → дата отчёта (одним merge-цепочкой)
    tx = tx.merge(clients[[USER_ID, "report"]], on=USER_ID, how="left")
    tx = tx.merge(report_dates, on="report", how="left")

    # clients-level фичи в отдельный фрейм — приджойним к агрегатам в build_features
    tx.attrs["_clients"] = clients

    train_users = set(train[USER_ID])
    test_users = set(sample[USER_ID])
    train_tx = tx[tx[USER_ID].isin(train_users)].copy()
    test_tx = tx[tx[USER_ID].isin(test_users)].copy()
    # attrs не наследуются автоматически при boolean-фильтрации
    train_tx.attrs["_clients"] = clients
    test_tx.attrs["_clients"] = clients

    train_y = train[[USER_ID, TARGET_TIME, TARGET_EVENT]]
    return train_tx, train_y, test_tx, sample


def generate_synthetic(
    n_train: int = 5_000,
    n_test: int = 1_000,
    horizon_days: int = 180,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Синтетический survival-датасет с транзакционной структурой, повторяющей DF2024.
    Нужен для верификации кода — что весь пайплайн работает end-to-end.
    Реальный C-Index здесь смысла не несёт: данные шума, но структура и порядок
    величин корректные для проверки, что baseline вообще запускается.
    """
    rng = np.random.default_rng(seed)

    def _make_users(n: int, uid_offset: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
        # На клиента: скрытый «уровень активности» лямбда → определяет и частоту транзакций,
        # и вероятность оттока (высокая активность → долго живёт, низкая → уходит быстро).
        lam = rng.gamma(shape=2.0, scale=1.0, size=n) + 0.2
        base_hazard = 1.0 / (0.5 + 2.0 * lam)
        # Weibull времена до события (в днях)
        times = rng.weibull(a=1.2, size=n) * (horizon_days / base_hazard.mean()) / base_hazard
        events = (times < horizon_days).astype(np.int8)
        observed = np.minimum(times, horizon_days).astype(np.float32)

        target = pd.DataFrame({
            USER_ID: np.arange(n) + uid_offset,
            TARGET_TIME: observed,
            TARGET_EVENT: events,
        })

        # Транзакции: число ≈ Poisson(lam * observed / 10), MCC из 20 кодов
        tx_rows = []
        base_date = pd.Timestamp("2023-01-01")
        for uid, lam_i, t_i in zip(target[USER_ID].values, lam, observed):
            n_tx = max(1, rng.poisson(lam_i * t_i / 10.0))
            days = rng.uniform(0, max(t_i, 1.0), size=n_tx)
            tx_rows.append(pd.DataFrame({
                USER_ID: uid,
                "transaction_dttm": base_date + pd.to_timedelta(days, unit="D"),
                "mcc_code": rng.integers(1000, 1020, size=n_tx),
                "transaction_amt": np.abs(rng.normal(loc=500 * lam_i, scale=200, size=n_tx)),
                "currency_rk": 810,
            }))
        transactions = pd.concat(tx_rows, ignore_index=True)
        return transactions, target

    train_tx, train_y = _make_users(n_train, uid_offset=0)
    test_tx, test_y = _make_users(n_test, uid_offset=n_train)

    # Тест: цель есть для локальной оценки, но в submission обычно её не подают
    test_tx.attrs["_true_target"] = test_y  # для отладки при желании
    return train_tx, train_y, test_tx


# --------------------------------------------------------------------------------------
# Feature engineering: агрегаты по транзакциям
# --------------------------------------------------------------------------------------

def build_features(tx: pd.DataFrame) -> pd.DataFrame:
    """
    Из транзакционного лога → таблица по клиентам.
    Признаки: суммарные, разнообразие MCC, временные тренды (T-30, T-60 vs предыдущее).

    Если в tx есть колонка `report_dt` (реальный DF2024) — recency / last30d / prev30d
    считаются относительно report_dt конкретного клиента, а не глобального конца выборки.
    Иначе (синтетика без report_dt) — по глобальному концу.
    """
    tx = tx.copy()
    tx["transaction_dttm"] = pd.to_datetime(tx["transaction_dttm"])
    tx["date"] = tx["transaction_dttm"].dt.floor("D")

    has_report = "report_dt" in tx.columns
    if has_report:
        tx["report_dt"] = pd.to_datetime(tx["report_dt"])
        tx["days_before_report"] = (tx["report_dt"] - tx["transaction_dttm"]).dt.days

    # Базовые статистики
    agg = tx.groupby(USER_ID).agg(
        tx_count=("transaction_amt", "count"),
        tx_sum=("transaction_amt", "sum"),
        tx_mean=("transaction_amt", "mean"),
        tx_std=("transaction_amt", "std"),
        tx_max=("transaction_amt", "max"),
        tx_min=("transaction_amt", "min"),
        tx_abs_sum=("transaction_amt", lambda s: s.abs().sum()),
        mcc_unique=("mcc_code", "nunique"),
        day_first=("date", "min"),
        day_last=("date", "max"),
    )
    agg["tx_std"] = agg["tx_std"].fillna(0.0)
    agg["active_span_days"] = (agg["day_last"] - agg["day_first"]).dt.days.clip(lower=1)
    agg["tx_per_day"] = agg["tx_count"] / agg["active_span_days"]

    if has_report:
        # recency и trend от даты отчёта клиента
        client_report = tx.groupby(USER_ID)["report_dt"].first()
        agg = agg.join(client_report.rename("report_dt"))
        agg["days_since_last"] = (agg["report_dt"] - agg["day_last"]).dt.days.clip(lower=0)

        # В локальном файле транзакции расположены за 101..283 дня до отчёта.
        # Делим этот наблюдаемый интервал на три сегмента:
        #   last50  = 100..150 дней (ближе всего к отчёту, самая свежая активность)
        #   prev60  = 151..210
        #   far     = 211..283
        recent = tx[tx["days_before_report"].between(100, 150)].groupby(USER_ID).agg(
            tx_sum_last30=("transaction_amt", "sum"),
            tx_count_last30=("transaction_amt", "count"),
        )
        prev = tx[tx["days_before_report"].between(151, 210)].groupby(USER_ID).agg(
            tx_sum_prev30=("transaction_amt", "sum"),
            tx_count_prev30=("transaction_amt", "count"),
        )
        far = tx[tx["days_before_report"].between(211, 283)].groupby(USER_ID).agg(
            tx_sum_far=("transaction_amt", "sum"),
            tx_count_far=("transaction_amt", "count"),
        )
        feat = agg.join(recent, how="left").join(prev, how="left").join(far, how="left").fillna(0.0)
    else:
        global_end = tx["date"].max()
        agg["days_since_last"] = (global_end - agg["day_last"]).dt.days
        threshold_recent = global_end - pd.Timedelta(days=30)
        threshold_prev = global_end - pd.Timedelta(days=60)
        recent = tx[tx["date"] > threshold_recent].groupby(USER_ID).agg(
            tx_sum_last30=("transaction_amt", "sum"),
            tx_count_last30=("transaction_amt", "count"),
        )
        prev = tx[(tx["date"] > threshold_prev) & (tx["date"] <= threshold_recent)].groupby(USER_ID).agg(
            tx_sum_prev30=("transaction_amt", "sum"),
            tx_count_prev30=("transaction_amt", "count"),
        )
        feat = agg.join(recent, how="left").join(prev, how="left").fillna(0.0)
        feat["tx_sum_far"] = 0.0
        feat["tx_count_far"] = 0.0

    # Тренды — считаем на log-масштабе, чтобы убить мультипликативный разлёт денежных величин
    feat["log_sum_last30"] = np.log1p(feat["tx_sum_last30"].clip(lower=0))
    feat["log_sum_prev30"] = np.log1p(feat["tx_sum_prev30"].clip(lower=0))
    feat["log_sum_trend_30_60"] = feat["log_sum_last30"] - feat["log_sum_prev30"]
    feat["count_trend_30_60"] = feat["tx_count_last30"] - feat["tx_count_prev30"]

    # log-версии абсолютных сумм — Cox плохо работает при разбросе на 6 порядков
    for col in ("tx_sum", "tx_abs_sum", "tx_max", "tx_min", "tx_sum_far"):
        if col in feat.columns:
            feat[f"log_{col}"] = np.log1p(feat[col].abs().clip(lower=0))

    drop_cols = ["day_first", "day_last"]
    if "report_dt" in feat.columns:
        drop_cols.append("report_dt")
    # Убираем избыточные абсолюты (заменены на log-версии) и коллинеарные окна:
    # `tx_sum` ≈ tx_sum_last30 + tx_sum_prev30 + tx_sum_far → сингулярная матрица.
    drop_cols += [
        "tx_sum", "tx_abs_sum", "tx_max", "tx_min",
        "tx_sum_last30", "tx_sum_prev30", "tx_sum_far",
    ]
    feat = feat.drop(columns=[c for c in drop_cols if c in feat.columns])

    # Клиент-фичи из clients.csv (customer_age, employee_count_nm, bankemplstatus)
    clients = tx.attrs.get("_clients")
    if clients is not None:
        clients_feat = clients.copy()
        if "employee_count_nm" in clients_feat.columns:
            # Ординальная категория «сколько сотрудников в компании клиента»
            emp_order = {
                "ДО 10": 1, "ОТ 11 ДО 30": 2, "ОТ 31 ДО 50": 3,
                "ОТ 51 ДО 100": 4, "ОТ 101 ДО 500": 5,
                "ОТ 501 ДО 1000": 6, "БОЛЕЕ 1001": 7,
            }
            clients_feat["employee_count_ord"] = (
                clients_feat["employee_count_nm"].map(emp_order).fillna(0).astype(int)
            )
            clients_feat = clients_feat.drop(columns=["employee_count_nm"])
        feat = feat.reset_index().merge(clients_feat, on=USER_ID, how="left")
    else:
        feat = feat.reset_index()

    return feat


# --------------------------------------------------------------------------------------
# Обучение моделей
# --------------------------------------------------------------------------------------

def fit_cox(X_train: pd.DataFrame, y_train: pd.DataFrame, penalizer: float = 0.5):
    """Cox Proportional Hazards через lifelines. Возвращает обученную модель."""
    from lifelines import CoxPHFitter

    df = X_train.merge(y_train, on=USER_ID).drop(columns=[USER_ID])
    cph = CoxPHFitter(penalizer=penalizer, l1_ratio=0.1)
    cph.fit(df, duration_col=TARGET_TIME, event_col=TARGET_EVENT,
            show_progress=False, robust=False)
    return cph


def predict_cox(cph, X: pd.DataFrame) -> np.ndarray:
    """Предсказание относительного риска (partial hazard). Больше значит выше риск."""
    X_only = X.drop(columns=[USER_ID])
    return cph.predict_partial_hazard(X_only).values


def fit_weibull(X_train: pd.DataFrame, y_train: pd.DataFrame, penalizer: float = 0.5):
    """
    Weibull Accelerated Failure Time (AFT) через lifelines.
    Параметрическая модель — предсказывает не риск, а прямо параметры распределения
    времени до события. Идейно ближе к WTTE-RNN, которую применял Sber AI Lab
    во втором месте Data Fusion 2024, но без нейросети — как baseline.
    """
    from lifelines import WeibullAFTFitter

    df = X_train.merge(y_train, on=USER_ID).drop(columns=[USER_ID])
    # AFT требует time > 0
    df = df[df[TARGET_TIME] > 0].copy()

    waft = WeibullAFTFitter(penalizer=penalizer)
    waft.fit(df, duration_col=TARGET_TIME, event_col=TARGET_EVENT, show_progress=False)
    return waft


def predict_weibull(waft, X: pd.DataFrame) -> np.ndarray:
    """
    Weibull AFT предсказывает медианное время жизни (survival_time).
    Для C-Index нужен «риск»: чем меньше median → тем выше риск. Возвращаем -median.
    """
    X_only = X.drop(columns=[USER_ID])
    median = waft.predict_median(X_only).values.astype(float)
    # Значения inf (клиент "никогда не уйдёт") — заменяем на большое число
    median = np.nan_to_num(median, nan=1e6, posinf=1e6, neginf=0.0)
    return -median  # больше — выше риск


def fit_catboost(X_train: pd.DataFrame, y_train: pd.DataFrame,
                  X_val: pd.DataFrame | None = None, y_val: pd.DataFrame | None = None,
                  iterations: int = 2000, learning_rate: float = 0.03, depth: int = 6,
                  verbose: int | bool = 200):
    """
    CatBoost Regressor с loss='Cox': градиентный бустинг на Cox partial likelihood.
    Ловит нелинейности и взаимодействия признаков, но использует модель
    пропорциональных рисков с постоянным во времени относительным риском.

    Target для Cox loss: signed float — y = +t если событие, y = -t если цензурировано.
    """
    from catboost import CatBoostRegressor, Pool

    def signed(y_df):
        t = y_df[TARGET_TIME].values.astype(float)
        e = y_df[TARGET_EVENT].values.astype(int)
        return np.where(e == 1, t, -t)

    X_tr_only = X_train.drop(columns=[USER_ID])
    train_pool = Pool(X_tr_only, signed(y_train))

    eval_set = None
    early_stopping = None
    if X_val is not None and y_val is not None:
        eval_set = Pool(X_val.drop(columns=[USER_ID]), signed(y_val))
        early_stopping = 100

    model = CatBoostRegressor(
        loss_function="Cox",
        eval_metric="Cox",
        iterations=iterations,
        learning_rate=learning_rate,
        depth=depth,
        l2_leaf_reg=3.0,
        random_seed=42,
        verbose=verbose,
    )
    model.fit(
        train_pool, eval_set=eval_set,
        use_best_model=(eval_set is not None),
        early_stopping_rounds=early_stopping,
    )
    return model


def predict_catboost(model, X: pd.DataFrame) -> np.ndarray:
    """
    CatBoost с loss=Cox выдаёт log-hazard (риск). Больше — выше риск, как у Cox PH.
    """
    X_only = X.drop(columns=[USER_ID])
    return np.asarray(model.predict(X_only), dtype=float)


# --------------------------------------------------------------------------------------
# Оценка: time-based split + Concordance Index
# --------------------------------------------------------------------------------------

def time_based_split(
    features: pd.DataFrame, target: pd.DataFrame,
    val_frac: float = 0.2, mode: str = "recency",
    val_reports: tuple[int, ...] = (11, 12),
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Разбиение обучающей выборки:
      mode='recency': 20% клиентов с самыми свежими транзакциями (`days_since_last` мало).
                       Это не хронологическая проверка будущих когорт.
      mode='report': обучение на отчётах 1..10, валидация на 11..12.
                       Это имитирует применение к более поздним когортам.
    """
    merged = features.merge(target, on=USER_ID)

    if mode == "report":
        if "report" not in merged.columns:
            raise ValueError("split mode='report' требует колонку 'report' в фичах")
        val = merged[merged["report"].isin(val_reports)]
        train = merged[~merged["report"].isin(val_reports)]
    else:  # recency
        merged = merged.sort_values("days_since_last")
        val_size = int(len(merged) * val_frac)
        val = merged.head(val_size)
        train = merged.tail(len(merged) - val_size)

    X_train = train.drop(columns=[TARGET_TIME, TARGET_EVENT])
    y_train = train[[USER_ID, TARGET_TIME, TARGET_EVENT]]
    X_val = val.drop(columns=[TARGET_TIME, TARGET_EVENT])
    y_val = val[[USER_ID, TARGET_TIME, TARGET_EVENT]]
    return X_train, y_train, X_val, y_val


def eval_cindex(y: pd.DataFrame, risk: np.ndarray) -> float:
    """C-Index через lifelines. Симметризация max(C, 1-C) как в DF2024."""
    from lifelines.utils import concordance_index

    c = concordance_index(
        event_times=y[TARGET_TIME].values,
        predicted_scores=-risk,  # lifelines ожидает «время жизни»; знак меняем
        event_observed=y[TARGET_EVENT].values,
    )
    return max(c, 1.0 - c)


# --------------------------------------------------------------------------------------
# Пайплайн
# --------------------------------------------------------------------------------------

def _rank(x: np.ndarray) -> np.ndarray:
    from scipy.stats import rankdata
    return rankdata(x) / len(x)


def run(train_tx, train_y, test_tx, model_kind: str = "cox",
        sample: pd.DataFrame | None = None,
        split_mode: str = "recency") -> tuple[pd.DataFrame, dict]:
    print(">> Feature engineering...")
    feat_train = build_features(train_tx)
    feat_test = build_features(test_tx)
    print(f"   train features: {feat_train.shape}, test features: {feat_test.shape}")

    # Одна и та же колонка-схема в train и test
    common = sorted(set(feat_train.columns) & set(feat_test.columns))
    feat_train = feat_train[common]
    feat_test = feat_test[common]

    split_label = {"recency": "recency (~свежая активность)",
                   "report": "report (обуч 1..10, валид 11..12)"}[split_mode]
    print(f">> Time-based split, режим = {split_label}...")
    X_tr, y_tr, X_val, y_val = time_based_split(feat_train, train_y, mode=split_mode)
    print(f"   train: {len(X_tr)}, val: {len(X_val)}, "
          f"event rate train={y_tr[TARGET_EVENT].mean():.3f}, val={y_val[TARGET_EVENT].mean():.3f}")

    metrics: dict[str, float] = {}
    val_risks: dict[str, np.ndarray] = {}
    test_risks: dict[str, np.ndarray] = {}

    active = {"cox", "weibull", "catboost"} if model_kind == "all" else \
             {"cox", "weibull"} if model_kind == "both" else \
             {model_kind}

    if "cox" in active:
        print(">> Cox PH (lifelines)...")
        cph = fit_cox(X_tr, y_tr)
        val_risks["cox"] = predict_cox(cph, X_val)
        test_risks["cox"] = predict_cox(cph, feat_test)
        metrics["cox_cindex_val"] = eval_cindex(y_val, val_risks["cox"])
        print(f"   Cox PH C-Index (val) = {metrics['cox_cindex_val']:.4f}")

    if "weibull" in active:
        print(">> Weibull AFT (lifelines)...")
        waft = fit_weibull(X_tr, y_tr)
        val_risks["weibull"] = predict_weibull(waft, X_val)
        test_risks["weibull"] = predict_weibull(waft, feat_test)
        metrics["weibull_cindex_val"] = eval_cindex(y_val, val_risks["weibull"])
        print(f"   Weibull AFT C-Index (val) = {metrics['weibull_cindex_val']:.4f}")

    if "catboost" in active:
        print(">> CatBoost (loss=Cox, early stopping по валидации)...")
        cbm = fit_catboost(X_tr, y_tr, X_val=X_val, y_val=y_val)
        val_risks["catboost"] = predict_catboost(cbm, X_val)
        test_risks["catboost"] = predict_catboost(cbm, feat_test)
        metrics["catboost_cindex_val"] = eval_cindex(y_val, val_risks["catboost"])
        print(f"   CatBoost C-Index (val) = {metrics['catboost_cindex_val']:.4f}")

    # Ансамбль через ранг-усреднение (устойчив к разным масштабам предсказаний)
    if len(val_risks) > 1:
        val_ens = np.mean([_rank(v) for v in val_risks.values()], axis=0)
        test_ens = np.mean([_rank(v) for v in test_risks.values()], axis=0)
        metrics["ensemble_cindex_val"] = eval_cindex(y_val, val_ens)
        print(f"   Ансамбль ({'+'.join(val_risks.keys())}) C-Index (val) = "
              f"{metrics['ensemble_cindex_val']:.4f}")
    else:
        test_ens = list(test_risks.values())[0]

    submission = pd.DataFrame({
        USER_ID: feat_test[USER_ID].values,
        SUBMISSION_PRED: test_ens,
    })
    if sample is not None:
        submission = sample[[USER_ID]].merge(submission, on=USER_ID, how="left")
        submission[SUBMISSION_PRED] = submission[SUBMISSION_PRED].fillna(
            submission[SUBMISSION_PRED].median()
        )
    return submission, metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=str, default=None,
                    help="Путь к папке с реальным датасетом Data Fusion 2024")
    ap.add_argument("--synthetic", action="store_true",
                    help="Использовать синтетический датасет для верификации кода")
    ap.add_argument("--model", choices=["cox", "weibull", "catboost", "both", "all"],
                    default="cox",
                    help="Какие модели обучать. 'all' = cox+weibull+catboost с ансамблем")
    ap.add_argument("--split", choices=["recency", "report"], default="recency",
                    help="Time-based split: по recency клиента или по номеру отчёта (11..12 → val)")
    ap.add_argument("--out", type=str, default=None,
                    help="Куда сохранить submission.csv")
    args = ap.parse_args()

    sample = None
    if args.synthetic:
        print(">> Синтетический датасет (только для верификации кода)")
        train_tx, train_y, test_tx = generate_synthetic()
    elif args.data_dir:
        data_dir = Path(args.data_dir)
        print(f">> Реальный датасет из {data_dir}")
        train_tx, train_y, test_tx, sample = load_real(data_dir)
    else:
        raise SystemExit("Укажите --synthetic или --data-dir")

    print(f"   train_tx {train_tx.shape}, train_y {train_y.shape}, test_tx {test_tx.shape}")

    submission, metrics = run(train_tx, train_y, test_tx, model_kind=args.model,
                              sample=sample, split_mode=args.split)

    print("\n>> Метрики на локальной валидации:")
    for k, v in metrics.items():
        print(f"   {k} = {v:.4f}")

    if args.out:
        out = Path(args.out)
        submission.to_csv(out, index=False)
        print(f"\n>> Submission сохранён: {out} ({submission.shape})")
    else:
        print(f"\n>> Submission готов, {submission.shape} — путь не указан, не сохраняю")


if __name__ == "__main__":
    main()
