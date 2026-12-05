# Data Fusion Contest 2024 — Отток: Baseline, Вебинары, Статус

> Составлено: 28 июля 2026  
> Назначение: исследовательский ориентир по прогнозированию оттока клиентов

---

## 1. Статус лидерборда (июль 2026)

**Вывод: лидерборд закрыт. Новые сабмиты принять нельзя.**

Соревнование завершилось 6 апреля 2024. Страница лидерборда доступна для просмотра в режиме read-only:  
https://ods.ai/competitions/data-fusion2024-churn/leaderboard

Публичный лидерборд содержит 245 команд и 4 979 сабмитов. Sandbox-режима для постсоревновательных сабмитов нет — ODS.ai его не предоставляет для завершённых задач.

**Что открыто сейчас:**
- Страница соревнования со всеми описаниями, метриками, форматом сабмита — доступна без авторизации
- Лидерборд (публичный и приватный) — доступен для чтения
- Данные — доступны **только зарегистрированным пользователям ODS.ai** (регистрация бесплатная): https://ods.ai/competitions/data-fusion2024-churn/dataset

**Оффлайн-оценка в проекте:**  
Публичного test set с разметкой нет — организаторы не выкладывали целевые значения для тестовой выборки. Оценивать качество нужно через **кросс-валидацию на train-split**. Стратегия:
1. Разбить train по времени (например, 80% ранних отчётных дат → train, 20% поздних → local test)
2. Считать CI на local test через `lifelines.utils.concordance_index`
3. Сравнивать модели между собой по локальной метрике, не претендуя на попадание в лидерборд

---

## 2. Вебинары и записи разборов

### 2.1 Митап #1 — Кикофф (29 февраля 2024)

**Ссылка на страницу события:** https://ods.ai/events/datafusion2024meetup1  
**Страница с материалами трека:** https://ods.ai/tracks/data-fusion-2024-competitions/meetup

**Содержание:** Разбор постановки задачи «Отток», обзор базовых решений (бейзлайнов). Доклад по Churn — Алексей Натёкин (ODS). Также: задача «Геоаналитика» — Дмитрий Колодезев.  
По данным страницы трека: «презентации, ноутбуки и сама запись добавлены на страницу события».

**Статус записи:** По информации на ods.ai страница события содержит запись, но прямой YouTube-ссылки в открытом доступе не обнаружено (YouTube заблокирован в России с 2024, ODS может использовать VK Video или Spatial.Chat). **Проверить вручную:** зайти на https://ods.ai/events/datafusion2024meetup1 под аккаунтом ODS.ai — там должна быть ссылка на запись.

**Презентация по задаче Отток (PDF, 12 МБ):** доступна на странице трека — автор Алексей Натёкин. Скачивается после авторизации на ODS.ai.

### 2.2 Митап #2 (21 марта 2024)

**Ссылка на страницу события:** https://ods.ai/events/datafusion2024meetup2

**Содержание:** Разбор промежуточных результатов, Q&A с командой Data Fusion. На этом митапе разбиралась преимущественно задача «Геоаналитика». По задаче «Отток» материалы не зафиксированы в публично доступных источниках.

### 2.3 Статья-разбор T1 Holding / Хабр (ноябрь 2024)

**URL:** https://habr.com/ru/companies/T1Holding/articles/856228/  
**Зеркало:** https://temofeev.ru/info/articles/data-fusion-contest-2024-razbor-i-itogi-sorevnovaniya/

**Содержание:** Официальный разбор итогов от организаторов. Описаны решения победителей обеих задач в технических деталях: препроцессинг, фичеинжиниринг, модели, значения CI. Это **лучший доступный текстовый разбор** — читать обязательно.

Ключевые технические данные из статьи:
- Победитель (Иван Черных + Дмитрий Кожемяко): XGBoost + CatBoost ансамбль, Cox-ориентированный подход, аномалии отфильтрованы → CI 0.7927 на валидации
- 2-е место (Sber AI Lab): pytorch-lifestream (CoLES + WTTE-RNN) + стекинг 10+ моделей → CI ~0.791

### 2.4 Официальный пресс-релиз T1 (апрель 2024)

**URL:** https://t1.ru/news/item/data-fusion-contest-2024-podvedeny-itogi-sorevnovaniya-organizuemogo-vtb-pri-uchastii-kholdinga-t1/

Победители названы, краткие описания подходов, статистика соревнования. Без технических деталей кода.

---

## 3. Baseline-примеры

### 3.1 Baseline A — Timofiozy (рекомендован как стартовая точка)

**GitHub:** https://github.com/Timofiozy/DataFusionContest2024_public_solution_churn  
**Автор:** Тимофей Железняков (участник, позиция не раскрыта)  
**Результат на лидерборде:** CI ~0.78

**Техническая суть:**
- Задача: Time-to-Event через Cox Proportional Hazards
- Модели: CatBoost с кастомной Cox loss (реализация на Cython) + XGBoost
- Блендинг: взвешенное усреднение предсказаний двух моделей
- Фичи: «basic features» из транзакций (детального списка в README нет, раскрыто в ноутбуке)
- Loss: Cox Partial Likelihood, реализован вручную через Cython для CatBoost (обходной путь, т.к. CatBoost нативно не поддерживает Cox loss)
- GPU: **не требуется**, всё на CPU (CatBoost + XGBoost + Cython)

**Зависимости (из pyproject.toml):**
```
python = "^3.12"
xgboost = "^2.0.3"
catboost = "^1.2.3"
scikit-learn = "^1.4.1.post1"
lifelines = "^0.28.0"
seaborn = "^0.13.2"
tqdm = "^4.66.2"
cython = "^3.0.10"  # dev
```

**Запуск:**
```bash
poetry install
poetry build
# затем запустить CB+XGB_Survival_Cox_basic_features.ipynb
```

**Оценка применимости:** хорошая точка отсчёта. Код компактный, модели интерпретируемые, не требует GPU. CI ~0.78 — ниже топа (~0.792), что оставляет пространство для улучшений.

### 3.2 Baseline B — Победитель: Sber AI Lab (нейросетевой)

**Репозиторий:** не опубликован публично (команда не участвовала в номинации Companion)  
**Описание:** в статье-разборе https://habr.com/ru/companies/T1Holding/articles/856228/

**Техническая суть:**
- Библиотека: `pytorch-lifestream` (Sber AI Lab) — https://github.com/pytorch-lifestream/pytorch-lifestream
- Компоненты ансамбля:
  - **CoLES** (Contrastive Learning on Event Sequences) — эмбеддинги транзакционных последовательностей
  - **WTTE-RNN** (Weibull Time-to-Event RNN) — вероятность оттока с учётом времени
  - **Supervised NN** с CoLES-предобучением + два head (time и target)
  - **WTTE-CoLES** на равномерной временной сетке
  - TF-IDF по MCC-кодам
- Стекинг: 10+ моделей, мета-модель — логистическая регрессия
- GPU: **необходим** (обучение нейросетей)
- CI на лидерборде: ~0.791

**Туториальный ноутбук (CoLES):** https://github.com/pytorch-lifestream/pytorch-lifestream/blob/main/tutorials/notebooks/coles-emb.ipynb  
**Датасет Rosbank churn (аналог по доменe):** https://huggingface.co/datasets/pytorch-lifestream/rosbank-churn

### 3.3 Baseline C — Победитель: Иван Черных + Дмитрий Кожемяко (классический GBM)

**Репозиторий:** не опубликован (но кандидаты на номинацию Companion — Иван Александров и Владислав Самаров раскрыли решения; ссылки не найдены в открытом доступе)  
**Описание:** детально в статье https://habr.com/ru/companies/T1Holding/articles/856228/

**Техническая суть:**
- Препроцессинг:
  - Нормализация сумм транзакций к рублям
  - Индексация по инфляции (данные ЦБ РФ)
  - Разделение потоков: доходы vs. расходы
- Фичи: статистики по 30-дневным окнам (T, T-1, T-2), темпы активности, квантили time-to-event
- Фильтрация аномалий: исключены 227 клиентов с >20 транзакций/день и 93 клиента с >11 MCC-кодов/день — **ключевой вклад**
- Модели: ансамбль 5 моделей XGBoost + CatBoost, веса подобраны через Optuna
- GPU: **не требуется**
- CI: 0.7927 (локальная валидация) / 0.7924 (приватный LB)

### 3.4 Companion-решения (публичные по условию номинации)

По условию номинации «Companion» участники обязаны были открыть решения. Поиск в GitHub не выдал конкретных репозиториев Александрова/Самарова — их нужно искать вручную через страницу номинации:  
https://ods.ai/tracks/data-fusion-2024-competitions (раздел Companion, страница задачи)

---

## 4. Технические требования

### Минимальный стек (Baseline A — рекомендован для старта)

| Компонент | Версия |
|---|---|
| Python | ≥ 3.12 |
| CatBoost | ≥ 1.2.3 |
| XGBoost | ≥ 2.0.3 |
| lifelines | ≥ 0.28.0 |
| scikit-learn | ≥ 1.4.1 |
| Cython | ≥ 3.0.10 (нужен для компиляции Cox loss) |
| Poetry | любой (менеджер зависимостей) |
| GPU | **не нужен** |

### Расширенный стек (нейросетевые подходы — Baseline B)

| Компонент | Версия |
|---|---|
| Python | ≥ 3.9 |
| pytorch-lifestream | последний pip |
| PyTorch | ≥ 2.0 |
| GPU | **рекомендован** (CUDA; CoLES на CPU очень медленно) |
| lifelines | для метрики CI |

### Полезные дополнительные библиотеки

| Библиотека | Назначение |
|---|---|
| `scikit-survival` | Cox PH, Nelson-Aalen, Random Survival Forest |
| `pycox` | DeepHit, Cox-Time (нейросетевые survival) |
| `optuna` | подбор гиперпараметров |
| `pandas`, `numpy` | фичеинжиниринг |
| `pytorch-lifestream` | CoLES, WTTE-RNN (Sber AI подход) |

### Данные и время обучения

- Тестовая выборка: ~32 000 клиентов
- Размер датасета: транзакционные данные, предположительно несколько сотен тысяч строк (точный размер не опубликован)
- Время обучения baseline (CatBoost + XGBoost, CPU): **предположительно 10–40 минут** на современном ноутбуке (нет публичного бенчмарка, оценка по аналогии с похожими соревнованиями)

---

## 5. Что делать первым шагом

**Шаг 1 — Зарегистрироваться на ODS.ai**  
https://ods.ai/auth/registration (бесплатно). Без аккаунта датасет недоступен.

**Шаг 2 — Скачать данные**  
https://ods.ai/competitions/data-fusion2024-churn/dataset  
Нужны: train-файл (транзакции + целевая переменная), sample_submission.csv (формат предсказания).

**Шаг 3 — Прочитать разбор T1 / Хабр**  
https://habr.com/ru/companies/T1Holding/articles/856228/  
Это главный технический документ по соревнованию. Понять структуру признаков, подходы победителей.

**Шаг 4 — Запустить Baseline A (Timofiozy)**  
https://github.com/Timofiozy/DataFusionContest2024_public_solution_churn  
Установить Poetry, выполнить `poetry install && poetry build`, запустить ноутбук. Это даёт CI ~0.78 — воспроизводимая отправная точка.

**Шаг 5 — Изучить материалы митапа**  
Зайти на https://ods.ai/events/datafusion2024meetup1 (нужна авторизация ODS.ai) — скачать презентацию Алексея Натёкина по задаче Отток и запись.

**Шаг 6 — Локальная оценка**  
Поскольку лидерборд закрыт, настроить time-based split: `lifelines.utils.concordance_index` для CI. Сравнивать модели на одном split.

**Шаг 7 — Сравнить три класса подходов**  
1. GBM без survival (бинарный CatBoost/XGBoost, CI как метрика)  
2. Cox PH через GBM (Baseline A — Cox loss в CatBoost + XGBoost)  
3. Нейросетевой survival (pytorch-lifestream CoLES или DeepHit через pycox)

Это даёт воспроизводимое сравнение трёх классов алгоритмов на одном датасете.

---

## Источники

- Страница соревнования: https://ods.ai/competitions/data-fusion2024-churn
- Лидерборд: https://ods.ai/competitions/data-fusion2024-churn/leaderboard
- Страница митапов трека: https://ods.ai/tracks/data-fusion-2024-competitions/meetup
- Митап #1: https://ods.ai/events/datafusion2024meetup1
- Митап #2: https://ods.ai/events/datafusion2024meetup2
- Разбор Хабр (T1 Holding): https://habr.com/ru/companies/T1Holding/articles/856228/
- Пресс-релиз T1: https://t1.ru/news/item/data-fusion-contest-2024-podvedeny-itogi-sorevnovaniya-organizuemogo-vtb-pri-uchastii-kholdinga-t1/
- GitHub Timofiozy: https://github.com/Timofiozy/DataFusionContest2024_public_solution_churn
- pytorch-lifestream: https://github.com/pytorch-lifestream/pytorch-lifestream
- CoLES tutorial notebook: https://github.com/pytorch-lifestream/pytorch-lifestream/blob/main/tutorials/notebooks/coles-emb.ipynb
- Rosbank churn dataset (аналог): https://huggingface.co/datasets/pytorch-lifestream/rosbank-churn
- WTTE-RNN reference: https://github.com/ragulpr/wtte-rnn
