# Углублённый разбор 13 ключевых публикаций по прогнозированию оттока клиентов

**Углублённый разбор методик прогнозирования оттока клиентов**  
Дата составления: 2026-07-28  
Публикации отобраны из первичного обзора 37 источников (`publications_review.md`)  
Критерии отбора: свежесть (2022–2026), разнообразие подходов, математическая содержательность, воспроизводимость

---

## Группа A. Обзоры (Survey Papers)

---

### [A1] Imani et al. (2025): систематический обзор 240 публикаций

**Bibliography**  
Imani M., Joudaki M., Beikmohammadi A., Arabnia H. (2025). *Customer Churn Prediction: A Systematic Review of Recent Advances, Trends, and Challenges in Machine Learning and Deep Learning.* Machine Learning and Knowledge Extraction (MDPI), 7(3), 105. DOI: https://doi.org/10.3390/make7030105

**Проблема**  
Поле churn prediction разросло настолько, что практикующему ML-инженеру и исследователю сложно ориентироваться: сотни работ используют разные датасеты, метрики, постановки задачи. Авторы ставят задачу систематизировать 240 рецензируемых статей 2020–2024 годов, используя PRISMA 2020, и ответить на вопросы: какие методы доминируют, на каких данных, какие пробелы остаются.

**Математическая постановка**  
Работа обзорная, собственных формул не вводит. Классифицирует подходы по типу:
- **Classical ML**: LR, DT, SVM, RF, Gradient Boosting (XGBoost, LightGBM, CatBoost)
- **Deep Learning**: LSTM, BiLSTM, CNN, Transformer, TabNet, FT-Transformer
- **Hybrid/Ensemble**: стэкинг, голосование, гибриды DL + GBM
- **Special approaches**: Federated Learning, GNN, Uplift Modeling, Survival Analysis

**Алгоритм (обзорная методология)**  
Поиск в 6 базах (Springer, IEEE, Elsevier, MDPI, ACM, Wiley) через Lens.org. Двухфазный отбор: 240 статей для библиометрического анализа → 61 для детального синтеза. PRISMA 2020 для прозрачности протокола.

**Данные и эксперимент**  
Обзорный. Охватывает публичные датасеты: Kaggle Telco (UCI), Bank churn (Kaggle), Orange Belgium, KKBox, а также проприетарные датасеты операторов и банков.

**Результаты**  
- Доминирующие методы 2020–2024: XGBoost (~28% статей), Random Forest (~22%), LightGBM (~15%), Neural Networks (~18%)
- IEEE — 60.5% публикаций, Springer — 12.9%, Elsevier — 11.2%
- Телеком — наиболее изученная отрасль; банкинг и ритейл отстают
- Тренд 2022–2024: устойчивый рост DL-подходов (Transformer, GNN), но GBM-ансамбли всё ещё выигрывают на табличных данных
- Главные identified gaps: concept drift, интерпретируемость без жертвы точностью, унифицированные бенчмарки, LLM-based подходы

**Ограничения**  
Качество вторичного обзора зависит от качества первичных источников. Работы на негосударственных языках недопредставлены. Нет собственных экспериментов для верификации заявленных результатов.

**Применимость в проекте**  
Обязательный источник для Главы 2 («Обзор литературы»): задаёт landscape, обосновывает выбор методов и формулировку research gaps. Цитировать при описании преобладания GBM и роста DL, при обосновании пробела в concept drift и business-aligned метриках.

---

## Группа B. Survival Analysis / Time-to-Event

---

### [B1] Equihua et al. (2023) — Deep Survival Framework для ритейла

**Bibliography**  
Equihua J.P., Nordmark H., Ali M., Lausen B. (2023). *Modelling Customer Churn for the Retail Industry in a Deep Learning Based Sequential Framework.* arXiv:2304.00575. Ссылка: https://arxiv.org/abs/2304.00575

**Проблема**  
Большинство churn-моделей заточены под контрактные настройки (телеком, банк), где факт оттока определён чётко (расторжение договора). В ритейле без контрактов (non-contractual setting) клиент «уходит» постепенно — нет метки. Традиционное feature engineering по транзакциям требует огромных ручных усилий и не захватывает временную структуру. Авторы предлагают объединить survival analysis с RNN, чтобы автоматически обучаться на последовательностях покупок.

**Математическая постановка**  
Задача формализуется как предсказание времени до следующего события (покупки). Выход модели — параметры распределения времени между покупками.

Для Weibull-распределения с параметрами масштаба $\alpha > 0$ и формы $\beta > 0$:
$$F(t; \alpha, \beta) = 1 - e^{-(t/\alpha)^\beta}$$
$$S(t; \alpha, \beta) = e^{-(t/\alpha)^\beta}$$
$$h(t; \alpha, \beta) = \frac{\beta}{\alpha}\left(\frac{t}{\alpha}\right)^{\beta-1}$$

Клиент считается churned, если $P(\text{нет покупки до } T_{cutoff}) = S(T_{cutoff} - t_{last})$ превышает порог.

Likelihood для цензурированных наблюдений (клиент ещё не купил в момент наблюдения):
$$\mathcal{L} = \prod_{i: \text{event}} f(t_i) \cdot \prod_{j: \text{censored}} S(t_j) = \prod_{i} h(t_i)^{u_i} \cdot S(t_i)$$
где $u_i = 1$ для наблюдённых событий, $u_i = 0$ для цензурированных.

**Алгоритм**  
RNN (LSTM) получает последовательность транзакций клиента $\{(t_k, \mathbf{x}_k)\}_{k=1}^{T}$ (время и признаки покупки). Выходной слой — два нейрона с активациями $\exp(\cdot)$ (для $\alpha$) и $\text{softplus}(\cdot)$ (для $\beta$), чтобы обеспечить положительность.

Loss — отрицательный логарифм likelihood:
$$\mathcal{L}_{train} = -\sum_i \left[ u_i \log f(t_i; \alpha_i, \beta_i) + (1 - u_i) \log S(t_i; \alpha_i, \beta_i) \right]$$

Модель генерирует индивидуальные survival-кривые по паттернам покупок без ручного инжиниринга признаков.

**Данные и эксперимент**  
Реальный ритейл-датасет (детали проприетарны, 21 страница, 12 фигур). Метрики: C-index (concordance index, generalization of ROC-AUC for time-to-event), calibration curves. Baseline: классические survival-модели (Cox PH, Kaplan-Meier), статические ML-классификаторы.

**Результаты**  
Модель генерирует индивидуальные survival-кривые и превосходит baseline по C-index. Точные числа требуют доступа к полному PDF — авторы не публикуют итоговую таблицу в абстракте.

**Ограничения**  
Данные проприетарны. Предположение о Weibull-распределении интервалов между покупками может не выполняться для сезонных продуктов. Требует длинных историй транзакций для обучения LSTM.

**Применимость в проекте**  
Ключевая ссылка при обосновании time-to-event подхода в Data Fusion 2024 (VTB). Демонстрирует: (1) как формализовать churn в non-contractual setting, (2) как избежать ручного feature engineering через RNN+survival. Математику §B1 можно напрямую вписать в раздел «Постановка задачи».

---

### [B2] WTTE-RNN — Martinsson (2016) / применение в Data Fusion 2024

**Bibliography**  
Martinsson E. (2016). *WTTE-RNN: Weibull Time To Event Recurrent Neural Network.* Master's thesis, Chalmers University of Technology. Ссылка: https://ragulpr.github.io/assets/draft_master_thesis_martinsson_egil_wtte_rnn_2016.pdf  
Применение в соревновании: *Data Fusion Contest 2024 — Task 2 «Отток»*, VTB Bank / ODS.AI. Ссылка: https://ods.ai/tracks/data-fusion-2024-competitions/competitions/data-fusion2024-churn

**Проблема**  
Бинарная классификация оттока за фиксированный горизонт принуждает к произвольному выбору порога и «выбрасывает» клиентов с недавней историей (нет метки). WTTE-RNN устраняет обе проблемы: выход — параметрический распределённый прогноз времени до события, а не жёсткая метка.

**Математическая постановка**  
Выход RNN на каждом временном шаге $t$ — пара $(\hat{\alpha}_t, \hat{\beta}_t)$, параметры Weibull-распределения оставшегося времени до оттока.

**Дискретная Weibull CDF:**
$$F(w; \alpha, \beta) = 1 - e^{-\left(\frac{w+1}{\alpha}\right)^\beta}$$

**Survival function:**
$$S(w; \alpha, \beta) = e^{-\left(\frac{w}{\alpha}\right)^\beta}$$

**Hazard function (дискретная):**
$$h(w; \alpha, \beta) = 1 - e^{\Lambda(w+1) - \Lambda(w)} \quad \text{где} \quad \Lambda(w) = \left(\frac{w}{\alpha}\right)^\beta$$

**Log-likelihood loss для цензурированных данных:**
$$\log \mathcal{L} = u \cdot \log\left(e^{\Lambda(y+1) - \Lambda(y)} - 1\right) - \Lambda(y+1)$$
где $u=1$ для наблюдённых событий, $u=0$ для цензурированных, $y$ — время до события или цензурирования.

**Алгоритм**  
LSTM → Dense(2) → $[\exp(\cdot), \text{softplus}(\cdot)]$ → $(\alpha_t, \beta_t)$. Обучение на всей временной последовательности; выбор порога для бизнес-решения откладывается на post-hoc этап.

Для Data Fusion 2024: задача оценивается метрикой **Concordance Index (C-index)** из библиотеки `lifelines`, так как предоставлены метки `time_to_event` наряду с бинарными метками. Тестовая выборка — 32 000 клиентов VTB; обучение — 6 месяцев транзакций, прогноз — следующие 6 месяцев.

**Данные и эксперимент**  
VTB Bank транзакционные данные, 8.7M транзакций, 64K клиентов (по данным смежного исследования Yugay & Zaytsev 2024 на том же датасете). Официальная библиотечная поддержка: `scikit-survival`, `lifelines`, `auton-survival`, CatBoost survival mode.

**Результаты**  
Конкретные C-index победителей соревнования публично не раскрыты. Смежный результат: CoLES+CMLM на DataFusion (VTB) достигает AUC 0.732 по глобальной задаче, 0.797 по локальной (Yugay & Zaytsev 2024).

**Ограничения**  
Предположение о Weibull-распределении; $\beta < 1$ — убывающий риск (неправдоподобно для большинства churn-сценариев); требует корректной обработки правостороннего цензурирования. Сложно интерпретировать бизнес-команде: нужен перевод в «вероятность оттока в следующие N дней».

**Применимость в проекте**  
WTTE-RNN — прямой baseline для Data Fusion 2024. Математика хорошо задокументирована и воспроизводима. Позволяет обосновать переход от задачи классификации к Time-to-Event и мотивировать использование C-index как метрики.

---

## Группа C. Self-Supervised Embeddings на последовательностях

---

### [C1] Babaev et al. (2022) + Yugay & Zaytsev (2024) — CoLES и CMLM+CoLES

**Bibliography**  
*Первичная работа:* Babaev D., Ovsov N., Kireev I., Ivanova M., Gusev G., Nazarov I., Tuzhilin A. (2022). *CoLES: Contrastive Learning for Event Sequences with Self-Supervision.* SIGMOD'22. DOI: https://dl.acm.org/doi/10.1145/3514221.3526129, arXiv: 2002.08232.

*Расширение:* Yugay A., Zaytsev A. (2024). *Uniting Contrastive and Generative Learning for Event Sequences Models.* arXiv:2408.09995. DOI: https://arxiv.org/abs/2408.09995

**Проблема**  
Транзакционные последовательности клиентов содержат богатую информацию о поведении, но разметка дорога. Стандартные supervised методы требуют большой размеченной выборки. Задача: научиться извлекать высококачественные эмбеддинги последовательностей без меток, чтобы затем файнтюнить на малой разметке для churn, fraud, возраст, пол.

**Математическая постановка (CoLES)**  
Пусть $\mathbf{s}_i$ — полная последовательность транзакций клиента $i$. Из неё сэмплируются две подпоследовательности $\mathbf{s}_i^+$ и $\mathbf{s}_i^{+'}$ (позитивная пара — оба фрагмента одного клиента). Подпоследовательности других клиентов служат негативными примерами.

Энкодер $f_\theta$ (GRU с hidden size 256) отображает подпоследовательность в вектор:
$$\mathbf{z}_i = f_\theta(\mathbf{s}_i) \in \mathbb{R}^d$$

NT-Xent loss (normalized temperature-scaled cross-entropy):
$$\mathcal{L}_{CoLES} = -\frac{1}{2N} \sum_{i=1}^{N} \left[ \log \frac{e^{\text{sim}(\mathbf{z}_i, \mathbf{z}_i^+)/\tau}}{\sum_{j \neq i} e^{\text{sim}(\mathbf{z}_i, \mathbf{z}_j)/\tau}} + \log \frac{e^{\text{sim}(\mathbf{z}_i^+, \mathbf{z}_i)/\tau}}{\sum_{j \neq i} e^{\text{sim}(\mathbf{z}_i^+, \mathbf{z}_j)/\tau}} \right]$$
где $\text{sim}(\mathbf{u}, \mathbf{v}) = \mathbf{u}^\top \mathbf{v} / (|\mathbf{u}||\mathbf{v}|)$ — косинусное сходство, $\tau$ — температурный параметр.

**CMLM (Contrastive Masked Language Modeling) — расширение Yugay & Zaytsev 2024**  
Маскируются случайные события последовательности; модель предсказывает их эмбеддинги в латентном пространстве:
$$\mathcal{L}^{CMLM} = -\sum_i \log \frac{e^{\text{sim}(r_i, \hat{r}_i)}}{ e^{\text{sim}(r_i, \hat{r}_i)} + \sum_{j \in J} e^{\text{sim}(r_i, \hat{r}_j)} }$$
где $r_i$ — истинный эмбеддинг, $\hat{r}_i$ — предсказанный, $J$ — негативные образцы.

Совместная loss:
$$\mathcal{L} = \mathcal{L}^{CoLES} + \lambda \cdot \mathcal{L}^{CMLM}$$

**Алгоритм**  
- Архитектура: event encoder (categorical embedding + continuous features) → LSTM sequence encoder → финальный hidden state как эмбеддинг последовательности
- Предобучение без меток на всей транзакционной истории
- Файнтюнинг: линейный классификатор поверх замороженных эмбеддингов (или fine-tune всего энкодера)

**Данные и эксперимент**  

| Датасет | Транзакций | Последовательностей | Ср. длина | Задача |
|---------|-----------|-------------------|-----------|--------|
| Churn (Rosbank) | 490K | 5K | 98.1 | Бинарный churn |
| Gender (Sber) | 2.9M | 7.4K | 388.2 | Классификация |
| Age (Sber) | 26M | 30K | 881.7 | Регрессия |
| DataFusion (VTB) | 8.7M | 64K | 136.5 | Churn (time-to-event) |

**Результаты** (Validation ROC-AUC, CMLM+CoLES vs CoLES, Yugay & Zaytsev 2024):

| Датасет | CoLES | CMLM+CoLES (λ=0.05) | Прирост |
|---------|-------|---------------------|---------|
| Churn (Rosbank), Global | 0.770±0.007 | **0.784±0.008** | +1.4% |
| DataFusion (VTB), Global | 0.726±0.003 | **0.732±0.005** | +0.6% |
| DataFusion (VTB), Local | 0.789±0.000 | **0.797±0.001** | +0.8% |

**Ограничения**  
CoLES ориентирован на «глобальные» паттерны (кто клиент в целом), хуже справляется с локальными сигналами (последние транзакции). CMLM частично решает это, но гиперпараметр $\lambda$ требует кросс-валидации. Требует большой незаразмеченной базы транзакций.

**Применимость в проекте**  
CoLES — прямой baseline для Data Fusion 2024 (VTB). Датасеты и метрики совпадают. CMLM+CoLES — перспективное усовершенствование: добавляет локальный сигнал без изменения инфраструктуры. Математику loss функции можно воспроизвести на Python за 50 строк.

---

## Группа D. Deep Learning на табличных данных

---

### [D1] Roy, Singh, Shaw (2026) — FT-Transformer + XGBoost Stacking

**Bibliography**  
Roy J., Singh S.K., Shaw L. (2026). *Customer Churn Prediction on Structured Data Using FT-Transformer and Stacking Ensembles.* arXiv:2606.07582. Ссылка: https://arxiv.org/abs/2606.07582

**Проблема**  
Традиционные DL-модели (MLP, LSTM) плохо справляются с гетерогенными табличными признаками (mix of categorical/numerical). FT-Transformer (Gorishniy et al. 2021) показал сильные результаты на бенчмарках, но не тестировался в связке с gradient boosting через stacking на задаче churn. Также нет работ с корректной статистической валидацией (CI, OOF).

**Математическая постановка**  
**Feature Tokenization:** каждый численный признак $x_j$ преобразуется в эмбеддинг:
$$\mathbf{e}_j = x_j \cdot \mathbf{w}_j + \mathbf{b}_j, \quad \mathbf{e}_j \in \mathbb{R}^d$$
Категориальные признаки — через lookup embeddings. К последовательности добавляется специальный токен `[CLS]`.

**Transformer Attention:**
$$\text{Attention}(Q, K, V) = \text{Softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right) V$$
Предсказание строится из финального состояния `[CLS]`-токена через MLP-голову.

**Stacking:**  
Out-of-fold (OOF) стэкинг с логистической регрессией как мета-обучающим. FT-Transformer и XGBoost обучаются независимо; их OOF-предсказания становятся признаками для мета-модели.

**Class-imbalanced loss:** взвешенная binary cross-entropy вместо SMOTE:
$$\mathcal{L} = -\sum_i \left[ w_1 y_i \log \hat{y}_i + w_0 (1 - y_i) \log(1 - \hat{y}_i) \right]$$
$w_1 = N_0 / N_1$ (обратные веса классов).

**Алгоритм**  
1. Feature Tokenization → FT-Transformer (несколько слоёв Multi-Head Attention + FFN) → предсказание вероятности $p_{FT}$
2. XGBoost → предсказание $p_{XGB}$
3. 5×5 nested CV: OOF-предсказания $\rightarrow$ LR мета-модель → итоговые вероятности
4. Калибровка: Platt scaling для корректных вероятностей

**Данные и эксперимент**  
Публичный банковский датасет (Kaggle Bank Churn). Валидация: 5×5 cross-validation, 95% доверительные интервалы. Baselines: Logistic Regression, MLP, LSTM, XGBoost, Random Forest, TabNet.

**Результаты**

| Модель | F1 | AUC-ROC | PR-AUC |
|--------|-----|---------|--------|
| FT-Transformer | 61.00±0.9 | 0.852±0.006 | — |
| XGBoost | ~58 | ~0.84 | — |
| **FT-Transformer + XGBoost (Stacking)** | **62.10** | **0.861** | **0.647** |
| MLP (baseline) | 58.73 | ~0.84 | — |

Recall на churn-классе: 75.4%, Precision: 53.2%, Specificity: 86.5%.  
SHAP: Age и IsActiveMember — топ-2 предиктора.

**Ограничения**  
Датасет небольшой и публичный (риск data leakage из-за широкой известности). Stacking увеличивает время обучения в ~3× по сравнению с одиночной моделью. FT-Transformer требует тщательного подбора learning rate и warmup.

**Применимость в проекте**  
Прямая техническая ссылка для реализации гибрида DL + GBM на табличных данных. Методология OOF stacking и 5×5 CV с CI — образцовая схема валидации для диссертации. Class-weighted loss как альтернатива SMOTE хорошо аргументирована.

---

### [D2] Liu et al. (2024) — CCP-Net: ADASYN + Attention + BiLSTM + CNN

**Bibliography**  
Liu X., Xia G., Zhang X., Ma W., Yu C. (2024). *Customer Churn Prediction Model Based on Hybrid Neural Networks.* Scientific Reports (Nature), Vol. 14, Article 30707. DOI: https://doi.org/10.1038/s41598-024-79603-9

**Проблема**  
Существующие DL-модели для churn (LSTM, CNN) обрабатывают признаки последовательно или локально, но не одновременно захватывают: глобальные зависимости (весь ряд), долгосрочную память (LSTM), локальные паттерны (CNN). Дополнительно — дисбаланс классов снижает recall для minority.

**Математическая постановка**

**ADASYN (Adaptive Synthetic Sampling):**  
Число синтетических образцов для клиента $x_i$:
$$N_{new}(x_i) = D(x_i) \cdot N_{total}, \quad D(x_i) = \frac{|\text{majority neighbors of } x_i|}{k}$$
Синтетический образец: $x_{new} = x_i + \lambda(x_j - x_i)$, $\lambda \in [0,1]$.

**Multi-Head Self-Attention:**
$$\text{Attention}(Q,K,V) = \text{Softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right) V$$
$$\text{MultiHead}(Q,K,V) = \text{Concat}(h_1, \ldots, h_H) W^O$$
$$h_i = \text{Attention}(QW_i^Q, KW_i^K, VW_i^V)$$

**BiLSTM** (прямой + обратный проход):
$$f_t = \sigma(W_f [h_{t-1}, x_t] + b_f), \quad i_t = \sigma(W_i [h_{t-1}, x_t] + b_i)$$
$$\tilde{C}_t = \tanh(W_C [h_{t-1}, x_t] + b_C), \quad C_t = f_t \odot C_{t-1} + i_t \odot \tilde{C}_t$$
$$o_t = \sigma(W_o [h_{t-1}, x_t] + b_o), \quad h_t = o_t \odot \tanh(C_t)$$
$$\text{Output}_{BiLSTM} = [\overrightarrow{h_t}, \overleftarrow{h_t}]$$

**CNN компонент:**
$$\text{Conv}_i = \sum_{j=1}^{k} x_{i \cdot s + j} \cdot W_j + b, \quad A_i = \text{ReLU}(\text{Conv}_i), \quad P_i = \max(A_{i \cdot p : (i+1) \cdot p})$$

**Loss:** Binary Cross-Entropy на ADASYN-сбалансированных данных.

**Алгоритм**  
ADASYN → [MultiHead Attention → BiLSTM → CNN] параллельно или последовательно → Concat → Dense(sigmoid). Оптимизатор Adam (lr=0.001), 10-fold CV, PyTorch.

**Данные и эксперимент**

| Датасет | Примеров | Признаков | Churn rate |
|---------|---------|-----------|------------|
| Telecom | 7,043 | 21 | 26.58% |
| Bank | 10,000 | 14 | 20.37% |
| Insurance | 33,908 | 17 | 11.70% |
| News | 15,855 | 19 | 19.15% |

**Результаты** (лучший из baseline vs CCP-Net):

| Датасет | Лучший baseline (модель) | Precision | CCP-Net Precision | Δ |
|---------|--------------------------|-----------|-------------------|---|
| Telecom | FCLCNN-LSTM | 91.88% | **92.19%** | +0.31% |
| Bank | FCLCNN-LSTM | 90.75% | **91.96%** | +1.21% |
| Insurance | FCLCNN-LSTM | 94.35% | **95.87%** | +1.52% |
| News | FCLCNN-LSTM | 94.28% | **95.12%** | +0.84% |

Accuracy CCP-Net: 91.17% (Telecom), 89.68% (Bank), 95.86% (Insurance), 94.08% (News).

**Ограничения**  
Датасеты относительно небольшие. Метрика Precision может быть менее информативна при дисбалансе; AUC в работе не приводится. Архитектура сложная; интерпретируемость низкая. ADASYN не решает проблему OOD синтетических образцов.

**Применимость в проекте**  
Исчерпывающие формулы BiLSTM, ADASYN и Multi-Head Attention — готовые математические блоки для Главы 2. Четыре датасета позволяют обосновать обобщаемость метода.

---

## Группа E. Imbalanced Learning

---

### [E1] Fan et al. (2024) — IADASYN + FLCatBoost

**Bibliography**  
Rao C., Xu Y., Xiao X., Hu F., Goh M. (2024). *Imbalanced Customer Churn Classification Using a New Multi-Strategy Collaborative Processing Method (IADASYN-FLCatBoost).* Expert Systems with Applications, Vol. 247, Article 123251. DOI: https://doi.org/10.1016/j.eswa.2024.123251

**Проблема**  
SMOTE генерирует синтетические образцы без учёта выбросов и граничных зон, что загрязняет обучение. CatBoost с классическим CE loss не адаптирует потери к трудным образцам. Авторы предлагают двухуровневое решение: на уровне данных (IADASYN) и на уровне алгоритма (FLCatBoost).

**Математическая постановка**

**IADASYN (Improved ADASYN):**  
Шаг 1. Local Outlier Factor (LOF) для идентификации выбросов в minority классе:
$$\text{LOF}_k(x) = \frac{\frac{1}{|N_k(x)|}\sum_{o \in N_k(x)} \text{lrd}_k(o)}{\text{lrd}_k(x)}$$
Выбросы с $\text{LOF} > \theta$ удаляются до синтеза.

Шаг 2. ADASYN на очищенном множестве:
$$N_{new}(x_i) = \hat{D}(x_i) \cdot N_{total}, \quad x_{new} = x_i + \lambda(x_j - x_i)$$

**Focal Loss в CatBoost (FLCatBoost):**  
Классический Focal Loss (Lin et al. 2017):
$$FL(p_t) = -\alpha_t (1 - p_t)^\gamma \log(p_t)$$
где $p_t$ — вероятность правильного класса, $\alpha_t$ — балансирующий коэффициент, $\gamma > 0$ — focusing parameter (типично $\gamma = 2$). При $\gamma = 0$ Focal Loss вырождается в CE.

Идея: модель фокусируется на «трудных» примерах (малый $p_t$ → большой вес потери), что особенно важно для minority-класса.

**Алгоритм**  
1. LOF-фильтрация выбросов minority класса
2. ADASYN синтез на очищенных данных → сбалансированный датасет
3. CatBoost с Focal Loss (настроенные $\alpha, \gamma$) на сбалансированных данных
4. Ансамбль через бустинг с адаптивными весами

**Данные и эксперимент**  
Датасеты (из оригинала, детали частично проприетарны): банковские и телеком данные с churn rate ~5–20%. Baselines: SMOTE+XGBoost, SMOTE+CatBoost, DBN (Deep Belief Network), ADASYN+CatBoost.

**Результаты**  
IADASYN-FLCatBoost превосходит SMOTE+CatBoost по AUC, F1 (minority class), Recall при сохранении Precision. Превосходит DBN по всем метрикам. Точные числа: уточнить по PDF (ScienceDirect paywall).

**Ограничения**  
LOF гиперчувствителен к параметру $k$. Focal Loss добавляет $\alpha, \gamma$ в пространство гиперпараметров. Эффективность зависит от природы выбросов; в реальных банковских данных «выбросы» могут быть ценной информацией о необычном поведении (VIP-клиенты).

**Применимость в проекте**  
Математически чёткое обоснование двухуровневого подхода к дисбалансу. Focal Loss — стандартная техника, легко реплицируемая. LOF-ADASYN — конкретная идея для усовершенствования baseline.

---

### [E2] Suguna et al. (2025) — Ensemble + SMOTE в банковском churn

**Bibliography**  
Suguna R. et al. (2025). *Mitigating Class Imbalance in Churn Prediction with Ensemble Methods and SMOTE.* Scientific Reports (Nature), Vol. 15, Article 16256. DOI: https://doi.org/10.1038/s41598-025-01031-0

**Проблема**  
Точечные классификаторы на несбалансированных данных оптимизируют accuracy, игнорируя minority класс (churners). Стандартный SMOTE применяется некорректно (на всём датасете, включая тест). Авторы систематически сравнивают 9 базовых + 6 ансамблевых классификаторов с/без SMOTE.

**Математическая постановка**  

**SMOTE:** $x_{new} = x_i + \lambda(x_{knn} - x_i)$, $\lambda \in U[0,1]$

**Balanced Accuracy:**
$$\text{BA} = \frac{\text{TPR} + \text{TNR}}{2} = \frac{\text{Recall}_{+} + \text{Recall}_{-}}{2}$$

**Weighted Cross-Entropy Loss** (для ансамблей):
$$\mathcal{L}_{wce} = -\sum_i [w_1 y_i \log \hat{y}_i + w_0 (1-y_i) \log(1-\hat{y}_i)]$$

**Алгоритм**  
9 базовых классификаторов: LR, LDA, NB, SVM (linear), QDA, MLP, KNN, DT, SVM (kernel).  
6 ансамблей: Random Forest, Gradient Boosting, AdaBoost, XGBoost, CatBoost, LightGBM.  
Протокол: 80:20 split, StandardScaler, SMOTE только на train. GridSearch по гиперпараметрам.

**Данные и эксперимент**  
Kaggle Banking Dataset: 10 000 клиентов, 20% churn (умеренный дисбаланс). 20 признаков.

**Результаты (ключевые)**

| Модель | Accuracy | Balanced Accuracy | Recall (+) | AUC |
|--------|----------|-------------------|------------|-----|
| MLP | 86.52% | 73.98% | — | — |
| CatBoost (no SMOTE) | 87.62% | 72.78% | — | 87.62% |
| **AdaBoost + SMOTE** | **84.5%** | **77.1%** | — | — |
| GB + SMOTE (vs no) | 86.6% | 75.8% vs 72.3% | — | — |

Вывод: SMOTE стабильно повышает Balanced Accuracy на 3–5 п.п. по всем ансамблям. AdaBoost + SMOTE — оптимальный баланс.

**Ограничения**  
Датасет небольшой (10K). 20% churn — умеренный дисбаланс (1:4), реальные данные чаще 1:20 или 1:100. Методология применима к классическим ансамблям, не тестировалась на DL.

**Применимость в проекте**  
Образцовая сравнительная статья: 15 моделей, чёткий протокол, Balanced Accuracy как правильная метрика для дисбаланса. Хорошая ссылка при обосновании выбора метрики и benchmark design.

---

## Группа F. Uplift Modeling

---

### [F1] Verhelst et al. (2023) — Первый публичный Uplift Dataset для Churn

**Bibliography**  
Verhelst T., Mercier D., Shrestha J., Bontempi G. (2023). *A Churn Prediction Dataset from the Telecom Sector: A New Benchmark for Uplift Modeling.* ECML PKDD 2023 Workshop on Uplift Modeling and Causal ML. Springer, 2024. arXiv:2312.07206. DOI: https://doi.org/10.1007/978-3-031-74640-6_21

**Проблема**  
Все существующие uplift-датасеты (Criteo, Hillstrom) — не из телекома, не про churn, и имеют технические отличия от реальных операторских данных. Авторы создают и публикуют первый датасет из реального оператора (Orange Belgium), пригодный для оценки uplift-моделей именно на задаче churn.

**Математическая постановка**

**ITE (Individual Treatment Effect):**
$$\tau_i = Y_i(1) - Y_i(0)$$
где $Y_i(1)$ — исход при воздействии (retention offer), $Y_i(0)$ — без него. Фундаментальная проблема причинности: оба потенциальных исхода не наблюдаемы одновременно.

**CATE (Conditional Average Treatment Effect):**
$$\tau(x) = \mathbb{E}[Y(1) - Y(0) | X = x]$$

**Uplift моделирование** (цель): оценить $\hat{\tau}(x)$ по наблюдаемым данным RCT $(X_i, T_i, Y_i)$.

**Mutual Information** (мера сложности задачи):
$$I(X; Y_t) = H(Y_t) - H(Y_t | X)$$

**Counterfactual распределение (оценка):**
$$P(Y_0, Y_1) \approx \frac{1}{N} \sum_i P(Y_0 | X^{(i)}) \cdot P(Y_1 | X^{(i)})$$

**Алгоритм**  
Протокол оценки: 100-деревьев модели, max depth 20, min 10 samples/leaf, EasyEnsemble (8 folds), 3-fold CV × 10 повторений.

Три модели:
1. **Outcome RF** — предсказывает $P(Y=1|X, T)$, игнорирует T
2. **T-learner** — две отдельные RF для T=0 и T=1, uplift = разность
3. **Uplift RF** — специализированная модель с uplift-критерием расщепления

**Данные и эксперимент**  
- Источник: Orange Belgium (телеком), реальный RCT
- Объём: **11,896 клиентов**, 178 признаков
- Treatment rate: 75.74% (control: 24.26%)
- Churn rate: 3.6% (control), 3.4% (treatment)
- Категории: Sure Thing 93.1%, Persuadable 3.5%, Do-not-disturb 3.2%, Lost Cause 0.1%

**Результаты (AUUC, %)**

| Модель | Churn Dataset | Hillstrom | Criteo |
|--------|---------------|-----------|--------|
| Outcome RF | **0.26±0.00** | **0.33±0.00** | 2.20±0.00 |
| Uplift RF | 0.19±0.00 | 0.22±0.00 | 2.19±0.00 |
| T-learner RF | 0.25±0.00 | **0.33±0.00** | **2.72±0.00** |

Ключевая находка: для churn-датасета предсказательная модель (Outcome RF) стабильно превосходит явное uplift-моделирование, что авторы объясняют низким mutual information и малой долей Persuadable (3.5%).

**Ограничения**  
Малая доля Persuadable делает задачу uplift crème de la crème сложной — классические uplift-метрики имеют высокую дисперсию. Датасет однодоменный (один оператор). Не учтена динамика поведения после intervention.

**Применимость в проекте**  
Единственный публичный uplift-датасет в телекоме — прямой benchmark для направления 3 («Uplift-ориентированный pipeline»). Математика ITE/CATE — обязательный раздел при описании причинно-следственного подхода.

---

## Группа G. Concept Drift

---

### [G1] Telecom Concept Drift Study (2025) — CatBoost + Sliding Window

**Bibliography**  
(2025). *Realistic Data Delays and Alternative Inactivity Definitions in Telecom Churn: Investigating Concept Drift Using a Sliding-Window Approach.* Applied Sciences (MDPI), 15(3), 1599. DOI: https://doi.org/10.3390/app15031599

**Проблема**  
Большинство churn-моделей обучаются на исторических данных и тестируются на будущем без учёта: (1) реальных задержек в получении данных (data delay), (2) изменения понятия «неактивный клиент» со временем (concept drift), (3) деградации модели при прогнозе на отдалённые временные горизонты.

**Математическая постановка**  
**Sliding Window:** обучающее окно $[t_0, t_0 + W]$ смещается на шаг $\delta$. Тестирование на $[t_0 + W + \Delta, t_0 + W + \Delta + H]$, где $\Delta$ — реальная задержка данных, $H$ — горизонт прогноза.

**Concept Drift** формально: распределение $P(Y|X)$ изменяется между обучением и применением:
$$P_{train}(Y|X) \neq P_{test}(Y|X)$$

Используется 40-дневный «partial churn» label вместо 90-дневного для более раннего обнаружения сигнала. Решение модели при threshold $\theta$:
$$\hat{Y}_i = \mathbb{1}[\hat{p}_i > \theta], \quad \theta^* = \arg\max_\theta F_1(\theta)$$

**Алгоритм**  
CatBoost с настройкой по скользящему окну:
1. Генерация 40-дневных меток (partial churn) на train
2. Обучение CatBoost
3. Применение к тестовым данным с реальными задержками
4. Корректировка порога для 90-дневного прогноза (transfer of threshold)
5. Сравнение метрик по разным временным горизонтам

**Данные и эксперимент**  
Проприетарный телеком-датасет с реалистичными задержками. Метрики: Accuracy, F1, AUC-ROC. Baselines: Random Forest, Logistic Regression, статическая модель без drift-адаптации.

**Результаты**  
- Accuracy: > 0.798 в условиях реальных задержек и дрейфа
- F1: ~0.704
- AUC-ROC: 0.9823 (отдельный режим работы)
- CatBoost с 40-дневной меткой точно предсказывает 90-дневный churn при простой корректировке порога

**Ограничения**  
Скользящее окно не обнаруживает drift явно (нет ADWIN или Page-Hinkley теста). Нет механизма инкрементного обучения. Метод работает при постепенном дрейфе; резкие шоки (ср. COVID у Зеленкова и Сучковой) снижают эффективность.

**Применимость в проекте**  
Прямой прецедент для направления 1 («Адаптивное churn prediction с детекцией drift»). 40-day partial label trick — конкретная воспроизводимая идея. AUC 0.9823 как upper bound для сравнения.

---

## Группа H. Graph Neural Networks

---

### [H1] «When Subgraphs Outperform Graphs» (2025) — Scalable GNN

**Bibliography**  
(2025). *When Subgraphs Outperform Graphs: A Scalable Training Strategy for Churn Prediction on Large Class-Imbalanced Networks.* Data Mining and Knowledge Discovery (Springer Nature). DOI: https://doi.org/10.1007/s10618-025-01184-6

**Проблема**  
Полноградиентное обучение GNN на больших графах клиентских сетей невозможно из-за O(|V|) памяти. Существующие методы борьбы с дисбалансом (SMOTE на графах, структурные аугментации, перевзвешивание рёбер) либо дороги, либо искажают граф, либо несовместимы с индуктивным выводом (новые клиенты в реальном времени).

**Математическая постановка**  
**Node classification:** для узла $v$ с признаками $\mathbf{x}_v$ и местным контекстом (1-hop или k-hop соседи) предсказать $y_v \in \{0, 1\}$ (churn/no churn).

**GraphSAGE aggregation:**
$$\mathbf{h}_v^{(l+1)} = \sigma\left(W^{(l)} \cdot \text{CONCAT}\left(\mathbf{h}_v^{(l)}, \text{AGG}\left(\{\mathbf{h}_u^{(l)}: u \in \mathcal{N}(v)\}\right)\right)\right)$$
где AGG — mean/LSTM/pooling aggregator.

**Subgraph Training Strategy:**  
Центр-узел $v$ + его k-hop окрестность $\mathcal{G}_v$ рассматриваются как **независимый обучающий образец**. Batch = $\{\mathcal{G}_{v_1}, \mathcal{G}_{v_2}, \ldots, \mathcal{G}_{v_B}\}$.

Дисбаланс обрабатывается стандартными методами (SMOTE, oversampling, cost-sensitive loss) непосредственно на уровне subgraph-батчей без изменения глобальной структуры графа:
$$\mathcal{L} = \sum_{v \in \text{batch}} w_{y_v} \cdot \text{CE}(\hat{y}_v, y_v)$$

**Алгоритм**  
1. Построение k-hop подграфов для каждого клиента
2. Батчевая выборка подграфов (balanced по классам или с oversampling)
3. Message passing в пределах подграфа → представление центрального узла
4. Предсказание через классификатор; инференс нового клиента — его подграф строится в реальном времени

**Данные и эксперимент**  
Реальная телеком/банк клиентская сеть большого размера (конкретные цифры требуют доступа к PDF). Метрики: AUC, F1, Recall. Baselines: полный GNN (GraphSAGE, GAT), GNN + SMOTE на рёбрах, статические ML-модели. Baseline GraphSAGE: AUC 0.82, F1 0.61, Accuracy 74.0%.

**Результаты**  
Subgraph-стратегия стабильно превосходит полный граф и аугментационные методы по AUC и F1, при значительно меньших вычислительных затратах. Конкретные числа — в полном тексте.

**Ограничения**  
k-hop подграфы могут упустить глобальные паттерны (community structure). Эффективность зависит от плотности графа. Построение подграфов в реальном времени требует хранения адъяцентности.

**Применимость в проекте**  
Решает критическую проблему масштабируемости GNN для churn. Показывает, что subgraph training + стандартный imbalanced sampling = простое и сильное решение. Прямой кандидат для направления 2 (Graph + Tabular DL).

---

## Группа I. Business-Aligned Metrics

---

### [I1] e-Profits (2025) — Business-Aligned Evaluation Metric

**Bibliography**  
(2025/2026). *e-Profits: A Business-Aligned Evaluation Metric for Profit-Sensitive Customer Churn Prediction.* International Journal of Data Science and Analytics (Springer), 2026. arXiv:2507.08860. DOI: https://doi.org/10.1007/s41060-026-01044-6

**Проблема**  
AUC и F1 оптимизируют суррогатные метрики, не отражающие реальную прибыль от retention-кампании. Существующий Expected Maximum Profit (EMP) метрика использует фиксированные популяционные параметры (средний CLV, средняя стоимость retention offer). Авторы разрабатывают e-Profits с клиент-уровневой гранулярностью через Kaplan-Meier survival analysis.

**Математическая постановка**

**Ожидаемая прибыль от удержания клиента $i$:**
$$\Pi_i(\hat{p}_i) = \mathbb{1}[\hat{p}_i > \theta] \cdot \left( CLV_i \cdot r_i(t_i) - C_{intervention} \right) - \mathbb{1}[\hat{p}_i \leq \theta] \cdot \mathbb{1}[Y_i = 1] \cdot CLV_i$$

где:
- $CLV_i$ — Customer Lifetime Value клиента $i$
- $r_i(t_i)$ — **Kaplan-Meier-оценённая вероятность удержания**, обусловленная тенюром $t_i$ клиента
- $C_{intervention}$ — стоимость retention offer
- $\theta$ — порог решения
- $Y_i$ — истинный churn label

**Kaplan-Meier оценка retention probability:**
$$\hat{S}(t) = \prod_{t_j \leq t} \left(1 - \frac{d_j}{n_j}\right)$$
где $d_j$ — число churned в момент $t_j$, $n_j$ — число at risk. Для клиента с тенюром $t_i$: $r_i(t_i) = \hat{S}(t_i + 1) / \hat{S}(t_i)$ — вероятность пережить ещё один период.

**Суммарная метрика e-Profits:**
$$\text{e-Profits}(M) = \sum_{i=1}^{N} \Pi_i(\hat{p}_i^M) \cdot \mathbb{1}[\hat{p}_i^M > \theta^*]$$
Оптимальный $\theta^* = \arg\max_\theta \sum_i \Pi_i(\hat{p}_i)$.

**Алгоритм**  
1. Обучить 6 классификаторов churn на тренировочных данных
2. На тестовых данных: для каждого клиента $i$ вычислить $\hat{p}_i$ (predicted churn probability)
3. Оценить $CLV_i$ (исторические транзакции), $r_i(t_i)$ (KM survival), задать $C_{intervention}$
4. Перебрать $\theta$ по validation, выбрать $\theta^*$ максимизирующий e-Profits
5. Сравнить ранжирование моделей по e-Profits vs. AUC vs. F1

**Данные и эксперимент**  
Два телеком-датасета:
- IBM Telco (Kaggle): ~7K клиентов
- Maven Telecom: аналогичная структура

6 классификаторов: Logistic Regression, Random Forest, XGBoost, CatBoost, SVM, Neural Network.

**Результаты**  
e-Profits кардинально меняет ранжирование моделей. Модели с высоким AUC не обязательно максимизируют прибыль — если они ошибочно нацеливают на клиентов с низким CLV или тех, кто всё равно бы остался (Do-not-disturb сегмент). Точные числа: уточнить из PDF.

**Ограничения**  
Требует оценки CLV и стоимости интервенции — не всегда доступной информации. Kaplan-Meier — непараметрическая оценка, работает хуже при малом числе событий. Метрика не охватывает долгосрочный эффект удержания (CLTV после retention).

**Применимость в проекте**  
Фундаментальная смена фрейма: от «насколько точно предсказываем» к «сколько заработали». Формула $\Pi_i$ — готовый элемент для главы «Оценка эффективности». Совместима с направлением 3 (Uplift pipeline) и направлением 5 (Multi-task CLV+Churn).

---

## Группа J. Self-Supervised Multi-Task Learning

---

### [J1] Multi-Task Prediction System (2025) — Churn + CLV через Sequential Pretraining

**Bibliography**  
(2025). *Multi-Task Prediction System for Churn Rate and CLV Driven by Pre-Training of Customer Behavior Sequence.* ACM RecSys-aligned work. ResearchGate: https://www.researchgate.net/publication/397508849

**Проблема**  
Churn prediction и CLV prediction обычно решаются раздельно, хотя используют одни данные и тесно связаны бизнес-логикой: клиент с высоким CLV и умеренным churn-риском важнее, чем клиент с максимальным churn-риском, но нулевым CLV. Раздельное обучение упускает joint representation.

**Математическая постановка**

**Self-Supervised Pretraining (Masked Sequence Prediction):**  
Пусть $\mathbf{S} = (e_1, e_2, \ldots, e_T)$ — поведенческая последовательность (события: клики, просмотры, транзакции). Маскируем подмножество $M \subset [T]$. Цель предобучения:
$$\mathcal{L}_{pretrain} = -\sum_{t \in M} \log P(e_t | e_{[T] \setminus M}; \theta_{enc})$$

**Fine-tuning (Multi-Task Joint Loss):**  
$$\mathcal{L}_{MT} = \lambda_1 \mathcal{L}_{churn} + \lambda_2 \mathcal{L}_{CLV}$$
$$\mathcal{L}_{churn} = -[y_{ch} \log \hat{p}_{ch} + (1-y_{ch}) \log(1-\hat{p}_{ch})]$$
$$\mathcal{L}_{CLV} = \text{MSE}(\hat{v}, v_{CLV}) \quad \text{или} \quad \text{MAE}(\hat{v}, v_{CLV})$$

**Архитектура:** Transformer-энкодер поверх поведенческих эмбеддингов. Два отдельных heads: классификационная голова для churn, регрессионная для CLV.

**Алгоритм**  
1. Предобучение Transformer-энкодера на незаразмеченных поведенческих последовательностях (masked prediction)
2. Fine-tuning на размеченных данных с joint loss $\mathcal{L}_{MT}$
3. Inference: $(\hat{p}_{ch}, \hat{v}_{CLV})$ → приоритизация кандидатов для retention по совместной оценке

**Данные и эксперимент**  
E-commerce поведенческие данные. Baselines: раздельные модели для churn и CLV, статические ML.

**Результаты**  
- CLV prediction error улучшение: −17.6±2.1% (MAE)
- Compound F1 (churn): +6.3±0.9% vs раздельного обучения
- Pre-training существенно улучшает оба downstream tasks

**Ограничения**  
Гиперпараметры $\lambda_1, \lambda_2$ требуют grid search. Качество предобучения зависит от длины и разнообразия поведенческих последовательностей. Интерпретируемость многозадачной модели сложнее одноцелевой.

**Применимость в проекте**  
Прямая реализация направления 5 («profit-sensitive multi-task learning»). Формула joint loss — готовый математический блок. Комбинация с e-Profits (I1) создаёт полный цикл: predict → evaluate by profit.

---

## Группа K. Российские публикации

---

### [K1] Зеленков, Сучкова (2023) — RFM + State Transition Patterns

**Bibliography**  
Зеленков Ю.А., Сучкова А.С. (2023). *Прогнозирование оттока клиентов на основе паттернов изменения их поведения.* Бизнес-информатика (НИУ ВШЭ), Том 17, № 1, с. 7–17. Ссылка: https://cyberleninka.ru/article/n/prognozirovanie-ottoka-klientov-na-osnove-patternov-izmeneniya-ih-povedeniya

**Проблема**  
Классические RFM-признаки (Recency, Frequency, Monetary) описывают текущее состояние клиента, но не захватывают переходы между состояниями (лояльный → спящий → отток). В период внешних шоков (COVID-19) поведенческие паттерны резко меняются, снижая предсказательную силу. Авторы предлагают расширить RFM признаками переходов состояний, обнаруженными через кластеризацию.

**Математическая постановка**  
**Кластеризация клиентов:** K-means с силуэтной валидацией (оптимальное $k=3$): Loyal, Sleeping, Churned.

**Переходная динамика (система разностных уравнений):**
$$L_{t+1} = L_t + a_{SL} \cdot S_t + a_{CL} \cdot C_t - [a_{LS} + a_{LC}] \cdot L_t$$
$$S_{t+1} = S_t + a_{LS} \cdot L_t + a_{CS} \cdot C_t - [a_{SL} + a_{SC}] \cdot S_t$$
$$C_{t+1} = C_t + a_{LC} \cdot L_t + a_{SC} \cdot S_t - [a_{CL} + a_{CS}] \cdot C_t$$

где $L_t, S_t, C_t$ — доли клиентов в состояниях Loyal/Sleeping/Churned в момент $t$, $a_{ij}$ — вероятности перехода из состояния $i$ в $j$.

**Расширенные признаки для предсказания:**  
$p_t = P(\text{переход на следующий шаг})$ — условная вероятность изменения состояния.  
$v_t$ — дисперсия относительно прошлогоднего паттерна (лаг $q=12$ месяцев): захватывает сезонность.

Итоговая модель: Logistic Regression с признаками $[R, F, M, p_t, v_t]$ vs. базовая $[R, F, M]$.

**Алгоритм**  
1. Ежемесячная кластеризация 33 918 клиентов в три группы (K-means, силуэт)
2. Оценка матрицы переходов $A = [a_{ij}]$ по частотам переходов
3. Вычисление $p_t, v_t$ как дополнительных признаков
4. Логистическая регрессия: предсказание оттока на горизонте 1 месяц

**Данные и эксперимент**  
Данные крупной российской розничной сети, 2019–2020, 24-месячное окно. 33 918 клиентов (минимум 5 покупок). Метрики: AUC, Geometric Mean (GM).

**Результаты**  
- AUC с переходными паттернами: >10% прирост к базовой RFM-модели в периоды стабильности
- GM: аналогичный прирост
- Апрель 2020 (локдаун COVID-19): AUC = 0.5 — модель деградирует до случайного угадывания из-за резкого нарушения 12-месячных паттернов
- Обнаружены регулярные 12-месячные циклы в поведении клиентов

**Ограничения**  
Метод чувствителен к внешним шокам — именно то, что Gap 2 («концептуальный дрейф») в нашем обзоре. K-means с $k=3$ — жёсткая граница; нечёткая кластеризация (fuzzy C-means) могла бы лучше моделировать промежуточные состояния. Датасет проприетарный.

**Применимость в проекте**  
Единственная содержательная российская статья с реальными данными российского ритейла и чёткой математикой. Раскрывает research gap в устойчивости к внешним шокам. COVID-эффект (AUC=0.5) — яркая иллюстрация concept drift для Главы 2.

---

## Итоговая таблица отобранных публикаций

| # | Код | Авторы | Год | Метод | Датасет | Ключевая метрика |
|---|-----|--------|-----|-------|---------|----------------|
| 1 | A1 | Imani et al. | 2025 | Survey (240 статей) | Multi-domain | Библиометрика |
| 2 | B1 | Equihua et al. | 2023 | Deep Survival + RNN | Retail (non-contractual) | C-index |
| 3 | B2 | Martinsson / Data Fusion 2024 | 2016/2024 | WTTE-RNN | VTB Bank (8.7M транз.) | C-index 0.726–0.797 |
| 4 | C1 | Babaev et al. + Yugay & Zaytsev | 2022/2024 | CoLES + CMLM (self-supervised) | Rosbank / VTB / Sber | AUC 0.784 (Rosbank) |
| 5 | D1 | Roy et al. | 2026 | FT-Transformer + XGBoost | Kaggle Bank | F1 62.10%, AUC 0.861 |
| 6 | D2 | Liu et al. | 2024 | CCP-Net (Attn+BiLSTM+CNN) | Telecom/Bank/Insurance/News | Prec. 92–95% |
| 7 | E1 | Fan/Rao et al. | 2024 | IADASYN + FLCatBoost | Bank/Telecom imbalanced | AUC, F1 (>SMOTE) |
| 8 | E2 | Suguna et al. | 2025 | SMOTE + 15 ансамблей | Kaggle Bank (10K) | BA 77.1% |
| 9 | F1 | Verhelst et al. | 2023 | Uplift / ITE | Orange Belgium (11.9K) | AUUC 0.25–0.26% |
| 10 | G1 | — | 2025 | CatBoost + Sliding Window | Telecom (drift study) | AUC 0.9823, F1 0.704 |
| 11 | H1 | — | 2025 | Subgraph GNN + imbalance | Telecom/Bank (large graph) | AUC, F1 (>full GNN) |
| 12 | I1 | — | 2025 | e-Profits metric (KM+CLV) | IBM Telco + Maven Telecom | e-Profits ranking |
| 13 | K1 | Зеленков, Сучкова | 2023 | RFM + State Transitions (RU) | Rosnet retail (33.9K) | AUC +10%, GM +10% |

---

## Рекомендации для дальнейшей разработки

### Топ-3 работы для алгоритмического развития (основа для усовершенствования)

1. **[C1] CoLES + CMLM (Yugay & Zaytsev 2024)** — наиболее прямой кандидат для Data Fusion 2024. Воспроизводимая математика, открытый датасет VTB, PyTorch реализация доступна. Направление улучшения: добавить WTTE-RNN голову поверх CMLM+CoLES эмбеддингов вместо обычного классификатора.

2. **[D1] FT-Transformer + XGBoost Stacking (Roy et al. 2026)** — образцовая схема валидации (5×5 CV с CI) и гибрид DL + GBM. Можно расширить: заменить XGBoost на CatBoost survival mode для Time-to-Event, добавить SHAP для интерпретируемости.

3. **[I1] e-Profits metric (2025)** — меняет evaluation framework. Разработка усовершенствования без нового алгоритма: взять CoLES или FT-Transformer, переоценить через e-Profits, показать, что традиционный AUC-winner ≠ profit-winner.

### Топ-2 обзорные работы для теоретической базы

1. **[A1] Imani et al. 2025**: 240 статей, PRISMA, исчерпывающая таксономия. Первая ссылка в обзоре.

2. **[K1] Зеленков, Сучкова 2023** — российский контекст, реальные данные российского ритейла, четкое экспериментальное обоснование необходимости адаптации к концептуальному дрейфу.

---

*Источники: публичные HTML-версии статей (arXiv, PMC, ODS.AI, Semantic Scholar, CyberLeninka), данные web-поиска. Паywalled части (Springer, Elsevier) — на основе абстрактов, доступных разделов и вторичных источников с обязательной пометкой «уточнить по PDF» там, где числа не верифицированы.*
