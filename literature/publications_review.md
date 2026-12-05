# Обзор современных публикаций по прогнозированию оттока клиентов (2022-2026)

**Исследовательский обзор проекта по прогнозированию оттока клиентов**  
Дата составления обзора: 2026-07-28  
Всего источников: 37

---

## 1. Ключевые обзоры (Survey Papers)

### [S1] Imani, M., Joudaki, M., Beikmohammadi, A., Arabnia, H. R. (2025). *Customer Churn Prediction: A Systematic Review of Recent Advances, Trends, and Challenges in Machine Learning and Deep Learning*

- **Журнал:** Machine Learning and Knowledge Extraction (MDPI), 7(3), 105
- **DOI:** [https://doi.org/10.3390/make7030105](https://doi.org/10.3390/make7030105)
- **Ссылка:** [https://www.mdpi.com/2504-4990/7/3/105](https://www.mdpi.com/2504-4990/7/3/105)
- **Вклад:** Систематический обзор 240 рецензируемых статей за 2020–2024 гг. по телекому, ритейлу, банкингу, здравоохранению, образованию и страхованию. Показывает устойчивый рост применения ансамблевых методов (XGBoost, LightGBM, CatBoost) и умеренный, но стабильный рост глубокого обучения.
- **Датасеты:** Обзорный — охватывает большинство публичных датасетов области.
- **Ключевые выводы:** Доминирование Gradient Boosting техник в 2022–2023; DL-подходы (LSTM, Transformer) растут, но отстают; concept drift и интерпретируемость — главные исследовательские пробелы.

### [S2] Yılmaz, A. et al. (2025). *A Comprehensive Survey on Customer Churn Analysis Studies*

- **Журнал:** Journal of Information and Telecommunication (Taylor &amp; Francis), Vol 10, No 1, pp. 24–70
- **DOI:** [https://doi.org/10.1080/24751839.2025.2528440](https://doi.org/10.1080/24751839.2025.2528440)
- **Ссылка:** [https://www.tandfonline.com/doi/full/10.1080/24751839.2025.2528440](https://www.tandfonline.com/doi/full/10.1080/24751839.2025.2528440)
- **Вклад:** Исследует клиентский путь и точки контакта; рассматривает ML-алгоритмы для churn prediction в телекоме, банкинге и гейминге; систематизирует типы признаков и ограничения текущих подходов; предлагает будущие направления.
- **Опубликовано:** 10 июля 2025

### [S3] Preprints.org (2025). *Customer Churn Prediction: A Review of Recent Advances, Trends, and Challenges in Conventional Machine Learning and Deep Learning*

- **Ресурс:** Preprints.org (препринт, март 2025)
- **Ссылка:** [https://www.preprints.org/manuscript/202503.1969/v1](https://www.preprints.org/manuscript/202503.1969/v1)
- **Вклад:** Дополнительный обзор тенденций, разбор классических ML и DL подходов, отдельный акцент на вызовах практического развёртывания.

### [S4] Mamun, M.N.H. (2025). *Advancements in Machine Learning for Customer Retention: A Systematic Literature Review of Predictive Models and Churn Analysis*

- **Ресурс:** SSRN Working Paper
- **Ссылка:** [https://papers.ssrn.com/sol3/papers.cfm?abstract_id=5363567](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=5363567)
- **Вклад:** Метаанализ предиктивных моделей удержания; сравнение подходов по отраслям.

---

## 2. Мировые публикации по группам подходов

### 2.1 Классические ML — бустинг, бейзлайны, бенчмарки

### [C1] Камалходжаева Н., Шиков А.Н. (2022). *Исследование и анализ алгоритмов машинного обучения для прогнозирования оттока клиентов в телекоммуникационной компании*

- **Журнал:** Международный научно-исследовательский журнал
- **Ссылка:** [https://cyberleninka.ru/article/n/issledovanie-i-analiz-algoritmov-mashinnogo-obucheniya-dlya-prognozirovaniya-ottoka-klientov-v-telekommunikatsionnoy-kompanii](https://cyberleninka.ru/article/n/issledovanie-i-analiz-algoritmov-mashinnogo-obucheniya-dlya-prognozirovaniya-ottoka-klientov-v-telekommunikatsionnoy-kompanii)
- **Вклад:** Сравнение 11 алгоритмов на телеком-датасете; Random Forest (83.69%), Gradient Boosting (83.45%), XGBoost (83.3%) лучшие после SMOTE-балансировки.
- **Датасет:** 7 043 клиента телекоммуникационной компании.
- **Метрики:** Accuracy, AUC, Precision, Recall, F1.

### [C2] Alqahtani, H. et al. (2025). *Machine Learning Models for Bank Customer Churn Prediction: A Comparative Study of LightGBM, CatBoost, and XGBoost*

- **Конференция:** International Conference on Big Data, AI and Digital Economy (ACM, 2025)
- **DOI:** [https://dl.acm.org/doi/full/10.1145/3767052.3767054](https://dl.acm.org/doi/full/10.1145/3767052.3767054)
- **Вклад:** LightGBM — лучшая модель с accuracy 91.4%, AUC 94.8%, Recall 87.7% в банковском секторе; XGBoost показывает максимальную точность 98.3% на части разбиений.
- **Датасет:** Публичный датасет оттока клиентов банка.

### [C3] Roy, J., Singh, S.K., Shaw, L. (2026). *Customer Churn Prediction on Structured Data Using FT-Transformer and Stacking Ensembles*

- **Ресурс:** arXiv:2606.07582
- **Ссылка:** [https://arxiv.org/abs/2606.07582](https://arxiv.org/abs/2606.07582)
- **Вклад:** Гибридный ансамбль FT-Transformer + XGBoost со стэкингом через логистическую регрессию; F1 62.10% (+3.37 к MLP), AUC-ROC 0.861; class-weighted loss вместо синтетической передискретизации.
- **Датасет:** Публичный датасет оттока клиентов банка (Kaggle).
- **Метрики:** F1, AUC-ROC, PR-AUC с 95% доверительными интервалами.

### [C4] Gkonis, P., Tsakalos, G. (2025). *Deep Dive Into Churn Prediction in the Banking Sector: The Challenge of Hyperparameter Selection and Imbalanced Learning*

- **Журнал:** Journal of Forecasting (Wiley), Vol. 44, No. 2, pp. 281–296
- **DOI:** [https://doi.org/10.1002/for.3194](https://doi.org/10.1002/for.3194)
- **Ссылка:** [https://onlinelibrary.wiley.com/doi/full/10.1002/for.3194](https://onlinelibrary.wiley.com/doi/full/10.1002/for.3194)
- **Вклад:** Систематически исследует влияние функций активации (в т.ч. APTx), оптимизаторов и техник передискретизации на DNN для банковского churn; APTx улучшает прогностическую способность.
- **Датасет:** Банковский датасет.
- **Метрики:** Accuracy, AUC.

### [C5] (2025). *A Comprehensive Evaluation of Machine Learning and Deep Learning Models for Churn Prediction*

- **Журнал:** Information (MDPI), 16(7), 537
- **DOI:** [https://doi.org/10.3390/info16070537](https://doi.org/10.3390/info16070537)
- **Ссылка:** [https://www.mdpi.com/2078-2489/16/7/537](https://www.mdpi.com/2078-2489/16/7/537)
- **Вклад:** Сравнение XGBoost, CNN и ансамблевого DL с предобучением на трёх датасетах; ensemble DL достигает accuracy 95.96% (страхование) и 98.42% (телеком).
- **Датасеты:** Insurance churn, ISP churn, Telecom churn.

---

### 2.2 Нейросетевые и гибридные подходы (DL, RNN/LSTM, CNN)

### [N1] Hussain, S. et al. (2023). *Customer Churn Prediction Using Composite Deep Learning Technique*

- **Журнал:** Scientific Reports (Nature), Vol. 13, Article 17491
- **DOI:** [https://doi.org/10.1038/s41598-023-44396-w](https://doi.org/10.1038/s41598-023-44396-w)
- **Ссылка:** [https://www.nature.com/articles/s41598-023-44396-w](https://www.nature.com/articles/s41598-023-44396-w)
- **Вклад:** Предложена гибридная архитектура BiLSTM + CNN; BiLSTM захватывает двунаправленный контекст последовательности, CNN — локальные паттерны. Accuracy 81% на эталонном датасете.
- **Датасет:** Benchmark телеком-датасет.

### [N2] Liu, X. et al. (2024). *Customer Churn Prediction Model Based on Hybrid Neural Networks*

- **Журнал:** Scientific Reports (Nature), Vol. 14, Article 30707
- **DOI:** [https://doi.org/10.1038/s41598-024-79603-9](https://doi.org/10.1038/s41598-024-79603-9)
- **Ссылка:** [https://www.nature.com/articles/s41598-024-79603-9](https://www.nature.com/articles/s41598-024-79603-9)
- **Вклад:** CCP-Net: ADASYN + Multi-Head Self-Attention + BiLSTM + CNN. Модель достигает Precision 92.19% (телеком), 91.96% (банк), 95.87% (страхование), 95.12% (новости).
- **Датасеты:** Telecom, Bank, Insurance, News datasets.

### [N3] Equihua, J.P., Nordmark, H., Ali, M., Lausen, B. (2023). *Modelling Customer Churn for the Retail Industry in a Deep Learning Based Sequential Framework*

- **Ресурс:** arXiv:2304.00575
- **Ссылка:** [https://arxiv.org/abs/2304.00575](https://arxiv.org/abs/2304.00575)
- **Вклад:** Deep survival framework на основе RNN для ритейла без контрактов; модель генерирует индивидуальные survival-кривые по паттернам покупок без ручного feature engineering.
- **Подход:** Survival modeling + RNN; не-контрактный ритейл.

### [N4] Mena, G. et al. (2024). *Exploiting Time-Varying RFM Measures for Customer Churn Prediction with Deep Neural Networks*

- **Журнал:** Annals of Operations Research, Vol. 339, No. 1
- **DOI:** [https://doi.org/10.1007/s10479-023-05259-9](https://doi.org/10.1007/s10479-023-05259-9)
- **Ссылка:** [https://link.springer.com/article/10.1007/s10479-023-05259-9](https://link.springer.com/article/10.1007/s10479-023-05259-9)
- **Вклад:** Систематическое сравнение RNN vs. Transformer на временных RFM-признаках; RNN превосходит Transformer при работе с временными рядами RFM на финансовых данных.
- **Датасет:** Панельные данные крупной компании финансовых услуг.
- **Авторы:** G. Mena, K. Coussement, K. de Bock, A. de Caigny, S. Lessmann.

### [N5] Najafi, S., Sepanj, M.H., Jafari, F. (2025). *RadarSeq: A Temporal Vision Framework for User Churn Prediction via Radar Chart Sequences*

- **Ресурс:** arXiv:2506.17325; также Springer (ECML/PKDD 2025 workshop)
- **Ссылка:** [https://arxiv.org/abs/2506.17325](https://arxiv.org/abs/2506.17325)
- **Вклад:** Поведение пользователя кодируется как последовательность радарных диаграмм; CNN-encoder (pretrained) + BiLSTM. Прирост F1 +17.7, Precision +29.4, AUC +16.1 над классическими baseline и ViT.
- **Датасет:** Крупный реальный датасет gig-платформы.

---

### 2.3 Transformer-based и TabNet подходы для табличных данных

### [T1] Roy, J., Singh, S.K., Shaw, L. (2026) — см. [C3] выше.

### [T2] (2023). *New Approach to Telecom Churn Prediction Based on Transformers*

- **Конференция:** 3rd International Conference on Artificial Intelligence and Computer Vision, март 2023
- **Ссылка:** [https://www.researchgate.net/publication/368966218_New_Approach_to_Telecom_Churn_Prediction_Based_on_Transformers](https://www.researchgate.net/publication/368966218_New_Approach_to_Telecom_Churn_Prediction_Based_on_Transformers)
- **Вклад:** Признаки преобразуются в изображения в виде радарных диаграмм (Radar Chart), затем применяется Transformer для классификации; нестандартный гибрид vision + tabular.
- **Датасет:** Телеком-датасет.

### [T3] (2025). *MNeuralTab: Integrating Meta-Modeling and Neural Networks for Customer Churn Prediction in E-Commerce*

- **Журнал:** Discover Applied Sciences (Springer Nature), Vol. 7, No. 6, Article 569
- **DOI:** [https://doi.org/10.1007/s42452-025-07157-0](https://doi.org/10.1007/s42452-025-07157-0)
- **Ссылка:** [https://link.springer.com/article/10.1007/s42452-025-07157-0](https://link.springer.com/article/10.1007/s42452-025-07157-0)
- **Вклад:** MNeuralTab объединяет TabNet с мета-моделированием и Neighborhood Component Analysis (NCA) для отбора признаков; оценён на двух e-commerce датасетах.
- **Датасеты:** Olist Online, REES46 (новый датасет, ранее не использовался для churn prediction).

---

### 2.4 Graph Neural Networks для churn prediction

### [G1] Pal, A., Mittal, J., Sharma, A., Annupriya (2025). *Network-Aware Customer Churn Prediction in Banking Using Graph Machine Learning Techniques*

- **Ресурс:** SSRN Working Paper (опубликован 29 октября 2025)
- **Ссылка:** [https://papers.ssrn.com/sol3/papers.cfm?abstract_id=5713222](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=5713222)
- **Вклад:** GNN + GraphSAGE: клиенты — узлы, финансовые/транзакционные/социальные связи — рёбра. Значительно превосходит традиционные модели по accuracy, recall и AUC на реальных банковских данных.
- **Датасет:** Реальный банковский датасет.

### [G2] Neeraj, M. et al. (2025). *Explainable Multi-Stage Churn Prediction Using Graph Neural Network in Telecom Sector*

- **Дата:** апрель 2025
- **Ссылка:** [https://www.researchgate.net/publication/392259264_Explainable_Multi-Stage_Churn_Prediction_using_Graph_Neural_Network_in_Telecom_Sector](https://www.researchgate.net/publication/392259264_Explainable_Multi-Stage_Churn_Prediction_using_Graph_Neural_Network_in_Telecom_Sector)
- **Вклад:** Многоэтапная GNN-архитектура для телекома с автоматическим вычислением feature attributions для интерпретируемости каждого предсказания.

### [G3] (2025). *Advanced Customer Churn Prediction for a Music Streaming Digital Marketing Service Using Attention Graph-Based Deep Learning Approach*

- **Журнал:** Scientific Reports (Nature), 2025
- **DOI:** [https://doi.org/10.1038/s41598-025-28357-z](https://doi.org/10.1038/s41598-025-28357-z)
- **Ссылка:** [https://www.nature.com/articles/s41598-025-28357-z](https://www.nature.com/articles/s41598-025-28357-z)
- **Вклад:** Hybrid Graph Attention Network (Hybrid GAT + MLP): синтетический граф схожести + weighted loss для дисбаланса классов. Accuracy 95.8%, AUC 0.9626 на KKBox dataset.
- **Датасет:** KKBox Music Streaming Dataset.

### [G4] (2025). *When Subgraphs Outperform Graphs: A Scalable Training Strategy for Churn Prediction on Large Class-Imbalanced Networks*

- **Журнал:** Data Mining and Knowledge Discovery (Springer Nature), 2025
- **DOI:** [https://doi.org/10.1007/s10618-025-01184-6](https://doi.org/10.1007/s10618-025-01184-6)
- **Ссылка:** [https://link.springer.com/article/10.1007/s10618-025-01184-6](https://link.springer.com/article/10.1007/s10618-025-01184-6)
- **Вклад:** Стратегия обучения на подграфах вокруг узлов как независимых обучающих образцов; поддерживает индуктивный вывод в реальном времени и устраняет ограничения синтетических/переписанных рёбер при дисбалансе классов.

### [G5] (2025). *Churn Prediction with GraphSAGE Model Based on the Derived Features Using RFM and Sentiment Analysis*

- **Журнал:** Journal of the Chinese Institute of Engineers (Taylor &amp; Francis), Vol. 48, No. 4
- **DOI:** [https://doi.org/10.1080/02533839.2025.2478185](https://doi.org/10.1080/02533839.2025.2478185)
- **Ссылка:** [https://www.tandfonline.com/doi/full/10.1080/02533839.2025.2478185](https://www.tandfonline.com/doi/full/10.1080/02533839.2025.2478185)
- **Вклад:** GraphSAGE + RFM-признаки + тональный анализ отзывов (AOBSA); accuracy 99.46%, precision 98.61%, recall 99.67%.
- **Датасет:** Brazilian Olist dataset.

---

### 2.5 Интерпретируемость (XAI, SHAP, объяснимость)

### [X1] (2024). *Explaining Customer Churn Prediction in Telecom Industry Using Tabular Machine Learning Models*

- **Журнал:** Machine Learning with Applications (Elsevier/ScienceDirect), 2024
- **DOI:** [https://doi.org/10.1016/S2666-8270(24)00043-4](https://doi.org/10.1016/S2666-8270(24)00043-4)
- **Ссылка:** [https://www.sciencedirect.com/science/article/pii/S2666827024000434](https://www.sciencedirect.com/science/article/pii/S2666827024000434)
- **Вклад:** SHAP beeswarm plots + глобальная и локальная интерпретируемость GBM; ключевые предикторы: Month-to-month контракт, Tenure, Monthly Charges.
- **Датасет:** Kaggle Telco Customer Churn dataset.

### [X2] (2026). *Explainable AI-Driven Customer Churn Prediction: A Multi-Model Ensemble Approach with SHAP-Based Feature Analysis*

- **Журнал:** Frontiers in Artificial Intelligence, 2026
- **DOI/Ссылка:** [https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12929532/](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12929532/)
- **Вклад:** Комплексный фреймворк: feature engineering + SMOTE + 7 моделей (XGBoost, RF, MLP и др.) + SHAP. F1 и AUC до 90% и 99% соответственно.
- **Датасет:** Telco Customer Churn dataset.

### [X3] (2026). *Explainable Churn Prediction in Telecom with Tabular ML Five Model Benchmark and SHAP Analysis*

- **Журнал:** Discover Artificial Intelligence (Springer Nature), 2026
- **DOI:** [https://doi.org/10.1007/s44163-026-00983-0](https://doi.org/10.1007/s44163-026-00983-0)
- **Ссылка:** [https://link.springer.com/article/10.1007/s44163-026-00983-0](https://link.springer.com/article/10.1007/s44163-026-00983-0)
- **Вклад:** Бенчмарк 5 tabular ML моделей на Kaggle Telco с детальным SHAP-анализом для операционных потребностей телеком-операторов.
- **Датасет:** Kaggle Telco Customer Churn.

### [X4] (2024). *Interpretable Machine Learning for Predicting Customer Churn in Retail Banking*

- **Ресурс:** ResearchGate / Academic Paper, 2023–2024
- **Ссылка:** [https://www.researchgate.net/publication/371024543_Interpretable_Machine_Learning_for_Predicting_Customer_Churn_in_Retail_Banking](https://www.researchgate.net/publication/371024543_Interpretable_Machine_Learning_for_Predicting_Customer_Churn_in_Retail_Banking)
- **Вклад:** SHAP + LIME для интерпретации XGBoost-модели в ритейл-банкинге; баланс между точностью и прозрачностью для compliance-команд.
- **Датасет:** Digital banking customer data.

---

### 2.6 Работа с дисбалансом классов (Imbalanced Learning)

### [I1] Fan, X. et al. (2024). *Imbalanced Customer Churn Classification Using a New Multi-Strategy Collaborative Processing Method (IADASYN-FLCatBoost)*

- **Журнал:** Expert Systems with Applications, Vol. 247, Article 123251
- **DOI:** [https://doi.org/10.1016/j.eswa.2024.123251](https://doi.org/10.1016/j.eswa.2024.123251)
- **Ссылка:** [https://www.sciencedirect.com/science/article/abs/pii/S0957417424001167](https://www.sciencedirect.com/science/article/abs/pii/S0957417424001167)
- **Вклад:** IADASYN (улучшенный ADASYN с устранением выбросов через LOF) + Focal Loss внутри CatBoost. Превосходит SMOTE и DBN по общей производительности.
- **Метод:** Data-level (IADASYN) + Algorithm-level (FLCatBoost).

### [I2] Suguna, R. et al. (2025). *Mitigating Class Imbalance in Churn Prediction with Ensemble Methods and SMOTE*

- **Журнал:** Scientific Reports (Nature), Vol. 15, Article 16256
- **DOI:** [https://doi.org/10.1038/s41598-025-01031-0](https://doi.org/10.1038/s41598-025-01031-0)
- **Ссылка:** [https://www.nature.com/articles/s41598-025-01031-0](https://www.nature.com/articles/s41598-025-01031-0)
- **Вклад:** 9 индивидуальных классификаторов + 6 гомогенных ансамблей; SMOTE балансирует датасет; ансамблевые методы значительно улучшают выявление меньшинства.
- **Датасет:** Не специфицирован явно; банковский/телеком.

### [I3] (2024). *Customer Churn Prediction in Imbalanced Datasets with Resampling Methods: A Comparative Study*

- **Журнал:** Expert Systems with Applications, Vol. 246
- **DOI:** [https://doi.org/10.1016/j.eswa.2023.123086](https://doi.org/10.1016/j.eswa.2023.123086)
- **Ссылка:** [https://www.sciencedirect.com/science/article/abs/pii/S0957417423035881](https://www.sciencedirect.com/science/article/abs/pii/S0957417423035881)
- **Вклад:** Сравнительный анализ методов передискретизации; SMOTE-Tomek и SMOTE-ENN имеют ограниченное применение; важность применения только к тренировочной выборке.

---

### 2.7 Uplift Modeling и причинно-следственный вывод (Causal Inference)

### [U1] Verhelst, T., Mercier, D., Shrestha, J., Bontempi, G. (2023). *A Churn Prediction Dataset from the Telecom Sector: A New Benchmark for Uplift Modeling*

- **Конференция:** ECML PKDD 2023, Workshop on Uplift Modeling and Causal ML
- **Издание:** Springer, 2024
- **arXiv:** 2312.07206
- **DOI:** [https://doi.org/10.1007/978-3-031-74640-6_21](https://doi.org/10.1007/978-3-031-74640-6_21)
- **Ссылка:** [https://arxiv.org/abs/2312.07206](https://arxiv.org/abs/2312.07206)
- **Вклад:** Первый публичный датасет для оценки uplift-моделирования на задаче churn; источник — Orange Belgium; сложнее существующих публичных uplift-датасетов. Фокус на Individual Treatment Effect (ITE).
- **Датасет:** Orange Belgium (телеком), публично доступен.

### [U2] (2026). *Evaluating Uplift Modeling Under Structural Biases: Insights into Metric Stability and Model Robustness*

- **Ресурс:** arXiv:2603.20775
- **Ссылка:** [https://arxiv.org/pdf/2603.20775](https://arxiv.org/pdf/2603.20775)
- **Вклад:** Анализ метрической стабильности и устойчивости моделей uplift при структурных смещениях в данных; практические рекомендации по оценке uplift-моделей.

---

### 2.8 Концептуальный сдвиг (Concept Drift) и онлайн-обучение

### [D1] (2025). *Realistic Data Delays and Alternative Inactivity Definitions in Telecom Churn: Investigating Concept Drift Using a Sliding-Window Approach*

- **Журнал:** Applied Sciences (MDPI), 15(3), 1599
- **DOI:** [https://doi.org/10.3390/app15031599](https://doi.org/10.3390/app15031599)
- **Ссылка:** [https://www.mdpi.com/2076-3417/15/3/1599](https://www.mdpi.com/2076-3417/15/3/1599)
- **Вклад:** CatBoost сохраняет accuracy &gt; 0.798 и F1 ≈ 0.704 в условиях реальных задержек данных и потенциального дрейфа концепции; методология скользящего окна для тестирования.
- **Датасет:** Телеком-датасет с реалистичными задержками.
- **Метрики:** Accuracy, F1, AUC-ROC 0.9823.

### [D2] (2024). *One or Two Things We Know about Concept Drift — A Survey on Monitoring in Evolving Environments. Part A: Detecting Concept Drift*

- **Журнал:** Frontiers in Artificial Intelligence, 2024
- **DOI:** [https://doi.org/10.3389/frai.2024.1330257](https://doi.org/10.3389/frai.2024.1330257)
- **Ссылка:** [https://www.frontiersin.org/journals/artificial-intelligence/articles/10.3389/frai.2024.1330257/full](https://www.frontiersin.org/journals/artificial-intelligence/articles/10.3389/frai.2024.1330257/full)
- **Вклад:** Комплексный обзор методов обнаружения дрейфа; важен как теоретическая основа для адаптивных churn-систем.

---

### 2.9 Federated Learning для churn prediction

### [F1] (2025). *Federated Predictive Analytics in Finance: Privacy-Preserving Churn and Fraud Forecasting Across Institutions*

- **Ресурс:** Zenodo, 2025
- **Ссылка:** [https://zenodo.org/records/19239966](https://zenodo.org/records/19239966)
- **Вклад:** FedProx + DP-SGD + secure aggregation для совместного churn и fraud прогнозирования без передачи сырых данных. AUC-ROC улучшение на 1.2–2.4 п.п. относительно одиночного учреждения; демографическое неравенство сокращается на ~48%.
- **Датасет:** Мультиинституциональные банковские данные.

### [F2] (2025). *Secure Privacy Preserving Banking Customer Churn Prediction Using Federated Learning and Fully Homomorphic Encryption*

- **Ресурс:** ResearchGate, 2025
- **Ссылка:** [https://www.researchgate.net/publication/390090647_Secure_Privacy_Preserving_Banking_Customer_Churn_Prediction_Using_Federated_Learning_and_Fully_Homomorphic_Encryption](https://www.researchgate.net/publication/390090647_Secure_Privacy_Preserving_Banking_Customer_Churn_Prediction_Using_Federated_Learning_and_Fully_Homomorphic_Encryption)
- **Вклад:** Комбинирование FedML с полным гомоморфным шифрованием (FHE) для максимальной конфиденциальности в банковском churn prediction.

### [F3] (2025). *Privacy Preserving Customer Churn Prediction Using Deep and Federated Learning*

- **Ресурс:** ResearchGate, 2025
- **Ссылка:** [https://www.researchgate.net/publication/391162597_Privacy_Preserving_Customer_Churn_Prediction_using_Deep_and_Federated_Learning](https://www.researchgate.net/publication/391162597_Privacy_Preserving_Customer_Churn_Prediction_using_Deep_and_Federated_Learning)
- **Вклад:** FedML обеспечивает конфиденциальность за счёт локального обучения и обмена только обновлениями модели; интеграция с DL-архитектурами.

---

### 2.10 LLM-based подходы

### [L1] Chajia, Y., Nfaoui, E. (2024). *Customer Churn Prediction Approach Based on LLM Embeddings and Logistic Regression*

- **Ресурс:** Semantic Scholar / R Discovery, 2024
- **Ссылка:** [https://www.semanticscholar.org/paper/Customer-Churn-Prediction-Approach-Based-on-LLM-and-Chajia-Nfaoui/ef42f5502ebc54c650e179b2b41a8b6f43fdfee1](https://www.semanticscholar.org/paper/Customer-Churn-Prediction-Approach-Based-on-LLM-and-Chajia-Nfaoui/ef42f5502ebc54c650e179b2b41a8b6f43fdfee1)
- **Вклад:** LLM-эмбеддинги (OpenAI, Gemini, BERT, Sentence-Transformers, Sent2vec, Doc2vec) как признаки для логистической регрессии в телекоме; высокая дискриминационная способность между churners и лояльными клиентами.
- **Датасет:** Телеком.

### [L2] (2025). *Large Language Models in Automating Customer Service and Predicting Churn*

- **Ресурс:** ResearchGate, 2025
- **Ссылка:** [https://www.researchgate.net/publication/394843814_Large_Language_Models_in_Automating_Customer_Service_and_Predicting_Churn](https://www.researchgate.net/publication/394843814_Large_Language_Models_in_Automating_Customer_Service_and_Predicting_Churn)
- **Вклад:** LLM для анализа неструктурированных взаимодействий клиентов (транскрипты колл-центра, тикеты поддержки); 10–20% лифт при чистых меченых данных.

### [L3] (2025). *Predicting Player Churn with LLMs: A Comprehensive Evaluation of World Knowledge and Reasoning*

- **Ресурс:** ResearchGate, 2025
- **Ссылка:** [https://www.researchgate.net/publication/397931559_Predicting_Player_Churn_with_LLMs_A_Comprehensive_Evaluation_of_World_Knowledge_and_Reasoning](https://www.researchgate.net/publication/397931559_Predicting_Player_Churn_with_LLMs_A_Comprehensive_Evaluation_of_World_Knowledge_and_Reasoning)
- **Вклад:** Оценка zero-shot и few-shot способности LLM к preidiction churn игроков; анализ границ применимости LLM без дообучения.

---

### 2.11 Multi-Task Learning и Transfer Learning

### [M1] (2025). *Multi-Task Prediction System for Churn Rate and CLV Driven by Pre-Training of Customer Behavior Sequence*

- **Конференция:** ACM RecSys 2023 / опубликован в 2025
- **Ссылка:** [https://www.researchgate.net/publication/397508849_Multi-task_Prediction_System_for_Churn_Rate_and_CLV_Driven_by_Pre-training_of_Customer_Behavior_Sequence](https://www.researchgate.net/publication/397508849_Multi-task_Prediction_System_for_Churn_Rate_and_CLV_Driven_by_Pre-training_of_Customer_Behavior_Sequence)
- **Вклад:** Transformer-энкодер + self-supervised предобучение на поведенческих последовательностях (транзакции, просмотры, взаимодействия с сервисом); CLV улучшение на -17.6±2.1%, compound F1 +6.3±0.9%.
- **Датасет:** E-commerce поведенческие данные.

### [M2] (2025). *e-Profits: A Business-Aligned Evaluation Metric for Profit-Sensitive Customer Churn Prediction*

- **Журнал:** International Journal of Data Science and Analytics (Springer), 2025/2026
- **arXiv:** 2507.08860
- **DOI:** [https://doi.org/10.1007/s41060-026-01044-6](https://doi.org/10.1007/s41060-026-01044-6)
- **Ссылка:** [https://arxiv.org/abs/2507.08860](https://arxiv.org/abs/2507.08860)
- **Вклад:** Новая метрика e-Profits учитывает CLV, retention probability (через Kaplan-Meier) и стоимость интервенции; меняет ранжирование моделей по сравнению с AUC/F1 на двух телеком-датасетах.
- **Датасет:** Два телеком-датасета.

---

## 3. Российские публикации

### [R1] Зеленков Ю.А., Сучкова А.С. (2023). *Прогнозирование оттока клиентов на основе паттернов изменения их поведения*

- **Журнал:** Бизнес-информатика (НИУ ВШЭ), Том 17, № 1, с. 7–17
- **Ссылка:** [https://cyberleninka.ru/article/n/prognozirovanie-ottoka-klientov-na-osnove-patternov-izmeneniya-ih-povedeniya](https://cyberleninka.ru/article/n/prognozirovanie-ottoka-klientov-na-osnove-patternov-izmeneniya-ih-povedeniya)
- **Вклад:** Расширенная RFM-модель с переменными изменения состояния (loyal → sleeping → churn) повышает AUC и геометрическое среднее более чем на 10% в периоды стабильности. Идентифицированы внешние шоки (COVID-19 локдаун), снижающие прогностическую способность.
- **Датасет:** Данные крупной российской розничной сети за 2019–2020 гг. (33 918 клиентов, минимум 5 покупок).
- **Метрики:** AUC, геометрическое среднее.

### [R2] Камалходжаева Н., Шиков А.Н. (2022) — см. [C1] выше.

### [R3] Шайхиева Ж.М. (2023). *Churn Modeling для прогнозирования оттока клиентов в предприятиях*

- **Журнал:** Вестник науки
- **Ссылка:** [https://cyberleninka.ru/article/n/churn-modeling-dlya-prognozirovaniya-ottoka-klientov-v-predpriyatiyah](https://cyberleninka.ru/article/n/churn-modeling-dlya-prognozirovaniya-ottoka-klientov-v-predpriyatiyah)
- **Вклад:** 7-этапная методология churn modeling на малом датасете (523 клиента); XGBoost — лучшая модель, accuracy 81.3%, AUC 0.711.
- **Датасет:** 523 клиента компании с демографическими и транзакционными данными.

### [R4] Любинский М.С. (2025). *Применение машинного обучения для прогнозирования оттока клиентов в CRM-системах*

- **Журнал:** Вестник науки
- **Ссылка:** [https://cyberleninka.ru/article/n/primenenie-mashinnogo-obucheniya-dlya-prognozirovaniya-ottoka-klientov-v-crm-sistemah](https://cyberleninka.ru/article/n/primenenie-mashinnogo-obucheniya-dlya-prognozirovaniya-ottoka-klientov-v-crm-sistemah)
- **Вклад:** Обзор LR, RF, Gradient Boosting + SHAP для CRM; практические рекомендации по интеграции в CRM-системы.

### [R5] Чечнев А.А. (2021). *Прогнозирование оттока клиентов телекоммуникационной компании*

- **Журнал:** StudNet
- **Ссылка:** [https://cyberleninka.ru/article/n/prognozirovanie-ottoka-klientov-telekommunikatsionnoy-kompanii](https://cyberleninka.ru/article/n/prognozirovanie-ottoka-klientov-telekommunikatsionnoy-kompanii)
- **Вклад:** Random Forest (AUC 0.98) превосходит SVM (0.96), KNN (0.92), DT (0.91), LR (0.81). Ключевые предикторы: международный план, дневная стоимость звонков, обращения в поддержку.
- **Датасет:** Телеком-данные США (планы, паттерны звонков, голосовая почта).

### [R6] ВКР НИУ ВШЭ (2024). *Прогноз оттока клиентов* (Data Fusion 2024, ВТБ)

- **Учреждение:** НИУ ВШЭ
- **Ссылка:** [https://www.hse.ru/edu/vkr/929592124](https://www.hse.ru/edu/vkr/929592124)
- **Вклад:** ML-алгоритм для прогнозирования оттока клиентов банка ВТБ на транзакционных данных за 6 месяцев; анализ выживаемости + ML-методы. Конкурс Data Fusion 2024.
- **Датасет:** Транзакционные данные ВТБ.

### [R7] ВКР НИУ ВШЭ (2024). *Разработка системы прогнозирования оттока клиентов на основе анализа цифрового следа в CRM*

- **Учреждение:** НИУ ВШЭ
- **Ссылка:** [https://www.hse.ru/edu/vkr/1160302736](https://www.hse.ru/edu/vkr/1160302736)
- **Вклад:** Система прогнозирования оттока клиентов маркетплейса на основе цифрового следа в CRM с ML; практический фреймворк интеграции в CRM.

### [R8] Кузнецов А.О. (2024). *Прогнозирование оттока клиентов в банках с помощью...*

- **Учреждение:** УрФУ (Уральский Федеральный Университет)
- **Ссылка:** [https://elar.urfu.ru/bitstream/10995/140343/1/m_th_a.o.kuznetsov_2024.pdf](https://elar.urfu.ru/bitstream/10995/140343/1/m_th_a.o.kuznetsov_2024.pdf)
- **Вклад:** Магистерская диссертация: анализ выживаемости + ML для банковского churn. Датасеты транзакционных данных российских банков.

### [R9] ВКР НИУ ВШЭ (2022). *Прогнозирование оттока клиентов для управления взаимоотношениями с клиентами в банковской сфере*

- **Учреждение:** НИУ ВШЭ
- **Ссылка:** [https://www.hse.ru/edu/vkr/206740229](https://www.hse.ru/edu/vkr/206740229)
- **Вклад:** Классификационные модели для банковского CRM; сравнение подходов для задачи удержания клиентов.

---

## 4. Идентифицированные Research Gaps

На основе анализа 37 источников за 2022–2026 гг. выделяются следующие исследовательские пробелы:

### Gap 1. Отсутствие унифицированных бенчмарков и воспроизводимости

Большинство работ тестируют модели на разных датасетах (разные телеком-операторы, разные банки), что делает прямое сравнение невозможным. Kaggle Telco используется часто, но он устаревший и слишком простой. Появление нового uplift-датасета [U1] — шаг вперёд, но для graph-based и LLM-подходов унифицированных бенчмарков нет.

### Gap 2. Концептуальный сдвиг (Concept Drift) изучен слабо

Клиентское поведение нестационарно: кризисы, сезонность, смена тарифных планов. Исследований адаптивного онлайн-обучения для churn prediction критически мало [D1, D2]. Большинство статей обучают модель один раз на историческом срезе. Систематических методов переобучения, обнаружения дрейфа и адаптации к нему в контексте churn — почти нет.

### Gap 3. Объяснимость + каузальность: разрыв между XAI и Uplift

XAI-исследования [X1–X4] объясняют, *кто* уйдёт, но не *почему* и что с этим делать. Uplift-модели [U1, U2] ищут, *кому поможет* интервенция, но слабо интегрированы с объяснениями. Нет работ, объединяющих SHAP/counterfactual explanations с uplift-оценкой и business-aligned метриками (типа e-Profits [M2]).

### Gap 4. Graph Neural Networks для churn: недостаточно реальных датасетов

GNN-подходы [G1–G5] показывают перспективные результаты, но почти всегда на синтетических или проприетарных датасетах. Нет публичных крупных датасетов с реальными клиентскими социальными/транзакционными графами для воспроизводимого сравнения.

### Gap 5. LLM и неструктурированные данные

Применение LLM для churn [L1–L3] находится на ранней стадии: нет системных сравнений LLM-эмбеддингов с SOTA-табличными методами, нет исследований эффективности prompt engineering vs. fine-tuning для churn-задачи, нет работ о галлюцинациях и их влиянии на надёжность предсказаний.

### Gap 6. Российские данные и российский контекст

Русскоязычные работы [R1–R9] преимущественно применяют западные методы на российских данных без адаптации к специфике: сезонность российского рынка, особенности банковского поведения (доминирование карточных транзакций, кешбэк-программы), эффекты санкционных шоков как тип concept drift.

---

## 5. Рекомендации: перспективные направления развития

### Направление 1 — Адаптивное churn prediction с детекцией concept drift

**Суть:** Разработать алгоритм с встроенной детекцией drift (ADWIN, Page-Hinkley или на основе статистических тестов) и механизмом инкрементного переобучения. Расширить подход [D1] (скользящее окно + CatBoost) методами мягкого переобучения (forgetting factor, ensemble из версий моделей).
**Научная новизна:** Алгоритм, явно оптимизированный под нестационарное клиентское поведение с управляемой вычислительной сложностью.
**Датасеты:** Orange Belgium uplift [U1], Kaggle Telco с временными метками, UCI KDD telecom.

### Направление 2 — Гибрид графовой нейронной сети и tabular DL с объяснимостью

**Суть:** Объединить GNN (GraphSAGE или GAT) для реляционных клиентских признаков с FT-Transformer для табличных; добавить SHAP/GNNExplainer для двухуровневой интерпретируемости (узловые + рёберные атрибуции). Расширить [G1, G5, C3].
**Научная новизна:** Алгоритм, совместно моделирующий индивидуальные признаки клиента и его социальное/транзакционное окружение с объяснимыми предсказаниями.
**Датасеты:** Banking graph datasets, KKBox, Olist.

### Направление 3 — Uplift-ориентированный churn pipeline с causally-aware метриками

**Суть:** Интегрировать S-learner/X-learner (causal forest) с предобученным churn-классификатором; использовать e-Profits [M2] вместо AUC/F1 как целевую метрику. Разработать фреймворк оценки, одновременно измеряющий предсказательную точность и ожидаемую прибыль от удержания.
**Научная новизна:** Методология, замыкающая петлю от прогноза оттока до ROI маркетинговой кампании.
**Датасеты:** Orange Belgium uplift [U1], Hillstrom email marketing dataset.

### Направление 4 — Self-supervised предобучение на табличных клиентских данных

**Суть:** Применить SCARF (Self-supervised Contrastive learning via Random Feature corruption) или MNeuralTab-style meta-modeling [T3] для предобучения на неразмеченных клиентских данных; файнтюнинг на малой размеченной выборке. Актуально для российского рынка, где размеченных данных об оттоке мало.
**Научная новизна:** Уменьшение потребности в разметке за счёт самообучения; анализ transfer learning между отраслями (телеком → банк).
**Датасеты:** UCI, Kaggle Telco, Bank churn + unlabeled historical data.

### Направление 5 — Profit-sensitive multi-task learning: одновременное предсказание churn + CLV

**Суть:** Расширить [M1] (multi-task churn + CLV): обучить единую Transformer-модель одновременно предсказывать вероятность оттока и Customer Lifetime Value с joint loss, учитывающим e-Profits [M2]. Клиент с высоким CLV и умеренным churn-риском приоритетнее, чем клиент с высоким churn-риском и низким CLV.
**Научная новизна:** Бизнес-ориентированный алгоритм, оптимизирующий реальную прибыль от удержания, а не суррогатные метрики.
**Датасеты:** E-commerce sequential data, банковские транзакционные данные.

---

## Список источников (краткий)


| #   | Авторы / Год                | Тип         | Ключевой вклад                                    |
| --- | --------------------------- | ----------- | ------------------------------------------------- |
| S1  | Imani et al., 2025          | Survey      | 240 статей 2020–2024, тренды ML/DL в churn        |
| S2  | Yılmaz et al., 2025         | Survey      | Churn в телеком/банкинге/гейминге, gap анализ     |
| C1  | Камалходжаева, Шиков, 2022  | Empirical   | 11 алгоритмов, RF/GB/XGB лучшие после SMOTE       |
| C2  | Alqahtani et al., 2025      | Benchmark   | LightGBM/CatBoost/XGBoost в банкинге              |
| C3  | Roy et al., 2026            | DL+Tabular  | FT-Transformer + XGBoost stacking, F1 62.10%      |
| C4  | Gkonis &amp; Tsakalos, 2025 | DL          | APTx activation + imbalanced DNN для банков       |
| C5  | MDPI Info, 2025             | Benchmark   | Ensemble DL 95–98% на 3 датасетах                 |
| N1  | Hussain et al., 2023        | DL          | BiLSTM+CNN, accuracy 81%                          |
| N2  | Liu et al., 2024            | DL          | CCP-Net (Attention+BiLSTM+CNN), precision ~92–95% |
| N3  | Equihua et al., 2023        | DL+Survival | Deep survival + RNN для ритейла без контрактов    |
| N4  | Mena et al., 2024           | DL          | RNN &gt; Transformer на временных RFM             |
| N5  | Najafi et al., 2025         | CV+DL       | RadarSeq: radar charts + CNN + BiLSTM             |
| T2  | — 2023                      | Transformer | Telecom churn via radar chart + transformer       |
| T3  | — 2025                      | TabNet      | MNeuralTab для e-commerce (Olist, REES46)         |
| G1  | Pal et al., 2025            | GNN         | GraphSAGE для банковского churn                   |
| G2  | Neeraj et al., 2025         | GNN+XAI     | Multi-stage GNN + explainability в телекоме       |
| G3  | — 2025                      | Graph+Att   | Hybrid GAT + MLP, AUC 0.9626 на KKBox             |
| G4  | — 2025                      | GNN         | Subgraph training для class-imbalanced сетей      |
| G5  | — 2025                      | GNN         | GraphSAGE + RFM + sentiment, accuracy 99.46%      |
| X1  | — 2024                      | XAI         | SHAP для tabular ML в телекоме                    |
| X2  | — 2026                      | XAI         | 7 моделей + SHAP, AUC до 99%                      |
| X3  | — 2026                      | XAI         | 5 model benchmark + SHAP (Springer)               |
| X4  | — 2023                      | XAI         | SHAP+LIME для retail banking                      |
| I1  | Fan et al., 2024            | Imbalanced  | IADASYN + FLCatBoost &gt; SMOTE+DBN               |
| I2  | Suguna et al., 2025         | Imbalanced  | 9+6 ансамблей + SMOTE (Scientific Reports)        |
| I3  | — 2024                      | Imbalanced  | Сравнение resampling методов (Expert Sys. App.)   |
| U1  | Verhelst et al., 2023       | Uplift      | Первый публичный uplift-датасет (Orange Belgium)  |
| U2  | — 2026                      | Uplift      | Метрическая стабильность uplift при bias          |
| D1  | — 2025                      | Drift       | CatBoost + sliding window против concept drift    |
| D2  | — 2024                      | Drift       | Survey обнаружения concept drift                  |
| F1  | — 2025                      | FL          | FedProx+DP-SGD, AUC +1.2–2.4 п.п.                 |
| F2  | — 2025                      | FL          | Federated + гомоморфное шифрование                |
| F3  | — 2025                      | FL          | FedML + DL для конфиденциального churn            |
| L1  | Chajia &amp; Nfaoui, 2024   | LLM         | LLM embeddings + LR для telecom churn             |
| L2  | — 2025                      | LLM         | LLM + транскрипты колл-центра, +10–20% лифт       |
| L3  | — 2025                      | LLM         | LLM zero-shot для churn игроков                   |
| M1  | — 2025                      | MTL         | Multi-task churn+CLV + seq pretraining            |
| M2  | — 2025                      | Metric      | e-Profits: business-aligned evaluation metric     |
| R1  | Зеленков, Сучкова, 2023     | RU          | RFM + паттерны перехода, +10% AUC                 |
| R2  | Камалходжаева, 2022         | RU          | Телеком, 11 алгоритмов                            |
| R3  | Шайхиева, 2023              | RU          | 7-этапный churn modeling                          |
| R4  | Любинский, 2025             | RU          | ML+SHAP для CRM                                   |
| R5  | Чечнев, 2021                | RU          | RF (AUC 0.98) в телекоме                          |
| R6  | ВКР ВШЭ, 2024               | RU          | Data Fusion ВТБ, выживаемость+ML                  |
| R7  | ВКР ВШЭ, 2024               | RU          | CRM digital footprint + ML                        |
| R8  | Кузнецов, 2024              | RU          | Магистерская диссертация, банковский churn        |
| R9  | ВКР ВШЭ, 2022               | RU          | Банковский CRM churn                              |


