# Практическая работа — Прогнозирование стоимости жилья (California Housing)

Курс «Основы искусственного интеллекта и машинного обучения». Задача 4 из четырёх
предложенных (регрессия). Полный пайплайн — в `practical_work.ipynb`.

## Важное техническое примечание

Работа выполнялась в изолированной среде **без доступа в интернет**. Из-за этого:

| Что требовалось | Чем заменено | Как вернуть оригинал |
|---|---|---|
| `fetch_california_housing()` (скачивание с figshare) | Синтетический датасет той же структуры и с реалистичными статистическими зависимостями (см. `make_california_like()` в ноутбуке) | Заменить функцию генерации на `fetch_california_housing(as_frame=True).frame` — остальной код не меняется |
| XGBoost / LightGBM / CatBoost | `GradientBoostingRegressor` из sklearn (идейно идентичный градиентный бустинг) | `pip install xgboost` и заменить конструктор модели |
| TensorFlow/Keras (CNN/полносвязная сеть) | `MLPRegressor` из sklearn с L2-регуляризацией и early stopping | `pip install tensorflow`, собрать `Sequential` с `Dense/BatchNormalization/Dropout` |
| SHAP | `permutation_importance` + `PartialDependenceDisplay` (модель-агностичные аналоги) | `pip install shap`, использовать `TreeExplainer` |
| LLM API (OpenAI/Ollama) | Шаблонный (rule-based) генератор текстовых описаний районов + SMOTE-подобная аугментация редкого ценового диапазона | Подставить реальный вызов `client.chat.completions.create(...)` |

Вся логика этапов (EDA → Feature Engineering → модели → кластеризация → нейросеть →
генеративный блок → интерпретация → MLOps) выполнена полностью и по-настоящему —
заменены только источники внешних данных/API, к которым нет сетевого доступа.

## Итоговые метрики (на отложенном тесте, GradientBoostingRegressor после тюнинга)

Точные числа — в ноутбуке (Этап 7), т.к. зависят от случайного seed синтетических данных,
но порядок величин: RMSE ≈ 20–25 тыс. $, R² ≈ 0.85–0.9 на синтетическом датасете.

## Структура репозитория

```
.
├── practical_work.ipynb   # весь пайплайн, все 8 этапов, выполнен и с графиками
├── predict.py              # CLI-скрипт для предсказания на новых объектах
├── model/
│   ├── best_model.pkl       # обученная финальная модель (GradientBoostingRegressor)
│   ├── scaler.pkl            # StandardScaler, обученный на train
│   └── meta.pkl               # список признаков и порядок колонок
├── requirements.txt
├── Dockerfile
└── README.md                 # этот файл
```

## Запуск локально

```bash
pip install -r requirements.txt
python predict.py --median_income 5.2 --housing_median_age 25 --avg_rooms 6.1 \
  --avg_bedrooms 1.1 --population 900 --households 320 --avg_occupancy 2.8 \
  --latitude 34.05 --longitude -118.24 --total_bedrooms 350
# -> Прогнозируемая медианная стоимость дома: $211,416

# batch-режим:
python predict.py --csv new_objects.csv --out predictions.csv
```

## Запуск через Docker

```bash
docker build -t housing-predictor .
docker run --rm housing-predictor --median_income 5.2 --housing_median_age 25 \
  --avg_rooms 6.1 --avg_bedrooms 1.1 --population 900 --households 320 \
  --avg_occupancy 2.8 --latitude 34.05 --longitude -118.24 --total_bedrooms 350
```

## Краткое содержание по этапам

- **Этап 0 (EDA):** гистограммы, boxplot по выбросам, корреляционная матрица; 3 гипотезы,
  главная — доминирующая роль `median_income`.
- **Этап 1 (Feature Engineering):** импутация медианой, обрезка выбросов по IQR,
  3 новых признака (`rooms_per_household`, `bedrooms_per_room`, `population_per_household`),
  one-hot для категории близости к городу, StandardScaler, сплит 60/20/20.
- **Этап 2 (модели):** LinearRegression, DecisionTree, RandomForest, GradientBoosting;
  5-fold CV, сводная таблица метрик, GridSearchCV по 3 гиперпараметрам для лучшей модели.
- **Этап 3 (кластеризация):** KMeans + метод локтя/silhouette, визуализация через PCA,
  профили и бизнес-применение сегментов.
- **Этап 4 (нейросеть):** MLP с L2-регуляризацией и early stopping, кривая обучения,
  сравнение с лучшей классической моделью.
- **Этап 5 (генеративный блок):** шаблонная генерация текстовых описаний районов +
  синтетическая аугментация редкого ценового диапазона.
- **Этап 6 (интерпретация):** permutation importance, partial dependence, обсуждение
  ограничений модели и этических рисков (потенциальная сегрегация через координаты).
- **Этап 7 (MLOps):** дообучение на train+val, финальные метрики на тесте, сохранение
  модели/скейлера, `predict.py`, `Dockerfile`.
