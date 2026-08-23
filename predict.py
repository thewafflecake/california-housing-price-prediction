#!/usr/bin/env python3
"""
Скрипт для предсказания медианной стоимости дома (California Housing).

Использование:
    python predict.py --median_income 5.2 --housing_median_age 25 --avg_rooms 6.1 \
        --avg_bedrooms 1.1 --population 900 --households 320 --avg_occupancy 2.8 \
        --latitude 34.05 --longitude -118.24 --total_bedrooms 350

Либо batch-режим по CSV:
    python predict.py --csv new_objects.csv --out predictions.csv

Модель и препроцессинг ожидаются в ./model/ (best_model.pkl, scaler.pkl, meta.pkl),
рядом со скриптом.
"""
import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

MODEL_DIR = Path(__file__).parent / "model"

RAW_FIELDS = [
    "median_income", "housing_median_age", "avg_rooms", "avg_bedrooms",
    "population", "households", "avg_occupancy", "latitude", "longitude",
    "total_bedrooms",
]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["rooms_per_household"] = df["avg_rooms"] / df["households"].clip(lower=1)
    df["bedrooms_per_room"] = df["total_bedrooms"] / (df["households"] * df["avg_rooms"]).clip(lower=1)
    df["population_per_household"] = df["population"] / df["households"].clip(lower=1)

    hubs = np.array([[37.77, -122.42], [34.05, -118.24], [32.72, -117.16]])
    dist = np.min(
        [np.sqrt((df["latitude"] - h[0]) ** 2 + (df["longitude"] - h[1]) ** 2) for h in hubs],
        axis=0,
    )
    proximity = pd.cut(dist, bins=[-0.01, 0.5, 1.5, 3.0, 100],
                        labels=["near_city", "suburban", "rural", "far_inland"])
    dummies = pd.get_dummies(proximity, prefix="proximity")
    for col in ["proximity_suburban", "proximity_rural", "proximity_far_inland"]:
        if col not in dummies.columns:
            dummies[col] = False
    df = pd.concat([df, dummies[["proximity_suburban", "proximity_rural", "proximity_far_inland"]]], axis=1)
    return df


def load_artifacts():
    model = joblib.load(MODEL_DIR / "best_model.pkl")
    scaler = joblib.load(MODEL_DIR / "scaler.pkl")
    meta = joblib.load(MODEL_DIR / "meta.pkl")
    return model, scaler, meta


def predict(df_raw: pd.DataFrame) -> np.ndarray:
    model, scaler, meta = load_artifacts()
    df_fe = engineer_features(df_raw)
    df_fe = df_fe.reindex(columns=meta["feature_cols"], fill_value=False)
    df_fe[meta["numeric_to_scale"]] = scaler.transform(df_fe[meta["numeric_to_scale"]])
    return model.predict(df_fe)


def main():
    parser = argparse.ArgumentParser(description="Предсказание median_house_value")
    parser.add_argument("--csv", type=str, help="Путь к CSV с колонками: " + ", ".join(RAW_FIELDS))
    parser.add_argument("--out", type=str, default="predictions.csv", help="Куда сохранить результат при --csv")
    for f in RAW_FIELDS:
        parser.add_argument(f"--{f}", type=float)
    args = parser.parse_args()

    if args.csv:
        df = pd.read_csv(args.csv)
        missing = [c for c in RAW_FIELDS if c not in df.columns]
        if missing:
            sys.exit(f"В CSV не хватает колонок: {missing}")
        preds = predict(df)
        df["predicted_median_house_value"] = preds
        df.to_csv(args.out, index=False)
        print(f"Сохранено {len(df)} предсказаний в {args.out}")
    else:
        values = {f: getattr(args, f) for f in RAW_FIELDS}
        if any(v is None for v in values.values()):
            missing = [k for k, v in values.items() if v is None]
            sys.exit(f"Укажите все параметры объекта или используйте --csv. Не хватает: {missing}")
        df = pd.DataFrame([values])
        pred = predict(df)[0]
        print(f"Прогнозируемая медианная стоимость дома: ${pred:,.0f}")


if __name__ == "__main__":
    main()
