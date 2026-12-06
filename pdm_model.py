"""Training and prediction helpers for the AI4I demo."""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

TYPE_CODES = {"L": 0, "M": 1, "H": 2}
NUMERIC_FEATURES = [
    "Air temperature [K]", "Process temperature [K]", "Rotational speed [rpm]",
    "Torque [Nm]", "Tool wear [min]",
]
FEATURES = ["Type", *NUMERIC_FEATURES]
TARGET = "Machine failure"


def prepare_features(data):
    """Select and validate the inputs available before a failure."""
    missing = [column for column in FEATURES if column not in data]
    if missing:
        raise ValueError("Нет обязательных столбцов: " + ", ".join(missing))
    features = data.loc[:, FEATURES].copy()
    features["Type"] = features["Type"].map(TYPE_CODES)
    if features["Type"].isna().any():
        raise ValueError("В столбце Type допустимы только L, M и H.")
    for column in NUMERIC_FEATURES:
        values = pd.to_numeric(features[column], errors="coerce").astype(float)
        if not np.isfinite(values.to_numpy()).all():
            raise ValueError(f"В столбце {column} нужны конечные числа без пропусков.")
        features[column] = values
    return features


def train_and_split(data):
    """Train on 80% of the rows and keep the remaining 20% for evaluation."""
    if TARGET not in data:
        raise ValueError(f"Нет обязательного столбца: {TARGET}.")
    features = prepare_features(data)
    labels = pd.to_numeric(data[TARGET], errors="coerce")
    if not labels.isin([0, 1]).all():
        raise ValueError("В столбце Machine failure допустимы только 0 и 1.")
    counts = labels.value_counts()
    split_error = "Недостаточно примеров каждого класса для разделения 80/20. Добавьте строки с отказами и без отказов."
    if len(counts) != 2 or counts.min() < 2:
        raise ValueError(split_error)
    try:
        x_train, x_test, y_train, y_test = train_test_split(
            features, labels.astype(int), test_size=0.2, random_state=42, stratify=labels
        )
    except ValueError as exc:
        raise ValueError(split_error) from exc
    if y_train.nunique() != 2 or y_test.nunique() != 2:
        raise ValueError(split_error)

    # A decision-tree ensemble does not need feature scaling.
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(x_train, y_train)
    return model, x_test, y_test
