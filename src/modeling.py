from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

PROCESSED_DATA_DIR = Path("data/processed")
REPORTS_DIR = Path("reports")
MODELS_DIR = Path("models")

TARGET_COLUMNS = ["likes", "shares", "comments_count"]


def load_processed_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Загружаем train, validation и test после preprocessing."""
    train_path = PROCESSED_DATA_DIR / "train_cp1.csv"
    val_path = PROCESSED_DATA_DIR / "val_cp1.csv"
    test_path = PROCESSED_DATA_DIR / "test_cp1.csv"

    for path in [train_path, val_path, test_path]:
        if not path.exists():
            raise FileNotFoundError(
                f"Файл {path} не найден. "
                "Сначала запусти src/01_preprocessing_cp1.py."
            )

    train_data = pd.read_csv(train_path)
    val_data = pd.read_csv(val_path)
    test_data = pd.read_csv(test_path)

    return train_data, val_data, test_data


def split_features_and_target(
    data: pd.DataFrame,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Разделяем данные на X и y.

    Для DummyRegressor признаки не важны, потому что он их не использует.
    Но sklearn всё равно ждёт X, поэтому создаём один простой dummy-признак.
    """
    y = data[TARGET_COLUMNS]
    x_dummy = np.zeros((len(data), 1))
    return x_dummy, y


def calculate_metrics(
    y_true: pd.DataFrame,
    y_pred: np.ndarray,
    split_name: str,
) -> list[dict[str, float | str]]:
    """Считаем метрики отдельно для каждого таргета."""
    results = []

    for index, target in enumerate(TARGET_COLUMNS):
        mae = mean_absolute_error(y_true[target], y_pred[:, index])
        rmse = np.sqrt(mean_squared_error(y_true[target], y_pred[:, index]))
        r2 = r2_score(y_true[target], y_pred[:, index])

        results.append(
            {
                "model": "dummy_mean_baseline",
                "split": split_name,
                "target": target,
                "mae": mae,
                "rmse": rmse,
                "r2": r2,
            }
        )

    mean_mae = np.mean([row["mae"] for row in results])
    mean_rmse = np.mean([row["rmse"] for row in results])
    mean_r2 = np.mean([row["r2"] for row in results])

    results.append(
        {
            "model": "dummy_mean_baseline",
            "split": split_name,
            "target": "mean_by_targets",
            "mae": mean_mae,
            "rmse": mean_rmse,
            "r2": mean_r2,
        }
    )

    return results


def train_baseline(
    x_train: np.ndarray,
    y_train: pd.DataFrame,
) -> DummyRegressor:
    """Обучаем самую простую baseline-модель."""
    model = DummyRegressor(strategy="mean")
    model.fit(x_train, y_train)
    return model


def save_results(
    model: DummyRegressor,
    results: list[dict[str, float | str]],
) -> None:
    """Сохраняем таблицу метрик и модель."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    results_df = pd.DataFrame(results)
    results_path = REPORTS_DIR / "cp1_baseline_results.csv"
    model_path = MODELS_DIR / "cp1_dummy_baseline.joblib"

    results_df.to_csv(results_path, index=False)
    joblib.dump(model, model_path)

    print("\nРезультаты модели:")
    print(results_df)


def main() -> None:
    train_data, val_data, test_data = load_processed_data()

    x_train, y_train = split_features_and_target(train_data)
    x_val, y_val = split_features_and_target(val_data)
    x_test, y_test = split_features_and_target(test_data)

    model = train_baseline(x_train, y_train)

    val_predictions = model.predict(x_val)
    test_predictions = model.predict(x_test)

    results = []
    results.extend(calculate_metrics(y_val, val_predictions, "validation"))
    results.extend(calculate_metrics(y_test, test_predictions, "test"))

    save_results(model, results)


if __name__ == "__main__":
    main()