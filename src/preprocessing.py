from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

RANDOM_STATE = 42

RAW_DATA_PATH = Path("data/raw/social_media_dataset.csv")
PROCESSED_DATA_DIR = Path("data/processed")
REPORTS_DIR = Path("reports")

TARGET_COLUMNS = ["likes", "shares", "comments_count"]

COLUMNS_TO_DROP = [
    "id",
    "content_id",
    "creator_id",
    "creator_name",
    "content_url",
    "views",
    "comments_text",
    "sponsor_name",
]


def load_data(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Файл {path} не найден. "
        )

    data = pd.read_csv(path)
    return data


def print_short_report(data: pd.DataFrame, title: str) -> None:
    print(title)
    print(f"Размер: {data.shape[0]} строк, {data.shape[1]} колонок")
    print(f"Полных дублей: {data.duplicated().sum()}")
    print("\nКолонки с пропусками:")

    missing_values = data.isna().sum().sort_values(ascending=False)
    missing_values = missing_values[missing_values > 0]

    if missing_values.empty:
        print("Пропусков нет")
    else:
        print(missing_values)


def check_targets(data: pd.DataFrame) -> pd.DataFrame:
    data = data.copy()

    missing_targets = [col for col in TARGET_COLUMNS if col not in data.columns]
    if missing_targets:
        raise ValueError(f"Нет нужных таргетов: {missing_targets}")

    for column in TARGET_COLUMNS:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    rows_before = len(data)
    data = data.dropna(subset=TARGET_COLUMNS)
    rows_after = len(data)

    print(f"Удалено строк с пропусками: {rows_before - rows_after}")
    return data


def basic_cleaning(data: pd.DataFrame) -> pd.DataFrame:
    data = data.copy()

    data = check_targets(data)

    rows_before = len(data)
    data = data.drop_duplicates()
    rows_after = len(data)
    print(f"Удалено дублей: {rows_before - rows_after}")

    existing_columns_to_drop = [col for col in COLUMNS_TO_DROP if col in data.columns]
    data = data.drop(columns=existing_columns_to_drop)

    feature_columns = [col for col in data.columns if col not in TARGET_COLUMNS]

    for column in feature_columns:
        if pd.api.types.is_numeric_dtype(data[column]):
            median_value = data[column].median()
            data[column] = data[column].fillna(median_value)
        else:
            data[column] = data[column].fillna("unknown")

    return data


def split_data(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:

    data = data.copy()

    data = data.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)

    train_end = int(len(data) * 0.70)
    val_end = int(len(data) * 0.85)

    train_data = data.iloc[:train_end].reset_index(drop=True)
    val_data = data.iloc[train_end:val_end].reset_index(drop=True)
    test_data = data.iloc[val_end:].reset_index(drop=True)

    print("\nРазмеры выборок:")
    print(f"train: {train_data.shape}")
    print(f"val:   {val_data.shape}")
    print(f"test:  {test_data.shape}")

    return train_data, val_data, test_data


def save_outputs(
    train_data: pd.DataFrame,
    val_data: pd.DataFrame,
    test_data: pd.DataFrame,
) -> None:
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    train_data.to_csv(PROCESSED_DATA_DIR / "train_cp1.csv", index=False)
    val_data.to_csv(PROCESSED_DATA_DIR / "val_cp1.csv", index=False)
    test_data.to_csv(PROCESSED_DATA_DIR / "test_cp1.csv", index=False)

    feature_columns = [col for col in train_data.columns if col not in TARGET_COLUMNS]

    with open(PROCESSED_DATA_DIR / "feature_columns.txt", "w", encoding="utf-8") as file:
        file.write("\n".join(feature_columns))

    with open(PROCESSED_DATA_DIR / "target_columns.txt", "w", encoding="utf-8") as file:
        file.write("\n".join(TARGET_COLUMNS))


def main():
    data = load_data(RAW_DATA_PATH)

    print_short_report(data, "Исходный датасет")

    clean_data = basic_cleaning(data)

    print_short_report(clean_data, "Датасет после базовой очистки")

    train_data, val_data, test_data = split_data(clean_data)
    save_outputs(train_data, val_data, test_data)


if __name__ == "__main__":
    main()