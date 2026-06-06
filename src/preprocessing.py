from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

RANDOM_STATE = 42

RAW_DATA_PATH = Path("data/raw/social_media_dataset.csv")
PROCESSED_DATA_DIR = Path("data/processed")
REPORTS_DIR = Path("reports")
FIGURES_DIR = REPORTS_DIR / "figures"

TARGET_COLUMNS = ["likes", "shares", "comments_count"]
DATE_COLUMN = "post_date"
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


def make_outlier_report(data: pd.DataFrame) -> pd.DataFrame:
    rows = []
    numeric_columns = data.select_dtypes(include=["number"]).columns.tolist()

    for column in numeric_columns:
        q1 = data[column].quantile(0.25)
        q3 = data[column].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        outlier_count = int(((data[column] < lower) | (data[column] > upper)).sum())
        rows.append(
            {
                "column": column,
                "q1": q1,
                "q3": q3,
                "iqr": iqr,
                "lower_bound": lower,
                "upper_bound": upper,
                "outlier_count": outlier_count,
                "outlier_share": outlier_count / len(data),
            }
        )

    report = pd.DataFrame(rows).sort_values("outlier_share", ascending=False)
    return report


def make_missing_report(data: pd.DataFrame) -> pd.DataFrame:
    report = pd.DataFrame(
        {
            "column": data.columns,
            "missing_count": data.isna().sum().values,
            "missing_share": data.isna().mean().values,
            "dtype": [str(data[column].dtype) for column in data.columns],
        }
    )
    return report.sort_values("missing_share", ascending=False)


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


def save_visualizations(data: pd.DataFrame) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    for column in TARGET_COLUMNS:
        plt.figure(figsize=(7, 4))
        plt.hist(data[column], bins=35)
        plt.title(f"Распределение таргета: {column}")
        plt.xlabel(column)
        plt.ylabel("count")
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / f"target_distribution_{column}.png", dpi=160)
        plt.close()

    daily_targets = data[[DATE_COLUMN, *TARGET_COLUMNS]].copy()
    daily_targets[DATE_COLUMN] = pd.to_datetime(
        daily_targets[DATE_COLUMN],
        errors="coerce",
    ).dt.date

    daily_targets = daily_targets.dropna(subset=[DATE_COLUMN])
    daily_targets = daily_targets.groupby(DATE_COLUMN, as_index=False)[TARGET_COLUMNS].mean()

    plt.figure(figsize=(9, 4))
    for column in TARGET_COLUMNS:
        current_plot_data = daily_targets[[DATE_COLUMN, column]].dropna()
        plt.plot(
            current_plot_data[DATE_COLUMN].to_numpy(),
            current_plot_data[column].to_numpy(),
            label=column,
        )

    plt.title("Средняя вовлеченность по дням")
    plt.xlabel("date")
    plt.ylabel("mean target")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "targets_over_time.png", dpi=160)
    plt.close()

    numeric_columns = data.select_dtypes(include=["number"]).columns.tolist()
    corr = data[numeric_columns].corr(numeric_only=True)
    plt.figure(figsize=(8, 6))
    image = plt.imshow(corr, aspect="auto")
    plt.colorbar(image, fraction=0.046, pad=0.04)
    plt.xticks(range(len(corr.columns)), corr.columns, rotation=90)
    plt.yticks(range(len(corr.index)), corr.index)
    plt.title("Корреляция числовых признаков и таргетов")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "numeric_correlations.png", dpi=160)
    plt.close()


def save_outputs(
    train_data: pd.DataFrame,
    val_data: pd.DataFrame,
    test_data: pd.DataFrame,
    clean_data: pd.DataFrame,
) -> None:
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    train_data.to_csv(PROCESSED_DATA_DIR / "train.csv", index=False)
    val_data.to_csv(PROCESSED_DATA_DIR / "val.csv", index=False)
    test_data.to_csv(PROCESSED_DATA_DIR / "test.csv", index=False)

    feature_columns = [col for col in train_data.columns if col not in TARGET_COLUMNS]

    with open(PROCESSED_DATA_DIR / "feature_columns.txt", "w", encoding="utf-8") as file:
        file.write("\n".join(feature_columns))

    with open(PROCESSED_DATA_DIR / "target_columns.txt", "w", encoding="utf-8") as file:
        file.write("\n".join(TARGET_COLUMNS))

    make_missing_report(clean_data).to_csv(REPORTS_DIR / "missing_report.csv", index=False)
    make_outlier_report(clean_data).to_csv(REPORTS_DIR / "outlier_report.csv", index=False)


def main():
    data = load_data(RAW_DATA_PATH)

    print_short_report(data, "Исходный датасет")

    clean_data = basic_cleaning(data)
    print_short_report(clean_data, "Датасет после очистки")

    train_data, val_data, test_data = split_data(clean_data)
    save_visualizations(clean_data)
    save_outputs(train_data, val_data, test_data, clean_data)


if __name__ == "__main__":
    main()
