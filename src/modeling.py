from __future__ import annotations

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.tree import DecisionTreeRegressor

RANDOM_STATE = 42

PROCESSED_DATA_DIR = Path("data/processed")
REPORTS_DIR = Path("reports")
FIGURES_DIR = REPORTS_DIR / "figures"
MODELS_DIR = Path("models")

TARGET_COLUMNS = ["likes", "shares", "comments_count"]
DATE_COLUMN = "post_date"
SAMPLE_FOR_SLOW_MODELS = 3_000

LEAKAGE_COLUMNS = ["views", "comments_text"]
RAW_TEXT_COLUMNS = ["content_description", "hashtags"]
ID_COLUMNS = ["id", "content_id", "creator_id", "creator_name", "content_url", "sponsor_name"]


def load_processed_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_path = PROCESSED_DATA_DIR / "train.csv"
    val_path = PROCESSED_DATA_DIR / "val.csv"
    test_path = PROCESSED_DATA_DIR / "test.csv"

    for path in [train_path, val_path, test_path]:
        if not path.exists():
            raise FileNotFoundError(
                f"Файл {path} не найден. Сначала запусти python -m src.preprocessing."
            )

    return pd.read_csv(train_path), pd.read_csv(val_path), pd.read_csv(test_path)


def add_feature_engineering(data: pd.DataFrame) -> pd.DataFrame:
    data = data.copy()

    if DATE_COLUMN in data.columns:
        dates = pd.to_datetime(data[DATE_COLUMN], errors="coerce", format="mixed")
        data["post_hour"] = dates.dt.hour.fillna(0).astype(int)
        data["post_dayofweek"] = dates.dt.dayofweek.fillna(0).astype(int)
        data["post_month"] = dates.dt.month.fillna(0).astype(int)
        data["is_weekend"] = data["post_dayofweek"].isin([5, 6]).astype(int)
        data["hour_sin"] = np.sin(2 * np.pi * data["post_hour"] / 24)
        data["hour_cos"] = np.cos(2 * np.pi * data["post_hour"] / 24)
        data["dayofweek_sin"] = np.sin(2 * np.pi * data["post_dayofweek"] / 7)
        data["dayofweek_cos"] = np.cos(2 * np.pi * data["post_dayofweek"] / 7)

    if "content_description" in data.columns:
        description = data["content_description"].fillna("").astype(str)
        data["description_len"] = description.str.len()
        data["description_words"] = description.str.split().str.len()

    if "hashtags" in data.columns:
        hashtags = data["hashtags"].fillna("").astype(str)
        data["hashtags_count"] = np.where(hashtags.eq(""), 0, hashtags.str.count(",") + 1)

    return data


def make_features(data: pd.DataFrame, feature_mode: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    data = data.copy()
    y = data[TARGET_COLUMNS].copy()
    drop_columns = TARGET_COLUMNS + LEAKAGE_COLUMNS + ID_COLUMNS

    if feature_mode == "full":
        data = add_feature_engineering(data)
        drop_columns = drop_columns + RAW_TEXT_COLUMNS + [DATE_COLUMN]
    elif feature_mode == "base":
        drop_columns = drop_columns + RAW_TEXT_COLUMNS + [DATE_COLUMN]
    else:
        raise ValueError(f"Неизвестный режим признаков: {feature_mode}")

    existing_drop_columns = [column for column in drop_columns if column in data.columns]
    x = data.drop(columns=existing_drop_columns)

    for column in x.columns:
        if pd.api.types.is_bool_dtype(x[column]):
            x[column] = x[column].astype(int)

    return x, y


def split_column_types(x: pd.DataFrame) -> tuple[list[str], list[str]]:
    numeric_columns = x.select_dtypes(include=["number"]).columns.tolist()
    categorical_columns = [column for column in x.columns if column not in numeric_columns]
    return numeric_columns, categorical_columns


def fit_preprocessor(x_train: pd.DataFrame) -> dict[str, object]:
    numeric_columns, categorical_columns = split_column_types(x_train)
    config: dict[str, object] = {
        "numeric_columns": numeric_columns,
        "categorical_columns": categorical_columns,
    }

    numeric_train = x_train[numeric_columns].copy()
    medians = numeric_train.median()
    numeric_train = numeric_train.fillna(medians)

    q1 = numeric_train.quantile(0.25)
    q3 = numeric_train.quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    numeric_train = numeric_train.clip(lower=lower, upper=upper, axis=1)

    means = numeric_train.mean()
    stds = numeric_train.std().replace(0, 1)

    modes = {}
    for column in categorical_columns:
        mode = x_train[column].mode(dropna=True)
        modes[column] = mode.iloc[0] if not mode.empty else "unknown"

    categorical_train = fill_categorical(x_train[categorical_columns], modes)
    dummies = pd.get_dummies(categorical_train, drop_first=False)

    config.update(
        {
            "medians": medians,
            "lower": lower,
            "upper": upper,
            "means": means,
            "stds": stds,
            "modes": modes,
            "dummy_columns": dummies.columns.tolist(),
        }
    )
    return config


def fill_categorical(data: pd.DataFrame, modes: dict[str, object]) -> pd.DataFrame:
    filled = data.copy()
    for column, value in modes.items():
        filled[column] = filled[column].fillna(value).astype(str)
    return filled


def apply_preprocessor(x: pd.DataFrame, config: dict[str, object]) -> pd.DataFrame:
    numeric_columns = config["numeric_columns"]
    categorical_columns = config["categorical_columns"]

    numeric = x[numeric_columns].copy()
    numeric = numeric.fillna(config["medians"])
    numeric = numeric.clip(lower=config["lower"], upper=config["upper"], axis=1)
    numeric = (numeric - config["means"]) / config["stds"]

    categorical = fill_categorical(x[categorical_columns], config["modes"])
    dummies = pd.get_dummies(categorical, drop_first=False)
    dummies = dummies.reindex(columns=config["dummy_columns"], fill_value=0)

    prepared = pd.concat([numeric.reset_index(drop=True), dummies.reset_index(drop=True)], axis=1)
    return prepared.astype(float)


def prepare_split(
    train_data: pd.DataFrame,
    val_data: pd.DataFrame,
    test_data: pd.DataFrame,
    feature_mode: str,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    dict,
]:
    x_train_raw, y_train = make_features(train_data, feature_mode)
    x_val_raw, y_val = make_features(val_data, feature_mode)
    x_test_raw, y_test = make_features(test_data, feature_mode)

    config = fit_preprocessor(x_train_raw)
    x_train = apply_preprocessor(x_train_raw, config)
    x_val = apply_preprocessor(x_val_raw, config)
    x_test = apply_preprocessor(x_test_raw, config)

    return x_train, x_val, x_test, y_train, y_val, y_test, config


def sample_rows(
    x: pd.DataFrame,
    y: pd.DataFrame,
    max_rows: int = SAMPLE_FOR_SLOW_MODELS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if len(x) <= max_rows:
        return x, y
    sampled_index = x.sample(max_rows, random_state=RANDOM_STATE).index
    return x.loc[sampled_index], y.loc[sampled_index]


def calculate_metrics(
    y_true: pd.DataFrame,
    y_pred: np.ndarray,
    model_name: str,
    split_name: str,
    hypothesis: str,
) -> list[dict[str, float | str]]:
    results = []

    for index, target in enumerate(TARGET_COLUMNS):
        mae = mean_absolute_error(y_true[target], y_pred[:, index])
        rmse = np.sqrt(mean_squared_error(y_true[target], y_pred[:, index]))
        r2 = r2_score(y_true[target], y_pred[:, index])

        results.append(
            {
                "model": model_name,
                "split": split_name,
                "target": target,
                "mae": mae,
                "rmse": rmse,
                "r2": r2,
                "hypothesis": hypothesis,
            }
        )

    results.append(
        {
            "model": model_name,
            "split": split_name,
            "target": "mean_by_targets",
            "mae": float(np.mean([row["mae"] for row in results])),
            "rmse": float(np.mean([row["rmse"] for row in results])),
            "r2": float(np.mean([row["r2"] for row in results])),
            "hypothesis": hypothesis,
        }
    )
    return results


def evaluate_model(
    model_name: str,
    model: object,
    x_train: pd.DataFrame,
    y_train: pd.DataFrame,
    x_val: pd.DataFrame,
    y_val: pd.DataFrame,
    x_test: pd.DataFrame,
    y_test: pd.DataFrame,
    hypothesis: str,
    use_sample: bool = False,
) -> tuple[object, list[dict[str, float | str]]]:
    fit_x, fit_y = x_train, y_train
    if use_sample:
        fit_x, fit_y = sample_rows(x_train, y_train)

    model.fit(fit_x, fit_y)
    rows = []
    rows.extend(
        calculate_metrics(y_val, model.predict(x_val), model_name, "validation", hypothesis)
    )
    rows.extend(calculate_metrics(y_test, model.predict(x_test), model_name, "test", hypothesis))
    return model, rows


def tune_ridge(
    x_train: pd.DataFrame,
    y_train: pd.DataFrame,
    x_val: pd.DataFrame,
    y_val: pd.DataFrame,
) -> tuple[Ridge, dict[str, float]]:
    best_model = None
    best_params = {}
    best_mae = np.inf

    for alpha in [0.1, 1.0, 10.0, 50.0, 100.0]:
        model = Ridge(alpha=alpha, random_state=RANDOM_STATE)
        model.fit(x_train, y_train)
        mae = mean_absolute_error(y_val, model.predict(x_val))
        if mae < best_mae:
            best_mae = mae
            best_model = model
            best_params = {"alpha": alpha, "validation_mae": best_mae}

    return best_model, best_params


def tune_random_forest(
    x_train: pd.DataFrame,
    y_train: pd.DataFrame,
    x_val: pd.DataFrame,
    y_val: pd.DataFrame,
) -> tuple[RandomForestRegressor, dict[str, float | int | None]]:
    fit_x, fit_y = sample_rows(x_train, y_train)
    configs = [
        {"n_estimators": 20, "max_depth": 6, "min_samples_leaf": 5},
        {"n_estimators": 30, "max_depth": 10, "min_samples_leaf": 3},
        {"n_estimators": 40, "max_depth": None, "min_samples_leaf": 5},
    ]
    best_model = None
    best_params: dict[str, float | int | None] = {}
    best_mae = np.inf

    for params in configs:
        model = RandomForestRegressor(
            **params,
            random_state=RANDOM_STATE,
            n_jobs=1,
        )
        model.fit(fit_x, fit_y)
        mae = mean_absolute_error(y_val, model.predict(x_val))
        if mae < best_mae:
            best_mae = mae
            best_model = model
            best_params = params.copy()
            best_params["validation_mae"] = best_mae

    return best_model, best_params


def evaluate_pca_ridge(
    x_train: pd.DataFrame,
    y_train: pd.DataFrame,
    x_val: pd.DataFrame,
    y_val: pd.DataFrame,
    x_test: pd.DataFrame,
    y_test: pd.DataFrame,
) -> tuple[dict[str, object], list[dict[str, float | str]]]:
    fit_x, fit_y = sample_rows(x_train, y_train)
    n_components = min(15, x_train.shape[1] - 1)
    pca = PCA(n_components=n_components, random_state=RANDOM_STATE)
    model = Ridge(alpha=10.0, random_state=RANDOM_STATE)

    pca_train = pca.fit_transform(fit_x)
    model.fit(pca_train, fit_y)

    val_pred = model.predict(pca.transform(x_val))
    test_pred = model.predict(pca.transform(x_test))

    hypothesis = "PCA проверяет, помогает ли уменьшение размерности после one-hot encoding"
    rows = []
    rows.extend(calculate_metrics(y_val, val_pred, "ridge_pca_full_fe", "validation", hypothesis))
    rows.extend(calculate_metrics(y_test, test_pred, "ridge_pca_full_fe", "test", hypothesis))
    return {"pca": pca, "model": model}, rows


def save_results_plot(results: pd.DataFrame) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    model_results = results[
        (results["split"] == "validation") & (results["target"] == "mean_by_targets")
    ].sort_values("mae")

    plt.figure(figsize=(9, 4.8))
    plt.bar(model_results["model"], model_results["mae"])
    plt.xticks(rotation=45, ha="right")
    plt.ylabel("MAE, среднее по таргетам")
    plt.title("Сравнение моделей на validation")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "validation_mae_by_model.png", dpi=160)
    plt.close()


def save_feature_importance(model: object, feature_names: list[str]) -> pd.DataFrame:
    if hasattr(model, "feature_importances_"):
        values = model.feature_importances_
    elif hasattr(model, "coef_"):
        values = np.mean(np.abs(model.coef_), axis=0)
    else:
        return pd.DataFrame()

    importance = pd.DataFrame({"feature": feature_names, "importance": values})
    importance = importance.sort_values("importance", ascending=False)
    importance.to_csv(REPORTS_DIR / "feature_importance_final_model.csv", index=False)

    top_importance = importance.head(20).iloc[::-1]
    plt.figure(figsize=(8, 5))
    plt.barh(top_importance["feature"], top_importance["importance"])
    plt.xlabel("importance")
    plt.title("Топ признаков финальной модели")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "feature_importance_final_model.png", dpi=160)
    plt.close()
    return importance


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    train_data, val_data, test_data = load_processed_data()

    base_data = prepare_split(train_data, val_data, test_data, feature_mode="base")
    x_base_train, x_base_val, x_base_test, y_train, y_val, y_test, base_config = base_data

    full_data = prepare_split(train_data, val_data, test_data, feature_mode="full")
    x_train, x_val, x_test, y_train, y_val, y_test, full_config = full_data

    experiments = [
        (
            "dummy_mean_baseline",
            DummyRegressor(strategy="mean"),
            x_base_train,
            x_base_val,
            x_base_test,
            "среднее значение таргета как нижняя точка отсчета",
            False,
        ),
        (
            "ridge_base_no_fe",
            Ridge(alpha=1.0, random_state=RANDOM_STATE),
            x_base_train,
            x_base_val,
            x_base_test,
            "линейная модель без feature engineering проверяет базовый уровень",
            False,
        ),
        (
            "ridge_full_fe",
            Ridge(alpha=10.0, random_state=RANDOM_STATE),
            x_train,
            x_val,
            x_test,
            "feature engineering должен улучшить линейную модель",
            False,
        ),
        (
            "decision_tree_full_fe",
            DecisionTreeRegressor(max_depth=8, min_samples_leaf=10, random_state=RANDOM_STATE),
            x_train,
            x_val,
            x_test,
            "одно дерево проверяет простую нелинейную модель перед ансамблями",
            True,
        ),
        (
            "random_forest_full_fe",
            RandomForestRegressor(
                n_estimators=30,
                max_depth=10,
                min_samples_leaf=3,
                random_state=RANDOM_STATE,
                n_jobs=1,
            ),
            x_train,
            x_val,
            x_test,
            "ансамбль деревьев должен поймать нелинейные связи",
            True,
        ),
        (
            "extra_trees_full_fe",
            ExtraTreesRegressor(
                n_estimators=40,
                max_depth=10,
                min_samples_leaf=3,
                random_state=RANDOM_STATE,
                n_jobs=1,
            ),
            x_train,
            x_val,
            x_test,
            "ExtraTrees проверяет устойчивость результата другого ансамбля",
            True,
        ),
    ]

    all_rows: list[dict[str, float | str]] = []
    fitted_models: dict[str, object] = {}
    model_configs: dict[str, dict[str, object]] = {}
    model_feature_names: dict[str, list[str]] = {}

    for name, model, train_x, val_x, test_x, hypothesis, use_sample in experiments:
        print(f"Обучение {name}")
        fitted_model, rows = evaluate_model(
            name,
            model,
            train_x,
            y_train,
            val_x,
            y_val,
            test_x,
            y_test,
            hypothesis,
            use_sample=use_sample,
        )
        all_rows.extend(rows)
        fitted_models[name] = fitted_model
        if name.endswith("no_fe") or name.startswith("dummy"):
            model_configs[name] = base_config
        else:
            model_configs[name] = full_config
        model_feature_names[name] = train_x.columns.tolist()

    print("Обучение: ridge_pca_full_fe")
    pca_bundle, pca_rows = evaluate_pca_ridge(x_train, y_train, x_val, y_val, x_test, y_test)
    all_rows.extend(pca_rows)
    fitted_models["ridge_pca_full_fe"] = pca_bundle
    model_configs["ridge_pca_full_fe"] = full_config
    model_feature_names["ridge_pca_full_fe"] = x_train.columns.tolist()

    print("Подбор гиперпараметров: Ridge")
    ridge_tuned, ridge_params = tune_ridge(x_train, y_train, x_val, y_val)
    _, ridge_rows = evaluate_model(
        "ridge_tuned_full_fe",
        ridge_tuned,
        x_train,
        y_train,
        x_val,
        y_val,
        x_test,
        y_test,
        "ручной перебор alpha для Ridge",
    )
    all_rows.extend(ridge_rows)
    fitted_models["ridge_tuned_full_fe"] = ridge_tuned
    model_configs["ridge_tuned_full_fe"] = full_config
    model_feature_names["ridge_tuned_full_fe"] = x_train.columns.tolist()

    print("Подбирор гиперпараметров: RandomForest")
    forest_tuned, forest_params = tune_random_forest(x_train, y_train, x_val, y_val)
    _, forest_rows = evaluate_model(
        "random_forest_tuned_full_fe",
        forest_tuned,
        x_train,
        y_train,
        x_val,
        y_val,
        x_test,
        y_test,
        "ручной перебор для RandomForest",
        use_sample=True,
    )
    all_rows.extend(forest_rows)
    fitted_models["random_forest_tuned_full_fe"] = forest_tuned
    model_configs["random_forest_tuned_full_fe"] = full_config
    model_feature_names["random_forest_tuned_full_fe"] = x_train.columns.tolist()

    pd.DataFrame(
        [
            {"model": "ridge_tuned_full_fe", "best_params": str(ridge_params)},
            {"model": "random_forest_tuned_full_fe", "best_params": str(forest_params)},
        ]
    ).to_csv(REPORTS_DIR / "cp2_best_params.csv", index=False)

    results = pd.DataFrame(all_rows)
    results.to_csv(REPORTS_DIR / "cp2_experiments_results.csv", index=False)
    results[results["model"] == "dummy_mean_baseline"].to_csv(
        REPORTS_DIR / "cp1_baseline_results.csv",
        index=False,
    )
    save_results_plot(results)

    validation_mean = results[
        (results["split"] == "validation") & (results["target"] == "mean_by_targets")
    ]
    best_model_name_by_metric = validation_mean.sort_values("mae").iloc[0]["model"]
    non_dummy = validation_mean[validation_mean["model"] != "dummy_mean_baseline"]
    best_model_name = non_dummy.sort_values("mae").iloc[0]["model"]
    best_model = fitted_models[best_model_name]
    best_config = model_configs[best_model_name]

    final_bundle = {
        "model_name": best_model_name,
        "model": best_model,
        "preprocessor": best_config,
        "target_columns": TARGET_COLUMNS,
        "feature_mode": "base" if best_model_name.endswith("no_fe") else "full",
    }
    joblib.dump(final_bundle, MODELS_DIR / "cp2_final_model.joblib")
    joblib.dump(fitted_models["dummy_mean_baseline"], MODELS_DIR / "cp1_dummy_baseline.joblib")

    if not isinstance(best_model, dict):
        save_feature_importance(best_model, model_feature_names[best_model_name])

    print("\nЛучший вариант по validation MAE:", best_model_name_by_metric)
    print("Финальная ML-модель без dummy:", best_model_name)
    print(results[results["target"] == "mean_by_targets"].sort_values(["split", "mae"]))


if __name__ == "__main__":
    main()
