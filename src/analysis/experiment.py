import numpy as np
import pandas as pd

from analysis.anomalies import as_float
from prep.coords import fit_district_centers, repair_coordinates
from prep.raw import bad_vehicle_year
from training.evaluate import evaluate, make_baselines
from training.features import MODEL_COLUMNS, TARGET


ANOMALY_COLUMN = "is_anomaly"


def fix_values(
    frame: pd.DataFrame,
    flags: pd.DataFrame,
    centers: pd.DataFrame,
    geocoded: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Вариант 'исправить аномалии' для эксперимента.

    Что делается:

    - координаты исправляются через repair_coordinates;
    - невозможные годы выпуска и ноль участников становятся пропуском.

    :param frame: Выборка из build_frame.
    :param flags: Результат stat_flags для той же выборки.
    :param centers: Центры районов, посчитанные на обучающей выборке.
    :param geocoded: Таблица найденных по адресам точек или None.
    :returns: Копию frame с теми же строками, числовые колонки в ней имеют тип float.
    """
    repaired = repair_coordinates(frame, centers, geocoded)
    repaired = repaired.drop(columns="geo_repair")
    fixed = as_float(repaired)

    # невозможные значения заменяются пропуском
    wrong_max_year = bad_vehicle_year(fixed, "vehicle_year_max")
    wrong_min_year = bad_vehicle_year(fixed, "vehicle_year_min")
    no_participants = flags["count_impossible"]

    rules = [
        (wrong_max_year, "vehicle_year_max"),
        (wrong_min_year, "vehicle_year_min"),
        (no_participants, "participants_count"),
    ]
    for mask, column in rules:
        values = fixed[column].astype(float)
        fixed[column] = values.mask(mask, np.nan)

    return fixed


def _fit_and_score(
    train: pd.DataFrame, valid: pd.DataFrame, model_name: str, extra: tuple[str, ...] = ()
) -> dict:
    """Обучает один baseline на train и возвращает размеры выборок и метрики на valid."""
    columns = MODEL_COLUMNS + list(extra)
    baselines = make_baselines(extra_numeric=extra)
    model = baselines[model_name]

    model.fit(train[columns], train[TARGET])
    proba = model.predict_proba(valid[columns])

    sizes = {"n_train": len(train), "n_valid": len(valid)}
    metrics = evaluate(valid[TARGET], proba)

    return sizes | metrics


def run_experiment(
    train: pd.DataFrame,
    valid: pd.DataFrame,
    stat_train: pd.DataFrame,
    stat_valid: pd.DataFrame,
    masks: dict[str, tuple[pd.Series, pd.Series]],
    model_name: str,
    drop_only: tuple[str, ...] = (),
    geocoded: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Сравнивает способы обработки аномалий на одной и той же валидации.

    Варианты:

    - as_is - данные без изменений;
    - fix - исправленные значения (см. fix_values);
    - <ключ>_drop_train - отмеченные строки удалены из train;
    - <ключ>_flag - добавлен признак 'аномалия'.

    :param train: Обучающая выборка.
    :param valid: Валидационная выборка.
    :param stat_train: Результат stat_flags для train.
    :param stat_valid: Результат stat_flags для valid.
    :param masks: {ключ: (маска аномалий в train, маска аномалий в valid)}.
    :param model_name: Имя модели из make_baselines.
    :param drop_only: Ключи масок, для которых вариант с признаком не нужен.
    :param geocoded: Таблица найденных по адресам точек или None.
    :returns: Таблица: по строке на вариант с размерами выборок и метриками.
    """
    centers = fit_district_centers(train)

    as_is = _fit_and_score(train, valid, model_name)

    fixed_train = fix_values(train, stat_train, centers, geocoded)
    fixed_valid = fix_values(valid, stat_valid, centers, geocoded)
    fix = _fit_and_score(fixed_train, fixed_valid, model_name)

    results = {"as_is": as_is, "fix": fix}

    for key, (train_mask, valid_mask) in masks.items():
        # вариант 1: отмеченные строки удалены из train
        kept_train = train[~train_mask]
        results[f"{key}_drop_train"] = _fit_and_score(kept_train, valid, model_name)

        if key in drop_only:
            continue

        # вариант 2: аномалия добавлена отдельным признаком
        train_flag = train_mask.astype(int)
        valid_flag = valid_mask.astype(int)
        flagged_train = train.assign(**{ANOMALY_COLUMN: train_flag})
        flagged_valid = valid.assign(**{ANOMALY_COLUMN: valid_flag})

        results[f"{key}_flag"] = _fit_and_score(
            flagged_train, flagged_valid, model_name, extra=(ANOMALY_COLUMN,)
        )

    rows = [{"variant": name} | row for name, row in results.items()]

    return pd.DataFrame(rows)
