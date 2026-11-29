import pandas as pd
from pyod.models.iforest import IForest
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from prep.coords import fit_district_centers, inside_bbox, is_placeholder, repair_coordinates
from prep.raw import INTEGER_COLUMNS, MAX_EXPERIENCE, MIN_VEHICLE_YEAR, bad_vehicle_year
from training.evaluate import RANDOM_STATE


NUMERIC_RULE_COLUMNS = [
    "participants_count", "vehicles_count", "driving_experience_max", "vehicle_year_min"
]

# То, что известно уже в момент вызова. Стаж и год выпуска устанавливают при оформлении.
# Эти же колонки видит ML-детектор.
COUNT_COLUMNS = ["participants_count", "vehicles_count"]

# Колонки, которые могут быть известны в момент вызова
CALL_TIME_FEATURES = ["lat", "lon", *COUNT_COLUMNS]

CALL_TIME_RULES = [
    "geo_missing_or_zero", "geo_placeholder", "geo_outside", "iqr", "zscore",
    "count_impossible", "time_suspicious",
]
IQR_K = 3.0
Z_LIMIT = 3.0


def as_float(frame: pd.DataFrame) -> pd.DataFrame:
    """Копия, где целые колонки с пропусками переведены в float с NaN.

    Сравнение Int64 с пропуском дает не True/False, а еще один пропуск, и флаги ломаются.
    """
    candidates = [*INTEGER_COLUMNS, *COUNT_COLUMNS]
    columns = [column for column in candidates if column in frame]
    float_types = {column: float for column in columns}

    return frame.astype(float_types)


def _without_impossible_years(frame: pd.DataFrame) -> pd.DataFrame:
    """
    Копия без невозможных годов выпуска.
    """
    cleaned = as_float(frame)

    year = cleaned["vehicle_year_min"].astype(float)
    wrong_year = bad_vehicle_year(cleaned, "vehicle_year_min")
    cleaned["vehicle_year_min"] = year.mask(wrong_year)

    return cleaned


def fit_thresholds(train: pd.DataFrame) -> dict:
    """
    Пороги для выбросов по IQR и z-score.

    :param train: Обучающая выборка из build_frame.
    :returns: Словарь {колонка: {"low", "high", "mean", "std"}}, где low и high - границы IQR.
    """
    cleaned = _without_impossible_years(train)
    thresholds = {}

    for column in NUMERIC_RULE_COLUMNS:
        values = cleaned[column].astype(float)
        q1, q3 = values.quantile([0.25, 0.75])
        spread = IQR_K * (q3 - q1)

        thresholds[column] = {
            "low": q1 - spread,
            "high": q3 + spread,
            "mean": values.mean(),
            "std": values.std(),
        }

    return thresholds


def stat_flags(frame: pd.DataFrame, thresholds: dict) -> pd.DataFrame:
    """
    Статистические правила: по булевой колонке на каждое правило.

    Пропуски в числах флагом не считаются. Выбросы IQR и z-score проверяются только по
    тем колонкам, которые есть в thresholds.

    :param frame: Любая выборка из build_frame.
    :param thresholds: Результат fit_thresholds на обучающей выборке.
    :returns: Таблица флагов с тем же индексом, что у frame:
        - geo_missing_or_zero, geo_placeholder, geo_outside - проблемы с координатами;
        - iqr, zscore - выбросы в числах;
        - vehicle_year_impossible, experience_impossible, count_impossible - значения,
          которых не бывает;
        - time_suspicious - ДТП ровно в 00:00:00.
    """
    numbers = as_float(frame)

    # координаты
    lat, lon = numbers["lat"], numbers["lon"]
    is_missing = lat.isna() | lon.isna()
    is_zero = (lat == 0) | (lon == 0)
    missing_or_zero = is_missing | is_zero
    placeholder = ~missing_or_zero & is_placeholder(lat, lon)
    inside = inside_bbox(lat, lon)
    outside = ~missing_or_zero & ~placeholder & ~inside

    # выбросы по IQR и z-score
    iqr = pd.Series(False, index=numbers.index)
    zscore = pd.Series(False, index=numbers.index)
    cleaned = _without_impossible_years(numbers)

    for column, limits in thresholds.items():
        values = cleaned[column].astype(float)
        below = values < limits["low"]
        above = values > limits["high"]
        iqr |= below | above

        if limits["std"] > 0:
            distance = (values - limits["mean"]) / limits["std"]
            zscore |= distance.abs() > Z_LIMIT

    # невозможные значения и подозрительное время
    when = numbers["datetime"]
    newer_than_accident = numbers["vehicle_year_max"] > when.dt.year
    too_old = numbers["vehicle_year_min"] < MIN_VEHICLE_YEAR
    experience_impossible = numbers["driving_experience_max_raw"] > MAX_EXPERIENCE
    count_impossible = numbers["participants_count"] == 0
    exactly_midnight = when == when.dt.normalize()

    flags = {
        "geo_missing_or_zero": missing_or_zero,
        "geo_placeholder": placeholder,
        "geo_outside": outside,
        "iqr": iqr,
        "zscore": zscore,
        "vehicle_year_impossible": newer_than_accident | too_old,
        "experience_impossible": experience_impossible,
        "count_impossible": count_impossible,
        "time_suspicious": exactly_midnight,
    }

    return pd.DataFrame(flags, index=numbers.index)


def call_time_flags(frame: pd.DataFrame, thresholds: dict) -> pd.Series:
    """Есть ли аномалия по правилам, которые можно проверить в момент вызова.

    Стаж и год выпуска при вызове неизвестны, поэтому IQR и z-score здесь считаются
    только по числу участников и машин. Только такой флаг может стать признаком модели.
    """
    count_thresholds = {column: thresholds[column] for column in COUNT_COLUMNS}
    flags = stat_flags(frame, count_thresholds)
    call_time_part = flags[CALL_TIME_RULES]

    return call_time_part.any(axis=1)


def ml_flags(
    train: pd.DataFrame,
    other: pd.DataFrame,
    contamination: float = 0.01,
    geocoded: pd.DataFrame | None = None,
) -> tuple[pd.Series, pd.Series]:
    """
    Аномалии по Isolation Forest из PyOD.

    Детектор видит только CALL_TIME_FEATURES, то есть те же числа, что и модель:
    аномалии в них могут влиять на прогноз, а флаг можно посчитать и при вызове.

    :param train: Обучающая выборка.
    :param other: Выборка, которую нужно оценить уже обученным детектором.
    :param contamination: Какую долю самых необычных строк train считать аномалиями.
    :param geocoded: Таблица найденных по адресам точек, если поиск запускали.
    :returns: Два булевых ряда: флаги для train и для other.
    """
    centers = fit_district_centers(train)

    def detector_input(frame: pd.DataFrame) -> pd.DataFrame:
        repaired = repair_coordinates(frame, centers, geocoded)
        selected = repaired[CALL_TIME_FEATURES]

        return selected.astype(float)

    # подготовка признаков: настраивается только на train
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    prepare = make_pipeline(imputer, scaler)

    train_input = detector_input(train)
    other_input = detector_input(other)
    x_train = prepare.fit_transform(train_input)
    x_other = prepare.transform(other_input)

    detector = IForest(n_estimators=200, contamination=contamination, random_state=RANDOM_STATE)
    detector.fit(x_train)

    # labels_ - флаги для обучающей выборки, predict - для новой; 1 означает аномалию
    on_train = pd.Series(detector.labels_ == 1, index=train.index, name="isolation_forest")
    other_labels = detector.predict(x_other)
    on_other = pd.Series(other_labels == 1, index=other.index, name="isolation_forest")

    return on_train, on_other
