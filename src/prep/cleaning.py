import logging

import pandas as pd

from prep.coords import fit_district_centers, repair_coordinates
from prep.raw import bad_vehicle_year
from training.split import TRAIN_LAST_YEAR

logger = logging.getLogger(__name__)


def clean_frame(frame: pd.DataFrame, geocoded: pd.DataFrame | None = None) -> pd.DataFrame:
    """Очищает таблицу перед сохранением в parquet.

    Здесь только правила для отдельных строк: явно ложные значения исправляются или
    заменяются пропуском. Строки не удаляются, пропуски не заполняются: это делает
    пайплайн модели.

    - lat, lon: хорошая точка, исправленная перестановка, найденный адрес или пропуск,
      а что произошло, записано в колонке geo_repair;
    - стаж: остаются колонки без служебных кодов, исходные колонки _raw убираются;
    - невозможные годы выпуска и ноль участников: пропуск;
    - severity удаляется: значение 'С погибшими' в точности совпадает с классом 2, и
      тот, кто возьмет все колонки как признаки, получил бы утечку таргета.

    :param frame: результат build_frame (можно с колонками из add_derived).
    :param geocoded: таблица найденных по адресам точек или None.
    :returns: Очищенную копию. Исходная таблица не меняется.
    """
    # координаты: центры районов нужны только для проверки и считаются по обучающим годам
    accident_year = frame["datetime"].dt.year
    train = frame[accident_year <= TRAIN_LAST_YEAR]
    centers = fit_district_centers(train)
    clean = repair_coordinates(frame, centers, geocoded)

    repair_counts = clean["geo_repair"].value_counts()
    for status, count in repair_counts.items():
        logger.info(f"Координаты, {status}: {count}")

    # стаж с кодами нужен был только для анализа аномалий
    raw_columns = ["driving_experience_min_raw", "driving_experience_max_raw"]
    clean = clean.drop(columns=raw_columns)

    # по severity угадывается таргет, поэтому в готовых данных его нет
    clean = clean.drop(columns="severity")

    with_codes = clean["experience_codes_count"] > 0
    logger.info(f"ДТП, где убраны коды стажа: {with_codes.sum()}")

    # невозможные годы выпуска
    for column in ("vehicle_year_min", "vehicle_year_max"):
        wrong = bad_vehicle_year(clean, column)
        wrong = wrong.fillna(False).astype(bool)
        clean[column] = clean[column].mask(wrong)
        logger.info(f"Невозможных значений в {column}: {wrong.sum()}")

    # ноль участников быть не может
    no_participants = clean["participants_count"] == 0
    if no_participants.any():
        counts = clean["participants_count"].astype("Int64")
        clean["participants_count"] = counts.mask(no_participants)
    logger.info(f"ДТП с нулем участников: {no_participants.sum()}")

    return clean
