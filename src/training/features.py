import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

TARGET = "injury_level"  # строится при сборке данных, см. prep.raw
LEVEL_NAMES = (
    "0: нет ни погибших, ни участников с отметкой о стационаре",
    "1: кто-то лечится в стационаре, погибших нет",
    "2: есть погибшие",
)

# Явный список признаков модели: только то, что известно в момент вызова
CATEGORICAL = ["category", "light", "region_group", "district"]
NUMERIC = ["lat", "lon", "hour", "weekday", "month", "participants_count", "vehicles_count"]
LISTS = ["weather", "road_conditions", "nearby", "participant_categories"]
MODEL_COLUMNS = CATEGORICAL + NUMERIC + LISTS


def add_derived(frame: pd.DataFrame) -> pd.DataFrame:
    """Копия таблицы с календарными признаками hour, weekday, month, year.

    year нужен для разбиения по времени, в модель он не входит.
    """
    when = frame["datetime"].dt

    return frame.assign(
        hour=when.hour,
        weekday=when.day_of_week,
        month=when.month,
        year=when.year,
    )


def list_items(cell) -> list:
    """Значения одной ячейки со списком. Пустая ячейка (None) дает пустой список."""
    if cell is None:
        return []

    return list(cell)


def list_encoder(min_count: int = 50) -> CountVectorizer:
    """Кодировщик одной колонки со списками во флаги 0/1.

    CountVectorizer обычно считает слова в тексте. Здесь 'словами' служат элементы списка,
    поэтому ему передана своя функция разбора list_items.

    - словарь значений строится только в fit, то есть на train;
    - значение попадает в словарь, если оно есть хотя бы в min_count строках;
    - незнакомые значения при transform пропускаются;
    - binary=True дает 0 или 1, даже если значение в списке повторяется.
    """
    return CountVectorizer(analyzer=list_items, binary=True, min_df=min_count, dtype=np.int8)
