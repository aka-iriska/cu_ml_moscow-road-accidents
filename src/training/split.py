import pandas as pd

TRAIN_LAST_YEAR = 2022
VALID_YEAR = 2023
TEST_YEARS = (2024, 2025)  # 2026 (только январь) не используется


def split_by_time(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Делит таблицу по годам: train (<= 2022), valid (2023), test (2024-2025).

    Разбиение по времени повторяет применение: модель из прошлого предсказывает будущее.

    :param frame: таблица с колонкой year (см. add_derived).
    :returns: Тройку (train, valid, test).
    """

    train = frame[frame["year"] <= TRAIN_LAST_YEAR]
    valid = frame[frame["year"] == VALID_YEAR]
    test = frame[frame["year"].isin(TEST_YEARS)]

    return train, valid, test


def eda_part(frame: pd.DataFrame) -> pd.DataFrame:
    """Часть, на которой можно изучать связи с таргетом: без тестовых лет."""

    return frame[frame["year"] <= VALID_YEAR]
