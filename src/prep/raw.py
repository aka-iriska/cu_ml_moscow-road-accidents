import json
import logging
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from training.load import PROJECT_ROOT


logger = logging.getLogger(__name__)
REPORTS_DIR = PROJECT_ROOT / "reports"

RAW_FILES = {
    "moskva.geojson": "Москва",
    "moskovskaia-oblast.geojson": "Московская область",
}
NO_DATA_SEVERITY = "Без пострадавших (нет данных)"
NO_VIOLATIONS = "Нет нарушений"
FATAL_SEVERITY = "С погибшими"

# Признак госпитализации - только '...на стационарном лечении'.
# Статус '...на амбулаторном лечении, либо в условиях дневного стационара' мы относим к амбулаторным
HOSPITAL_MARK = "на стационарном лечении"

# Значения стажа выше этого - служебные коды (в данных это 95, 96, 99), а не годы
MAX_EXPERIENCE = 80
MIN_VEHICLE_YEAR = 1900

# Целые колонки с пропусками. Обычный int пропуски хранить не умеет, поэтому Int64.
INTEGER_COLUMNS = [
    "vehicle_year_min", "vehicle_year_max",
    "driving_experience_min_raw", "driving_experience_max_raw",
    "driving_experience_min", "driving_experience_max",
]

# Запись geojson и ее вложенные объекты: структуру задает источник
Feature = dict[str, Any]
Properties = dict[str, Any]
Participant = dict[str, Any]


def _participants(properties: Properties) -> list[Participant]:
    """Участники из машин и участники без машины (например, пешеходы)."""
    people = list(properties.get("participants") or [])
    vehicles = properties.get("vehicles") or []

    for vehicle in vehicles:
        passengers = vehicle.get("participants") or []
        people.extend(passengers)

    return people


def _unique(values: Iterable[str | None]) -> list[str]:
    """Непустые значения без повторов, по алфавиту."""
    filled = filter(None, values)

    return sorted(set(filled))


def _min_max(values: Iterable[int | None]) -> tuple[int | None, int | None]:
    """Наименьшее и наибольшее значение без учета пропусков.

    Если чисел нет совсем, возвращает (None, None).
    """
    numbers = [int(value) for value in values if value is not None]

    smallest = min(numbers, default=None)
    largest = max(numbers, default=None)

    return smallest, largest


def _injury_level(severity: str | None, people: list[Participant]) -> int:
    """
    Худший исход по одному правилу для всех лет: 0, 1 (стационар) или 2 (смерть).

    Поле severity для уровней 0 и 1 не годится: с 2020 года амбулаторные случаи
    в нём стали 'тяжёлыми'. health_status используется только здесь.
    """
    if severity == FATAL_SEVERITY:
        return 2

    for person in people:
        raw_status = person.get("health_status") or ""
        words = raw_status.split()  # в источнике встречаются двойные пробелы
        status = " ".join(words).lower()

        if HOSPITAL_MARK in status:
            return 1

    return 0


@dataclass(frozen=True)
class Accident:
    """Одно ДТП, то есть одна строка таблицы. None означает пропуск.

    Полей с исходом ДТП (погибшие, раненые, health_status) здесь нет: из них
    считается только injury_level.
    """

    id: int
    datetime: str
    lat: float
    lon: float
    region_group: str
    district: str | None
    address: str | None
    category: str | None
    light: str | None
    scheme: str | None
    severity: str | None
    injury_level: int
    weather: list[str]
    road_conditions: list[str]
    nearby: list[str]
    participant_categories: list[str]
    vehicle_categories: list[str]
    roles: list[str]
    violations: list[str]
    participants_count: int | None
    vehicles_count: int
    pedestrians_count: int
    male_count: int
    female_count: int
    vehicle_year_min: int | None
    vehicle_year_max: int | None
    driving_experience_min_raw: int | None  # как в источнике, вместе с кодами 95, 96, 99
    driving_experience_max_raw: int | None
    driving_experience_min: int | None  # настоящий стаж, без служебных кодов
    driving_experience_max: int | None
    experience_codes_count: int

    @classmethod
    def from_feature(cls, feature: Feature, region_group: str) -> "Accident":
        """Разбирает одну запись geojson."""
        properties: Properties = feature["properties"]
        point: dict[str, float] = properties.get("point") or {}
        vehicles: list[dict[str, Any]] = properties.get("vehicles") or []
        people: list[Participant] = _participants(properties)

        # годы выпуска машин
        vehicle_years = [vehicle.get("year") for vehicle in vehicles]
        year_min, year_max = _min_max(vehicle_years)

        # водительский стаж: исходный и без служебных кодов
        experience: list[int | None] = [
            person.get("years_of_driving_experience") for person in people
        ]
        known_experience = [value for value in experience if value is not None]
        real_experience = [value for value in known_experience if value <= MAX_EXPERIENCE]
        experience_codes = [value for value in known_experience if value > MAX_EXPERIENCE]
        raw_min, raw_max = _min_max(known_experience)
        experience_min, experience_max = _min_max(real_experience)

        # нарушения участников
        all_violations = [
            violation for person in people for violation in person.get("violations") or []
        ]
        unique_violations = _unique(all_violations)
        violations = [item for item in unique_violations if item != NO_VIOLATIONS]

        # состав участников и машин
        roles = [person.get("role") for person in people]
        genders = [person.get("gender") for person in people]
        categories_of_vehicles = [vehicle.get("category") for vehicle in vehicles]

        # условия ДТП
        weather = properties.get("weather") or []
        road_conditions = properties.get("road_conditions") or []
        nearby = properties.get("nearby") or []
        participant_categories = properties.get("participant_categories") or []

        severity = properties.get("severity")
        injury_level = _injury_level(severity, people)

        return cls(
            id=properties["id"],
            datetime=properties["datetime"],
            lat=point.get("lat", np.nan),
            lon=point.get("long", np.nan),
            region_group=region_group,
            district=properties.get("region"),
            address=properties.get("address") or None,
            category=properties.get("category"),
            light=properties.get("light"),
            scheme=properties.get("scheme"),
            severity=severity,
            injury_level=injury_level,
            weather=list(weather),
            road_conditions=list(road_conditions),
            nearby=list(nearby),
            participant_categories=list(participant_categories),
            vehicle_categories=_unique(categories_of_vehicles),
            roles=_unique(roles),
            violations=violations,
            participants_count=properties.get("participants_count"),
            vehicles_count=len(vehicles),
            pedestrians_count=roles.count("Пешеход"),
            male_count=genders.count("Мужской"),
            female_count=genders.count("Женский"),
            vehicle_year_min=year_min,
            vehicle_year_max=year_max,
            driving_experience_min_raw=raw_min,
            driving_experience_max_raw=raw_max,
            driving_experience_min=experience_min,
            driving_experience_max=experience_max,
            experience_codes_count=len(experience_codes),
        )


def _read_features(raw_dir: Path) -> Iterator[tuple[str, list[Feature]]]:
    """Читает оба файла по очереди и отдает пары (регион, список записей geojson)."""

    for file_name, region_group in RAW_FILES.items():
        path = Path(raw_dir) / file_name
        logger.info(f"Читаю {path} ({region_group})")

        with open(path, encoding="utf-8") as stream:
            features = json.load(stream)["features"]

        logger.info(f"Прочитано записей: {len(features)}")
        yield region_group, features


def _log_summary(frame: pd.DataFrame) -> None:
    """Пишет в лог классы, пропуски и размер собранной таблицы."""
    levels = frame["injury_level"].value_counts()
    level_0 = levels.get(0, 0)
    level_1 = levels.get(1, 0)
    level_2 = levels.get(2, 0)

    has_codes = frame["experience_codes_count"] > 0
    coded_count = has_codes.sum()

    missing_values = frame[["lat", "lon"]].isna()
    without_point_count = missing_values.any(axis=1).sum()

    rows_count, columns_count = frame.shape

    logger.info(f"Классы injury_level: класс 0: {level_0}, класс 1: {level_1}, класс 2: {level_2}")
    logger.info(f"ДТП с кодом вместо стажа: {coded_count} (исходные значения сохранены)")
    logger.info(f"ДТП без координат: {without_point_count} (значения не исправляются)")
    logger.info(f"Итоговая таблица: {rows_count} строк, {columns_count} колонок")


def build_frame(raw_dir: Path) -> pd.DataFrame:
    """Таблица 'одна строка = одно ДТП' из исходных geojson, без очистки.

    Из данных убираются только записи без сведений о тяжести. Очищает таблицу
    prep.cleaning.clean_frame.

    :param raw_dir: папка с файлами из RAW_FILES.
    :returns: DataFrame с колонками по полям класса Accident.
    """
    accidents: list[Accident] = []

    for region_group, features in _read_features(raw_dir):
        logger.info(f"Разворачиваю в таблицу: одна строка = одно ДТП ({region_group})")

        for feature in features:
            accident = Accident.from_feature(feature, region_group)
            accidents.append(accident)

    # vars() вместо asdict(): без глубокого копирования списков, это заметно быстрее
    rows = [vars(accident) for accident in accidents]
    frame = pd.DataFrame(rows)

    # записи без данных о тяжести
    known = frame["severity"] != NO_DATA_SEVERITY
    removed_count = (~known).sum()
    logger.info(f"Удалено записей без данных о тяжести: {removed_count}")
    frame = frame[known].reset_index(drop=True)

    # типы колонок
    frame["datetime"] = pd.to_datetime(frame["datetime"])
    frame[["lat", "lon"]] = frame[["lat", "lon"]].astype(float)
    integer_types = {column: "Int64" for column in INTEGER_COLUMNS}
    frame = frame.astype(integer_types)

    _log_summary(frame)

    return frame


def health_status_by_year(raw_dir: Path) -> pd.DataFrame:
    """Сколько участников с каждым статусом здоровья по годам.

    Нужно, чтобы показать, почему в 2020 году изменилась разметка severity. Это
    агрегат только для анализа, признаком модели он не становится.

    :param raw_dir: папка с файлами из RAW_FILES.
    :returns: Таблица с колонками year, region_group, severity, health_status, count.
    """
    logger.info("Считаю статусы здоровья по годам (агрегат для проверки разметки)")
    records = []

    for region_group, features in _read_features(raw_dir):
        for feature in features:
            properties = feature["properties"]
            severity = properties.get("severity")

            if severity == NO_DATA_SEVERITY:
                continue

            year_text = properties["datetime"][:4]
            year = int(year_text)

            for person in _participants(properties):
                status = person.get("health_status") or "Не указано"
                records.append((year, region_group, severity, status))

    columns = ["year", "region_group", "severity", "health_status"]
    participants = pd.DataFrame(records, columns=columns)

    # одна строка на сочетание значений; groupby сам сортирует строки
    counts = participants.groupby(columns).size()

    return counts.reset_index(name="count")


def bad_vehicle_year(frame: pd.DataFrame, column: str) -> pd.Series:
    """Год выпуска в column позже года ДТП или раньше MIN_VEHICLE_YEAR."""
    year = frame[column]
    accident_year = frame["datetime"].dt.year

    newer_than_accident = year > accident_year
    too_old = year < MIN_VEHICLE_YEAR

    return newer_than_accident | too_old
