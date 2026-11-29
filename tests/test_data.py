import copy
import json
from dataclasses import asdict, fields, is_dataclass

import pandas as pd
import pytest

from prep.cleaning import clean_frame
from prep.raw import Accident, build_frame, health_status_by_year
from training import load
from training.load import load_dataset

INJURED = "Раненый, находящийся (находившийся) на стационарном лечении"


def participant(role, gender, violations, experience):
    return {
        "id": 1,
        "role": role,
        "gender": gender,
        "violations": violations,
        "health_status": INJURED,
        "years_of_driving_experience": experience,
    }


FEATURE = {
    "type": "Feature",
    "properties": {
        "id": 1,
        "datetime": "2020-04-09 16:22:00",
        "point": {"lat": 55.74, "long": 37.60},
        "region": "Хамовники",
        "parent_region": None,
        "address": "г Москва",
        "category": "Наезд на пешехода",
        "light": "Светлое время суток",
        "scheme": "710",
        "severity": "Тяжёлый",
        "weather": ["Ясно"],
        "road_conditions": ["Не установлены"],
        "nearby": ["Нерегулируемый пешеходный переход"],
        "participant_categories": ["Все участники", "Пешеходы"],
        "dead_count": 0,
        "injured_count": 1,
        "participants_count": 2,
        "vehicles": [
            {
                "year": 2019,
                "category": "С-класс",
                "participants": [participant("Водитель", "Мужской", ["Нет нарушений"], 7)],
            }
        ],
        "participants": [
            participant(
                "Пешеход", "Женский", ["Нарушение правил проезда пешеходного перехода"], None
            )
        ],
    },
}


def variant(**changes):
    feature = copy.deepcopy(FEATURE)
    feature["properties"].update(changes)
    return feature


def test_flatten_merges_both_participant_sources():
    row = Accident.from_feature(FEATURE, "Москва")
    assert row.pedestrians_count == 1
    assert set(row.roles) == {"Пешеход", "Водитель"}
    assert row.violations == ["Нарушение правил проезда пешеходного перехода"]
    assert (row.male_count, row.female_count) == (1, 1)
    assert (row.driving_experience_min_raw, row.driving_experience_max_raw) == (7, 7)
    assert (row.vehicle_year_min, row.vehicle_year_max) == (2019, 2019)
    assert row.vehicles_count == 1
    assert row.district == "Хамовники"
    assert row.region_group == "Москва"


def test_flatten_has_no_leak_columns():
    row = Accident.from_feature(FEATURE, "Москва")
    assert not {"dead_count", "injured_count", "health_status"} & {f.name for f in fields(row)}
    assert INJURED not in json.dumps(asdict(row), ensure_ascii=False, default=str)


def test_flatten_empty_vehicles_and_no_point():
    row = Accident.from_feature(variant(vehicles=[], participants=[], point=None), "Москва")
    assert row.vehicles_count == 0
    assert pd.isna(row.lat)
    assert pd.isna(row.lon)
    assert pd.isna(row.vehicle_year_min)
    assert pd.isna(row.driving_experience_max_raw)
    assert row.violations == []


def test_flatten_vehicle_without_year():
    row = Accident.from_feature(variant(vehicles=[{"year": None, "category": None, "participants": []}]), "Москва")
    assert pd.isna(row.vehicle_year_max)
    assert row.vehicle_categories == []


def test_flatten_keeps_zero_coordinates():
    row = Accident.from_feature(variant(point={"lat": 0, "long": 0}), "Москва")
    assert (row.lat, row.lon) == (0, 0)


@pytest.fixture
def raw_dir(tmp_path):
    files = {
        "moskva.geojson": [FEATURE, variant(id=2, severity="Без пострадавших (нет данных)")],
        "moskovskaia-oblast.geojson": [variant(id=3, severity="С погибшими", vehicles=[])],
    }
    for name, features in files.items():
        content = {"type": "FeatureCollection", "features": features}
        (tmp_path / name).write_text(json.dumps(content, ensure_ascii=False), encoding="utf-8")
    return tmp_path


def test_build_frame_drops_no_data_severity(raw_dir):
    frame = build_frame(raw_dir)
    assert "Без пострадавших (нет данных)" not in set(frame["severity"])
    assert frame["id"].tolist() == [1, 3]
    assert frame["region_group"].tolist() == ["Москва", "Московская область"]
    assert pd.api.types.is_datetime64_any_dtype(frame["datetime"])


def test_health_status_by_year_counts_both_sources(raw_dir):
    table = health_status_by_year(raw_dir)
    assert list(table.columns) == ["year", "region_group", "severity", "health_status", "count"]
    heavy = table[(table.region_group == "Москва") & (table.severity == "Тяжёлый")]
    assert heavy["count"].sum() == 2
    assert set(table.year) == {2020}


def test_load_dataset_prefers_local_file(tmp_path, raw_dir):
    path = tmp_path / "local.parquet"
    clean_frame(build_frame(raw_dir)).to_parquet(path, index=False)
    loaded = load_dataset(path)
    assert len(loaded) == 2
    assert list(loaded.loc[0, "weather"]) == ["Ясно"]


def test_load_dataset_without_sources_explains_build(tmp_path, monkeypatch):
    monkeypatch.setattr(load, "KAGGLE_DATASET", None)
    with pytest.raises(FileNotFoundError, match="python -m prep.build"):
        load_dataset(tmp_path / "missing.parquet")


def with_statuses(severity, *statuses):
    people = [participant("Пешеход", "Женский", [], None) for _ in statuses]
    for person, status in zip(people, statuses):
        person["health_status"] = status
    return variant(severity=severity, vehicles=[], participants=people)


AMBULATORY = "Раненый, находящийся (находившийся) на амбулаторном лечении, либо в условиях дневного стационара"


@pytest.mark.parametrize(
    "feature, level",
    [
        (with_statuses("Тяжёлый", AMBULATORY, "Не пострадал"), 0),
        (with_statuses("Легкий", AMBULATORY), 0),
        (with_statuses("Тяжёлый", AMBULATORY, INJURED), 1),
        (with_statuses("С погибшими", INJURED, "Скончался в течение 1 суток"), 2),
        (with_statuses("С погибшими"), 2),
    ],
)
def test_injury_level_uses_one_rule_for_all_years(feature, level):
    assert Accident.from_feature(feature, "Москва").injury_level == level


def test_experience_codes_are_kept_raw_and_excluded_from_clean_columns():
    people = [
        participant("Водитель", "Мужской", [], 12),
        participant("Водитель", "Мужской", [], 99),
        participant("Велосипедист", "Мужской", [], 95),
    ]
    row = Accident.from_feature(variant(vehicles=[], participants=people), "Москва")
    assert (row.driving_experience_min_raw, row.driving_experience_max_raw) == (12, 99)
    assert (row.driving_experience_min, row.driving_experience_max) == (12, 12)
    assert row.experience_codes_count == 2


def test_experience_clean_is_missing_when_only_codes():
    people = [participant("Водитель", "Мужской", [], 96)]
    row = Accident.from_feature(variant(vehicles=[], participants=people), "Москва")
    assert pd.isna(row.driving_experience_max)


def test_load_dataset_rejects_outdated_file(tmp_path, raw_dir):
    path = tmp_path / "old.parquet"
    clean_frame(build_frame(raw_dir)).drop(columns="injury_level").to_parquet(path, index=False)
    with pytest.raises(ValueError, match="python -m prep.build"):
        load_dataset(path)


def test_build_frame_logs_what_happens(raw_dir, caplog):
    with caplog.at_level("INFO"):
        build_frame(raw_dir)
    log = caplog.text
    assert "moskva.geojson" in log
    assert "moskovskaia-oblast.geojson" in log
    assert "Прочитано записей: 2" in log
    assert "Удалено записей без данных о тяжести: 1" in log
    assert "Итоговая таблица: 2 строк" in log
    assert "Классы injury_level: класс 0: 0, класс 1: 1, класс 2: 1" in log
    assert "\u2014" not in log


def test_load_dataset_logs_source(tmp_path, raw_dir, caplog):
    path = tmp_path / "local.parquet"
    clean_frame(build_frame(raw_dir)).to_parquet(path, index=False)
    caplog.clear()
    with caplog.at_level("INFO"):
        load_dataset(path)
    assert "локальный файл" in caplog.text
    assert str(path) in caplog.text
    assert "2 строк" in caplog.text
    assert "\u2014" not in caplog.text


INTEGER_COLUMNS = [
    "vehicle_year_min", "vehicle_year_max",
    "driving_experience_min_raw", "driving_experience_max_raw",
    "driving_experience_min", "driving_experience_max",
]


def test_flatten_returns_integers_not_floats():
    row = Accident.from_feature(FEATURE, "Москва")
    for column in INTEGER_COLUMNS:
        assert type(getattr(row, column)) is int, column


def test_build_frame_keeps_integers_with_gaps(raw_dir, tmp_path):
    frame = build_frame(raw_dir)
    path = tmp_path / "typed.parquet"
    clean_frame(frame).to_parquet(path, index=False)
    for table in (frame, load_dataset(path)):
        present = [column for column in INTEGER_COLUMNS if column in table]
        assert {str(table[column].dtype) for column in present} == {"Int64"}
        # во второй записи нет машин: год выпуска пропущен, а не превращен в дробное число
        assert pd.isna(table.loc[1, "vehicle_year_min"])
        assert table.loc[0, "vehicle_year_min"] == 2019


def test_accident_is_a_class_and_defines_table_columns(raw_dir):
    accident = Accident.from_feature(FEATURE, "Москва")
    assert is_dataclass(accident)
    assert accident.category == "Наезд на пешехода"
    assert list(build_frame(raw_dir).columns) == [field.name for field in fields(Accident)]
    with pytest.raises(AttributeError):
        accident.no_such_field
