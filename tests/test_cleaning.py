import numpy as np
import pandas as pd
import pytest

from prep.cleaning import clean_frame
from training.evaluate import make_baselines
from training.features import MODEL_COLUMNS, TARGET, add_derived


def raw_frame(size: int = 400, year: int = 2020) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(
        {
            "datetime": pd.to_datetime(f"{year}-03-01 10:00:00")
            + pd.to_timedelta(rng.integers(0, 200, size), unit="D"),
            "injury_level": rng.integers(0, 3, size),
            "severity": "Тяжёлый",
            "lat": rng.normal(55.76, 0.01, size),
            "lon": rng.normal(37.61, 0.01, size),
            "region_group": "Москва",
            "district": "Тверской",
            "address": "г Москва, ул А, 1",
            "category": "Столкновение",
            "light": "Светлое время суток",
            "participants_count": 2,
            "vehicles_count": 1,
            "experience_codes_count": 0,
        }
    )
    for column in ["weather", "road_conditions", "nearby", "participant_categories"]:
        frame[column] = [["а"] for _ in range(size)]
    for column, value in [("vehicle_year_min", 2010), ("vehicle_year_max", 2012),
                          ("driving_experience_min_raw", 5), ("driving_experience_max_raw", 7),
                          ("driving_experience_min", 5), ("driving_experience_max", 7)]:
        frame[column] = pd.array([value] * size, dtype="Int64")

    # 0: нули; 1: заглушка; 2: переставлены; 3: код стажа; 4: невозможные годы; 5: ноль участников
    frame.loc[0, ["lat", "lon"]] = [0.0, 0.0]
    frame.loc[1, ["lat", "lon"]] = [55.0, 37.0]
    frame.loc[2, ["lat", "lon"]] = [37.61, 55.76]
    frame.loc[3, "driving_experience_max_raw"] = 99
    frame.loc[3, "experience_codes_count"] = 1
    frame.loc[3, "driving_experience_max"] = pd.NA
    frame.loc[4, "vehicle_year_min"] = 1
    frame.loc[4, "vehicle_year_max"] = 2030
    frame.loc[5, "participants_count"] = 0
    return frame


def test_bad_coordinates_become_missing_and_swaps_are_fixed():
    clean = clean_frame(raw_frame())
    assert clean.geo_repair.iloc[:3].tolist() == ["unknown", "unknown", "swapped"]
    assert clean.lat.iloc[:2].isna().all()
    assert clean.lon.iloc[:2].isna().all()
    assert clean.lat.iloc[2] == pytest.approx(55.76)
    assert clean.lon.iloc[2] == pytest.approx(37.61)


def test_clean_table_has_no_codes_or_impossible_values():
    clean = clean_frame(raw_frame())
    assert pd.isna(clean.driving_experience_max.iloc[3])
    assert clean.experience_codes_count.iloc[3] == 1
    assert pd.isna(clean.vehicle_year_min.iloc[4])
    assert pd.isna(clean.vehicle_year_max.iloc[4])
    assert pd.isna(clean.participants_count.iloc[5])
    assert not {"driving_experience_min_raw", "driving_experience_max_raw"} & set(clean.columns)


def test_cleaning_keeps_rows_types_and_input():
    frame = raw_frame()
    before = frame.copy()
    clean = clean_frame(frame)
    pd.testing.assert_frame_equal(frame, before)
    assert len(clean) == len(frame)
    for column in ["vehicle_year_min", "vehicle_year_max", "driving_experience_min",
                   "driving_experience_max", "participants_count"]:
        assert str(clean[column].dtype) in {"Int64", "int64"}, column


def test_district_centres_use_train_years_only():
    train = raw_frame()
    # в 2023 году тот же район "переезжает": это не должно влиять на проверку перестановки
    later = raw_frame(year=2023).assign(lat=56.5, lon=39.0)
    clean = clean_frame(pd.concat([train, later], ignore_index=True))
    assert clean.geo_repair.iloc[2] == "swapped"


def test_model_trains_on_cleaned_table(tmp_path):
    path = tmp_path / "clean.parquet"
    clean_frame(raw_frame()).to_parquet(path, index=False)
    table = add_derived(pd.read_parquet(path))
    model = make_baselines()["hist_gb"].fit(table[MODEL_COLUMNS], table[TARGET])
    assert model.predict_proba(table[MODEL_COLUMNS]).shape == (len(table), 3)


def test_clean_table_has_no_severity_because_it_reveals_the_target():
    clean = clean_frame(raw_frame())
    assert "severity" not in clean.columns
    assert "injury_level" in clean.columns
