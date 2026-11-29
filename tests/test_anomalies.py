import numpy as np
import pandas as pd
import pytest

from analysis.anomalies import (
    call_time_flags,
    fit_thresholds,
    ml_flags,
    stat_flags,
)
from analysis.experiment import fix_values, run_experiment
from prep.coords import fit_district_centers, repair_coordinates
from training.features import add_derived


def make_frame(size: int, seed: int, year: int = 2020) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(
        {
            "datetime": pd.to_datetime(f"{year}-01-01 00:30:00")
            + pd.to_timedelta(rng.integers(0, 24 * 300, size), unit="h"),
            "injury_level": rng.choice([0, 1, 2], size, p=[0.5, 0.3, 0.2]),
            "lat": rng.normal(55.7, 0.2, size),
            "lon": rng.normal(37.6, 0.2, size),
            "region_group": rng.choice(["Москва", "Московская область"], size),
            "district": rng.choice(["Тверской", "Химки"], size),
            "category": rng.choice(["Столкновение", "Наезд на пешехода"], size),
            "light": rng.choice(["Светлое время суток", "Сумерки"], size),
            "participants_count": rng.integers(1, 5, size),
            "vehicles_count": rng.integers(1, 3, size),
            "driving_experience_max_raw": rng.integers(1, 40, size).astype(float),
            "driving_experience_min_raw": rng.integers(1, 40, size).astype(float),
            "driving_experience_min": rng.integers(1, 40, size).astype(float),
            "driving_experience_max": rng.integers(1, 40, size).astype(float),
            "vehicle_year_min": rng.integers(2000, 2019, size).astype(float),
            "vehicle_year_max": rng.integers(2000, 2019, size).astype(float),
        }
    )
    for column in ["weather", "road_conditions", "nearby", "participant_categories"]:
        frame[column] = [["а"] if flag else ["б"] for flag in rng.integers(0, 2, size)]
    return add_derived(frame)


@pytest.fixture
def geo_frame():
    """Строки: норма, (0, 0), без координат, Санкт-Петербург."""
    frame = make_frame(4, seed=1)
    frame["lat"] = [55.75, 0.0, np.nan, 59.94]
    frame["lon"] = [37.62, 0.0, np.nan, 30.31]
    return frame


def test_geo_flags(geo_frame):
    flags = stat_flags(geo_frame, fit_thresholds(geo_frame))
    assert flags.geo_missing_or_zero.tolist() == [False, True, True, False]
    assert flags.geo_outside.tolist() == [False, False, False, True]


def test_value_rules():
    frame = make_frame(4, seed=2)
    frame["vehicle_year_max"] = [2020.0, 2021.0, np.nan, 2000.0]
    frame["driving_experience_max_raw"] = [80.0, 95.0, np.nan, 5.0]
    frame["participants_count"] = [1, 2, 0, 3]
    frame.loc[0, "datetime"] = pd.Timestamp("2020-05-05 00:00:00")
    flags = stat_flags(frame, fit_thresholds(frame))
    assert flags.vehicle_year_impossible.tolist() == [False, True, False, False]
    assert flags.experience_impossible.tolist() == [False, True, False, False]
    assert flags.count_impossible.tolist() == [False, False, True, False]
    assert flags.time_suspicious.tolist() == [True, False, False, False]


def test_thresholds_come_from_train_only():
    train = make_frame(500, seed=3)
    other = make_frame(500, seed=4).assign(participants_count=40)
    flags = stat_flags(other, fit_thresholds(train))
    assert flags.iqr.all()
    assert flags.zscore.all()


def test_fix_values_does_not_mutate(geo_frame):
    before = geo_frame.copy()
    flags = stat_flags(geo_frame, fit_thresholds(geo_frame))
    fix_values(geo_frame, flags, fit_district_centers(make_frame(50, seed=11)))
    pd.testing.assert_frame_equal(geo_frame, before)


def test_ml_flags_shapes_share_and_far_point():
    train = make_frame(2000, seed=5)
    other = make_frame(200, seed=6)
    other.iloc[0, other.columns.get_loc("participants_count")] = 60
    other.iloc[0, other.columns.get_loc("vehicles_count")] = 30
    # дальний угол прямоугольника: настоящая точка, исправление координат её не меняет
    other.iloc[0, other.columns.get_loc("lat")] = 56.95
    other.iloc[0, other.columns.get_loc("lon")] = 40.25
    on_train, on_other = ml_flags(train, other)
    assert on_train.index.equals(train.index)
    assert on_other.index.equals(other.index)
    assert on_train.dtype == bool and on_other.dtype == bool
    assert 0 < on_train.mean() < 0.05
    assert on_other.iloc[0]


def test_experiment_keeps_validation_whole():
    train = make_frame(600, seed=7)
    valid = make_frame(200, seed=8, year=2023)
    thresholds = fit_thresholds(train)
    stat_train, stat_valid = stat_flags(train, thresholds), stat_flags(valid, thresholds)
    mask_train = pd.Series(np.arange(len(train)) < 50, index=train.index)
    mask_valid = pd.Series(np.arange(len(valid)) < 10, index=valid.index)
    result = run_experiment(
        train,
        valid,
        stat_train,
        stat_valid,
        {"stat": (mask_train, mask_valid), "ml": (mask_train, mask_valid)},
        model_name="logreg",
    )
    assert result.n_valid.unique().tolist() == [200]
    assert result.variant.tolist() == [
        "as_is", "fix", "stat_drop_train", "stat_flag", "ml_drop_train", "ml_flag"
    ]
    by_variant = result.set_index("variant")
    assert by_variant.loc["stat_drop_train", "n_train"] == 550
    assert by_variant.loc["stat_flag", "n_train"] == 600
    assert {"pr_auc_mean", "pr_auc_severe", "pr_auc_fatal", "recall_fatal_at_10"} <= set(result.columns)


def test_ancient_vehicle_year_is_impossible_and_fixed():
    frame = make_frame(3, seed=9)
    frame["vehicle_year_min"] = [1.0, 2010.0, 1966.0]
    frame["vehicle_year_max"] = [2012.0, 2012.0, 2012.0]
    flags = stat_flags(frame, fit_thresholds(frame))
    assert flags.vehicle_year_impossible.tolist() == [True, False, False]
    fixed = fix_values(frame, flags, fit_district_centers(frame))
    assert pd.isna(fixed.vehicle_year_min.iloc[0])
    assert fixed.vehicle_year_max.iloc[0] == 2012


@pytest.fixture
def centers():
    train = pd.DataFrame(
        {
            "region_group": ["Москва"] * 4,
            "district": ["Тверской", "Тверской", "Тверской", "Москва"],
            "lat": [55.76, 55.77, 0.0, 55.70],
            "lon": [37.60, 37.62, 0.0, 37.50],
        }
    )
    return fit_district_centers(train)


def test_district_centers_skip_bad_points_and_region_wide_district(centers):
    assert centers.index.tolist() == [("Москва", "Тверской")]
    assert centers.loc[("Москва", "Тверской"), "lat"] == pytest.approx(55.765)


def test_repair_coordinates_cases(centers):
    broken = pd.DataFrame(
        {
            "region_group": ["Москва"] * 5,
            "district": ["Тверской", "Тверской", "Тверской", "Москва", "Незнакомый"],
            "lat": [55.75, 37.62, 0.0, np.nan, 59.9],
            "lon": [37.61, 55.75, 0.0, np.nan, 30.3],
        }
    )
    fixed = repair_coordinates(broken, centers)
    # без найденного адреса координаты не выдумываются: центр района не подставляется
    assert fixed.geo_repair.tolist() == ["ok", "swapped", "unknown", "unknown", "unknown"]
    assert fixed.lat.iloc[:2].tolist() == pytest.approx([55.75, 55.75])
    assert fixed.lon.iloc[:2].tolist() == pytest.approx([37.61, 37.62])
    assert fixed.lat.iloc[2:].isna().all()
    assert fixed.lon.iloc[2:].isna().all()
    assert broken.lat.iloc[1] == 37.62


def test_fix_values_keeps_experience_columns(centers):
    frame = make_frame(2, seed=12)
    frame["driving_experience_max_raw"] = [99.0, 20.0]
    frame["driving_experience_max"] = [12.0, 20.0]
    fixed = fix_values(frame, stat_flags(frame, fit_thresholds(frame)), centers)
    assert fixed.driving_experience_max.tolist() == [12.0, 20.0]
    assert fixed.driving_experience_max_raw.tolist() == [99.0, 20.0]


def test_thresholds_ignore_experience_codes_and_ancient_years():
    clean = make_frame(500, seed=13)
    dirty = clean.copy()
    dirty.loc[dirty.index[:50], "driving_experience_max_raw"] = 99.0
    dirty.loc[dirty.index[:50], "driving_experience_max"] = np.nan
    dirty.loc[dirty.index[50:60], "vehicle_year_min"] = 1.0
    limits = fit_thresholds(dirty)
    assert limits["driving_experience_max"]["mean"] < 25
    assert limits["vehicle_year_min"]["std"] < 10
    flags = stat_flags(dirty, limits)
    assert flags.experience_impossible.sum() == 50
    assert not flags.zscore.iloc[:50].all()


def test_whole_degree_point_is_placeholder():
    frame = make_frame(3, seed=14)
    frame["lat"] = [55.0, 55.0, 37.0]
    frame["lon"] = [37.0, 37.5, 55.0]
    flags = stat_flags(frame, fit_thresholds(frame))
    assert flags.geo_placeholder.tolist() == [True, False, True]
    assert flags.geo_outside.tolist() == [False, False, False]


def test_repair_replaces_placeholders_and_rejects_far_swaps(centers):
    broken = pd.DataFrame(
        {
            "region_group": ["Москва"] * 4,
            "district": ["Тверской", "Тверской", "Тверской", "Незнакомый"],
            # заглушка; переставленная заглушка; перестановка далеко от района; заглушка без центра
            "lat": [55.0, 37.0, 39.50, 55.0],
            "lon": [37.0, 55.0, 55.75, 37.0],
        }
    )
    fixed = repair_coordinates(broken, centers)
    assert fixed.geo_repair.tolist() == ["unknown"] * 4
    assert fixed.lat.isna().all()


def test_district_centers_ignore_placeholders():
    train = pd.DataFrame(
        {
            "region_group": ["Москва"] * 3,
            "district": ["Тверской"] * 3,
            "lat": [55.0, 55.0, 55.76],
            "lon": [37.0, 37.0, 37.60],
        }
    )
    assert fit_district_centers(train).loc[("Москва", "Тверской"), "lat"] == pytest.approx(55.76)


def test_ml_detectors_see_repaired_coordinates():
    """Грубые гео-ошибки ловят правила; ML не должен отмечать строку только из-за них."""
    train = make_frame(2000, seed=15)
    train.loc[train.index[:5], ["lat", "lon"]] = 0.0
    other = make_frame(50, seed=16)
    typical = train.iloc[100].copy()
    for column in ["participants_count", "vehicles_count", "driving_experience_max", "vehicle_year_min"]:
        typical[column] = train[column].median()
    other.iloc[0] = typical
    other.iloc[0, other.columns.get_loc("lat")] = 0.0
    other.iloc[0, other.columns.get_loc("lon")] = 0.0
    _, on_other = ml_flags(train, other)
    assert not on_other.iloc[0]


def test_ml_flags_ignore_paperwork_fields():
    train = make_frame(1000, seed=17)
    other = make_frame(100, seed=18)
    changed = other.assign(vehicle_year_min=1950.0, driving_experience_max=70.0)
    first = ml_flags(train, other)[1]
    second = ml_flags(train, changed)[1]
    pd.testing.assert_series_equal(first, second)


def test_call_time_flags_ignore_paperwork_fields():
    frame = make_frame(500, seed=19)
    limits = fit_thresholds(frame)
    row = frame.index[0]
    paperwork = frame.copy()
    paperwork.loc[row, "driving_experience_max_raw"] = 99.0
    paperwork.loc[row, "vehicle_year_min"] = 1.0
    pd.testing.assert_series_equal(call_time_flags(paperwork, limits), call_time_flags(frame, limits))
    crowded = frame.copy()
    crowded.loc[row, "participants_count"] = 40
    assert call_time_flags(crowded, limits).loc[row]


def test_experiment_can_skip_flag_variant():
    train = make_frame(600, seed=20)
    valid = make_frame(200, seed=21, year=2023)
    limits = fit_thresholds(train)
    mask = (pd.Series(np.arange(600) < 40, index=train.index),
            pd.Series(np.arange(200) < 10, index=valid.index))
    result = run_experiment(
        train, valid, stat_flags(train, limits), stat_flags(valid, limits),
        {"paper": mask, "call": mask}, model_name="logreg", drop_only=("paper",),
    )
    assert result.variant.tolist() == ["as_is", "fix", "paper_drop_train", "call_drop_train", "call_flag"]


def test_repair_uses_geocoded_point_only_when_plausible(centers):
    broken = pd.DataFrame(
        {
            "region_group": ["Москва"] * 4,
            "district": ["Тверской"] * 4,
            "address": ["рядом", "далеко", "не найден", None],
            "lat": [0.0] * 4,
            "lon": [0.0] * 4,
        }
    )
    geocoded = pd.DataFrame(
        {
            "region_group": ["Москва"] * 3,
            "address": ["рядом", "далеко", "не найден"],
            "lat": [55.77, 56.50, np.nan],
            "lon": [37.62, 39.00, np.nan],
            "status": ["found", "found", "not_found"],
        }
    )
    fixed = repair_coordinates(broken, centers, geocoded)
    assert fixed.geo_repair.tolist() == ["geocoded", "unknown", "unknown", "unknown"]
    assert fixed.lat.iloc[0] == pytest.approx(55.77)
    assert fixed.lat.iloc[1:].isna().all()
    assert fixed.index.equals(broken.index)


def as_nullable_integers(frame: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "driving_experience_min_raw", "driving_experience_max_raw", "driving_experience_min",
        "driving_experience_max", "vehicle_year_min", "vehicle_year_max",
    ]
    return frame.astype({column: "Int64" for column in columns})


@pytest.fixture
def frames_with_gaps():
    """Одни и те же данные с пропусками: дробные колонки и целые Int64."""
    floats = make_frame(600, seed=30)
    floats.loc[floats.index[:20], ["driving_experience_min_raw", "driving_experience_max_raw",
                                   "driving_experience_min", "driving_experience_max"]] = np.nan
    floats.loc[floats.index[20:40], ["vehicle_year_min", "vehicle_year_max"]] = np.nan
    floats.loc[floats.index[40:45], "driving_experience_max_raw"] = 99.0
    floats.loc[floats.index[45:50], "vehicle_year_min"] = 1.0
    return floats, as_nullable_integers(floats)


def test_rules_work_the_same_with_nullable_integers(frames_with_gaps):
    floats, integers = frames_with_gaps
    thresholds = fit_thresholds(integers)
    flags = stat_flags(integers, thresholds)
    assert set(map(str, flags.dtypes)) == {"bool"}
    pd.testing.assert_frame_equal(flags, stat_flags(floats, fit_thresholds(floats)))
    assert call_time_flags(integers, thresholds).dtype == bool


def test_repairs_and_detectors_work_with_nullable_integers(frames_with_gaps):
    floats, integers = frames_with_gaps
    centers = fit_district_centers(integers)
    fixed = fix_values(integers, stat_flags(integers, fit_thresholds(integers)), centers)
    assert fixed.vehicle_year_min.iloc[45:50].isna().all()
    assert fixed.driving_experience_max.iloc[40:45].notna().all()
    on_ints = ml_flags(integers, integers.iloc[:100])
    on_floats = ml_flags(floats, floats.iloc[:100])
    for first, second in zip(on_ints, on_floats):
        pd.testing.assert_series_equal(first, second)
