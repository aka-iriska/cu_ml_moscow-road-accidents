import numpy as np
import pandas as pd
import pytest

from training.evaluate import evaluate, evaluate_by_region, make_baselines, recall_at_share
from training.features import MODEL_COLUMNS, TARGET, add_derived, list_encoder
from training.split import eda_part, split_by_time


def test_model_columns_have_no_forbidden():
    forbidden = {
        "severity", "id", "address", "is_fatal", "year", "scheme", "violations", "roles",
        "male_count", "female_count", "pedestrians_count", "vehicle_categories",
        "vehicle_year_min", "vehicle_year_max", "driving_experience_min_raw",
        "driving_experience_max_raw", "dead_count", "injured_count", "health_status", "injury_level",
        "driving_experience_min", "driving_experience_max", "experience_codes_count",
    }
    assert not forbidden & set(MODEL_COLUMNS)


def test_add_derived_builds_calendar():
    raw = pd.DataFrame({"datetime": pd.to_datetime(["2023-03-06 23:10:00"])})
    out = add_derived(raw)
    assert TARGET == "injury_level"
    assert out[["hour", "weekday", "month", "year"]].iloc[0].tolist() == [23, 0, 3, 2023]
    assert "hour" not in raw.columns


def test_split_years_do_not_overlap():
    frame = add_derived(
        pd.DataFrame(
            {
                "datetime": pd.to_datetime([f"{year}-01-15" for year in range(2015, 2027)]),
            }
        )
    )
    train, valid, test = split_by_time(frame)
    assert set(train.year) == set(range(2015, 2023))
    assert set(valid.year) == {2023}
    assert set(test.year) == {2024, 2025}
    assert set(eda_part(frame).year) == set(range(2015, 2024))


def test_list_encoder_ignores_unseen_and_reads_arrays():
    encoder = list_encoder(min_count=1).fit(pd.Series([np.array(["Ясно", "Ясно"])]))
    out = encoder.transform(pd.Series([np.array(["Град"]), np.array(["Ясно"])]))
    # повтор значения в одной записи дает 1, незнакомое значение пропускается
    assert out.toarray().tolist() == [[0], [1]]
    assert encoder.get_feature_names_out().tolist() == ["Ясно"]


def test_list_encoder_drops_rare_values_by_train_rows():
    train = pd.Series([["Ясно"], ["Ясно"], ["Туман", "Туман"], []])
    encoder = list_encoder(min_count=2).fit(train)
    assert encoder.get_feature_names_out().tolist() == ["Ясно"]


def test_recall_at_share_constant_scores_ignore_order():
    y = np.array([1] * 5 + [0] * 95)
    assert recall_at_share(y, np.zeros(100)) == pytest.approx(0.10)
    assert recall_at_share(y[::-1], np.zeros(100)) == pytest.approx(0.10)


def test_recall_at_share_perfect_ranking():
    y = np.array([1] * 5 + [0] * 95)
    assert recall_at_share(y, y.astype(float)) == pytest.approx(1.0)


def test_recall_at_share_partial_tie_at_cutoff():
    # 5 объектов со скором 1 (1 положительный) и 15 со скором 0.5 (3 положительных);
    # в топ-10 входят первые 5 и треть второй группы: (1 + 3 * 5 / 15) / 4
    y = np.array([1, 0, 0, 0, 0] + [1, 1, 1] + [0] * 12 + [0] * 80)
    score = np.array([1.0] * 5 + [0.5] * 15 + [0.0] * 80)
    assert recall_at_share(y, score) == pytest.approx(0.5)


def test_evaluate_perfect_ordinal_probabilities():
    y = np.array([0, 0, 1, 1, 2, 2])
    result = evaluate(y, np.eye(3)[y])
    assert set(result) == {
        "pr_auc_mean", "pr_auc_severe", "pr_auc_fatal",
        "recall_severe_at_10", "recall_fatal_at_10",
    }
    assert result["pr_auc_severe"] == pytest.approx(1.0)
    assert result["pr_auc_fatal"] == pytest.approx(1.0)
    assert result["pr_auc_mean"] == pytest.approx(1.0)


def test_evaluate_main_metric_is_mean_of_two_thresholds():
    # порог 'смерть' угадан идеально, порог 'госпитализация и выше' - константой
    y = np.array([0] * 50 + [1] * 30 + [2] * 20)
    proba = np.zeros((100, 3))
    proba[:, 2] = (y == 2) * 0.5
    proba[:, 1] = 0.5 - proba[:, 2]
    proba[:, 0] = 0.5
    result = evaluate(y, proba)
    assert result["pr_auc_fatal"] == pytest.approx(1.0)
    assert result["pr_auc_severe"] == pytest.approx(0.5)
    assert result["pr_auc_mean"] == pytest.approx(0.75)


def test_priority_puts_death_above_hospital():
    # 20 объектов, в топ-10% входят два: приоритет p1 + 2 * p2
    y = np.array([2, 2] + [1] * 8 + [0] * 10)
    proba = np.array([[0.4, 0.0, 0.6]] * 2 + [[0.1, 0.9, 0.0]] * 8 + [[1.0, 0.0, 0.0]] * 10)
    assert evaluate(y, proba)["recall_fatal_at_10"] == pytest.approx(1.0)


@pytest.fixture
def model_frame():
    rng = np.random.default_rng(0)
    size = 300
    frame = pd.DataFrame(
        {
            "datetime": pd.to_datetime("2020-01-01")
            + pd.to_timedelta(rng.integers(0, 24 * 700, size), unit="h"),
            "injury_level": rng.choice([0, 1, 2], size, p=[0.5, 0.3, 0.2]),
            "lat": rng.normal(55.7, 0.2, size),
            "lon": rng.normal(37.6, 0.2, size),
            "region_group": rng.choice(["Москва", "Московская область"], size),
            "district": rng.choice(["Тверской", "Химки"], size),
            "category": rng.choice(["Столкновение", "Наезд на пешехода"], size),
            "light": rng.choice(["Светлое время суток", "Сумерки"], size),
            "participants_count": rng.integers(1, 5, size),
            "vehicles_count": rng.integers(1, 3, size),
        }
    )
    for column in ["weather", "road_conditions", "nearby", "participant_categories"]:
        frame[column] = [["а"] if flag else ["б"] for flag in rng.integers(0, 2, size)]
    frame.loc[0, "lat"] = np.nan
    return add_derived(frame)


@pytest.mark.parametrize("name", ["constant", "logreg", "hist_gb"])
def test_baselines_accept_unseen_values(model_frame, name):
    model = make_baselines()[name].fit(model_frame[MODEL_COLUMNS], model_frame[TARGET])
    unseen = model_frame[MODEL_COLUMNS].assign(district="Новый", category="Новая")
    assert model.predict_proba(unseen).shape == (len(unseen), 3)


def test_baselines_use_extra_numeric_column(model_frame):
    frame = model_frame.assign(is_anomaly=model_frame[TARGET])
    model = make_baselines(extra_numeric=("is_anomaly",))["hist_gb"]
    columns = MODEL_COLUMNS + ["is_anomaly"]
    model.fit(frame[columns], frame[TARGET])
    assert evaluate(frame[TARGET], model.predict_proba(frame[columns]))["pr_auc_mean"] > 0.95


def test_evaluate_by_region_reports_all_and_each_region(model_frame):
    proba = np.random.default_rng(1).dirichlet(np.ones(3), len(model_frame))
    table = evaluate_by_region(model_frame, proba)
    assert table["region"].tolist() == ["все", "Москва", "Московская область"]
    assert table["n"].iloc[0] == table["n"].iloc[1:].sum()
    assert {"severe_share", "fatal_share", "pr_auc_mean"} <= set(table.columns)


def test_recall_at_share_small_sample_takes_at_least_one():
    assert recall_at_share([1, 0, 0, 0], [0.1, 0.9, 0.8, 0.7]) == 0.0
    assert recall_at_share([0, 1, 0, 0], [0.1, 0.9, 0.8, 0.7]) == 1.0


def test_recall_at_share_without_positives_is_nan():
    assert np.isnan(recall_at_share([0, 0, 0], [0.1, 0.2, 0.3]))
