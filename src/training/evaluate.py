import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from training.features import CATEGORICAL, LISTS, NUMERIC, TARGET, list_encoder

RANDOM_STATE = 42


def recall_at_share(y_true, y_score, share: float = 0.10) -> float:
    """
    Доля положительных, попавших в `share` объектов с наибольшим скором.
    """
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score)
    positives_total = y_true.sum()

    if positives_total == 0:
        return float("nan")

    wanted = int(round(share * len(y_true)))
    top = max(1, wanted)

    scores_descending = np.sort(y_score)[::-1]
    threshold = scores_descending[top - 1]
    above = y_score > threshold
    tied = y_score == threshold

    # из группы с одинаковым скором берется столько мест, сколько осталось
    places_for_tied = top - above.sum()
    found_above = y_true[above].sum()
    found_in_tied = y_true[tied].sum() * places_for_tied / tied.sum()
    found = found_above + found_in_tied

    return float(found / positives_total)


def priority_score(proba) -> np.ndarray:
    """
    Приоритет выезда: ожидаемый класс, то есть p1 + 2 * p2.

    :param proba: Матрица (n, 3) вероятностей классов 0, 1, 2.
    """
    proba = np.asarray(proba)
    return proba[:, 1] + 2 * proba[:, 2]


def _average_precision(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """PR-AUC. Если положительных примеров нет, возвращает NaN."""

    if y_true.sum() == 0:
        return float("nan")

    return float(average_precision_score(y_true, y_score))


def evaluate(y_true, proba) -> dict[str, float]:
    """
    Метрики для трех упорядоченных классов.

    Проверяются два порога: 'классы 1-2' (severe) и 'класс 2' (fatal).
    Главная метрика pr_auc_mean - среднее двух PR-AUC.
    Еще считается, какая доля ДТП каждого порога попала в 10% с наибольшим приоритетом.

    :param y_true: Настоящие классы 0, 1, 2.
    :param proba: Матрица (n, 3) вероятностей в том же порядке.
    :returns: Словарь pr_auc_mean, pr_auc_severe, pr_auc_fatal, recall_severe_at_10,
        recall_fatal_at_10.
    """
    y_true = np.asarray(y_true)
    proba = np.asarray(proba)

    severe = y_true >= 1
    fatal = y_true == 2
    severe_proba = proba[:, 1] + proba[:, 2]
    fatal_proba = proba[:, 2]

    pr_severe = _average_precision(severe, severe_proba)
    pr_fatal = _average_precision(fatal, fatal_proba)
    pr_mean = (pr_severe + pr_fatal) / 2

    priority = priority_score(proba)
    recall_severe = recall_at_share(severe, priority)
    recall_fatal = recall_at_share(fatal, priority)

    return {
        "pr_auc_mean": pr_mean,
        "pr_auc_severe": pr_severe,
        "pr_auc_fatal": pr_fatal,
        "recall_severe_at_10": recall_severe,
        "recall_fatal_at_10": recall_fatal,
    }


def evaluate_by_region(valid: pd.DataFrame, proba) -> pd.DataFrame:
    """Те же метрики по всей выборке и отдельно по каждому региону.

    Нужно потому, что доли классов в Москве и области различаются в разы.

    :param valid: Выборка с колонками region_group и injury_level.
    :param proba: Матрица вероятностей для тех же строк.
    """
    proba = np.asarray(proba)

    # вся выборка и каждый регион отдельно
    all_rows = np.ones(len(valid), dtype=bool)
    masks = {"все": all_rows}
    region_names = sorted(valid["region_group"].unique())

    for region in region_names:
        in_region = valid["region_group"] == region
        masks[region] = in_region.to_numpy()

    targets = valid[TARGET].to_numpy()
    rows = []

    for region, mask in masks.items():
        y_true = targets[mask]
        severe = y_true >= 1
        fatal = y_true == 2

        shares = {
            "region": region,
            "n": int(mask.sum()),
            "severe_share": float(severe.mean()),
            "fatal_share": float(fatal.mean()),
        }
        metrics = evaluate(y_true, proba[mask])
        rows.append(shares | metrics)

    return pd.DataFrame(rows)


def _preprocessing(extra_numeric: tuple[str, ...]) -> ColumnTransformer:
    """Подготовка признаков внутри пайплайна, все настраивается только на train.

    Категории кодируются one-hot, пропуски в числах заполняются медианой, числа
    масштабируются, а списки превращаются во флаги.

    :param extra_numeric: дополнительные числовые колонки, например флаг аномалии.
    """

    fill_missing = SimpleImputer(strategy="constant", fill_value="нет данных")
    one_hot = OneHotEncoder(handle_unknown="ignore", min_frequency=50, sparse_output=False)
    categorical = make_pipeline(fill_missing, one_hot)

    # числа: пропуски медианой и масштабирование
    fill_median = SimpleImputer(strategy="median")
    scale = StandardScaler()
    numeric = make_pipeline(fill_median, scale)
    numeric_columns = NUMERIC + list(extra_numeric)

    steps = [
        ("categorical", categorical, CATEGORICAL),
        ("numeric", numeric, numeric_columns),
    ]

    # списки: флаги 0/1, свой словарь для каждой колонки
    # имя колонки строкой, а не списком: кодировщику нужна одна колонка
    for column in LISTS:
        steps.append((column, list_encoder(), column))

    return ColumnTransformer(steps, sparse_threshold=0)


def make_baselines(extra_numeric: tuple[str, ...] = ()) -> dict[str, Pipeline]:
    """
    Три модели для baseline с настройками по умолчанию.

    - constant отвечает долями классов и служит нижней границей;
    - logreg - логистическая регрессия;
    - hist_gb - градиентный бустинг HistGradientBoostingClassifier.

    :param extra_numeric: Дополнительные числовые колонки, например флаг аномалии.
    :returns: Словарь {имя: Pipeline}. Каждый пайплайн сам готовит признаки.
    """

    models = {
        "constant": DummyClassifier(strategy="prior"),
        "logreg": LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
        "hist_gb": HistGradientBoostingClassifier(random_state=RANDOM_STATE),
    }
    pipelines = {}

    for name, model in models.items():
        preprocessing = _preprocessing(extra_numeric)
        steps = [("preprocessing", preprocessing), ("model", model)]
        pipelines[name] = Pipeline(steps)

    return pipelines
