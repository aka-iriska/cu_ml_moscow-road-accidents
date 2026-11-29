import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

from prep.raw import RAW_FILES
from training.features import LEVEL_NAMES, TARGET

REGIONS = list(RAW_FILES.values())
# уровни упорядочены, поэтому цвет один: чем выше класс, тем темнее
LEVEL_COLORS = ["#d9d8d4", "#86b6ef", "#104281"]


def level_shares(data: pd.DataFrame, by: str) -> pd.DataFrame:
    """Доли классов по значениям признака, отдельно в каждом регионе.

    :param data: Таблица с колонками region_group, TARGET и by.
    :param by: Имя признака.
    :returns: Таблицу с индексом (region_group, значение), долями классов 0, 1, 2 в
        процентах и числом строк n.
    """
    shares = pd.crosstab([data.region_group, data[by]], data[TARGET], normalize="index")
    table = shares.reindex(columns=[0, 1, 2], fill_value=0) * 100
    table["n"] = data.groupby(["region_group", by]).size()

    return table


def plot_levels(
    data: pd.DataFrame,
    by: str,
    title: str,
    order: list | None = None,
    horizontal: bool = False,
    min_n: int = 100,
) -> None:
    """График долей классов 1 и 2 по значениям признака и таблица с теми же числами.

    :param data: Таблица с колонками region_group, TARGET и by.
    :param by: Имя признака.
    :param title: Заголовок графика.
    :param order: Порядок значений; без него значения идут по убыванию частоты.
    :param horizontal: Рисовать горизонтальные столбцы (для длинных подписей).
    :param min_n: Значения, у которых в регионе меньше строк, не показываются.
    """
    shares = level_shares(data, by)
    table = shares[shares.n >= min_n]
    if order is None:
        order = list(data[by].value_counts().index)

    height = max(3.6, 0.42 * len(order)) if horizontal else 3.6
    fig, axes = plt.subplots(1, 2, figsize=(12, height), sharex=horizontal, sharey=True)
    positions = np.arange(len(order))

    for ax, region in zip(axes, REGIONS):
        part = table.loc[region].reindex(order)
        draw = ax.barh if horizontal else ax.bar
        stack = {"left" if horizontal else "bottom": part[1]}
        draw(positions, part[1], color=LEVEL_COLORS[1], label=LEVEL_NAMES[1], edgecolor="white")
        draw(positions, part[2], color=LEVEL_COLORS[2], label=LEVEL_NAMES[2], edgecolor="white",
             **stack)
        ax.set_title(region)

        if horizontal:
            ax.set_yticks(positions, order)
            ax.set_xlabel("доля ДТП, %")
            ax.grid(axis="x", alpha=0.3)
            ax.grid(False, axis="y")
        else:
            ax.set_xticks(positions, order)

    if horizontal:
        axes[0].invert_yaxis()
    else:
        axes[0].set_ylabel("доля ДТП, %")

    fig.suptitle(title)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5))
    plt.tight_layout()
    plt.show()

    column_names = {0: "класс 0, %", 1: "класс 1, %", 2: "класс 2, %"}
    numbers = table.rename(columns=column_names).round(1)
    display(numbers.unstack("region_group").reindex(order))
