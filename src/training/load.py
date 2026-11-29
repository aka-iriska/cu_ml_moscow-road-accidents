import logging
from pathlib import Path

import pandas as pd


logger = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data"
PARQUET_NAME = "dtp_moscow.parquet"
LOCAL_PARQUET = RAW_DIR / "processed" / PARQUET_NAME

# очищенный датасет на Kaggle; None отключает скачивание
KAGGLE_DATASET: str | None = "dulinaira/moscow-region-road-accidents-2015-2026"
REQUIRED_COLUMNS = ("injury_level", "geo_repair", "experience_codes_count")


def load_dataset(local_path: Path = LOCAL_PARQUET) -> pd.DataFrame:
    """Загружает готовую очищенную таблицу. Сама ничего не обрабатывает.

    Берет локальный parquet, а если его нет, скачивает датасет KAGGLE_DATASET.

    :param local_path: путь к локальному parquet.
    :returns: Очищенную таблицу, собранную командой uv run --directory src python -m prep.build.
    :raises FileNotFoundError: нет локального файла и не задан KAGGLE_DATASET.
    :raises ValueError: файл собран старой версией кода и в нем не хватает колонок.
    """
    local_path = Path(local_path)
    source = "локальный файл"

    if not local_path.exists():
        if KAGGLE_DATASET is None:
            raise FileNotFoundError(
                f"Нет файла {local_path}, а датасет на Kaggle ещё не задан. "
                "Положите geojson в data/ и выполните: uv run --directory src python -m prep.build"
            )
        import kagglehub

        logger.info(f"Локального файла нет, скачиваю датасет Kaggle {KAGGLE_DATASET}")
        source = "Kaggle"
        download_dir = kagglehub.dataset_download(KAGGLE_DATASET)
        local_path = Path(download_dir) / PARQUET_NAME

    frame = pd.read_parquet(local_path)

    # защита от файла, собранного старой версией кода
    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(
            f"Файл {local_path} устарел, нет колонок {missing}. "
            "Пересоберите: uv run --directory src python -m prep.build (и обновите датасет на Kaggle)"
        )

    rows_count, columns_count = frame.shape
    logger.info(
        f"Загружено ({source}): {local_path}, {rows_count} строк, {columns_count} колонок. "
        "Файл только читается, обработки нет"
    )

    return frame
