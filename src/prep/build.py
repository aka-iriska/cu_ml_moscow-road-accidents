import logging

from prep.cleaning import clean_frame
from prep.raw import REPORTS_DIR, build_frame, health_status_by_year
from prep.geocode import load_geocoded
from training.load import LOCAL_PARQUET, RAW_DIR

logger = logging.getLogger("prep.build")


def main() -> None:
    """Сборка очищенного parquet: uv run --directory src python -m prep.build.

    Читает geojson из data/, очищает таблицу и сохраняет parquet. Еще обновляет
    reports/health_status_by_year.csv.
    """
    log_format = "%(asctime)s %(levelname)s %(name)s: %(message)s"
    logging.basicConfig(level=logging.INFO, format=log_format)

    # в parquet попадает только очищенная таблица; разбор аномалий делается в ноутбуке
    raw_frame = build_frame(RAW_DIR)
    geocoded = load_geocoded()
    frame = clean_frame(raw_frame, geocoded)

    LOCAL_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(LOCAL_PARQUET, index=False)
    size_mb = LOCAL_PARQUET.stat().st_size / 1e6
    logger.info(f"Parquet записан: {size_mb:.1f} МБ")

    # агрегат для проверки скачка разметки
    REPORTS_DIR.mkdir(exist_ok=True)
    report_path = REPORTS_DIR / "health_status_by_year.csv"
    health = health_status_by_year(RAW_DIR)
    health.to_csv(report_path, index=False, encoding="utf-8")

    unique_ids = frame["id"].nunique()
    logger.info(f"Уникальных id: {unique_ids} из {len(frame)} строк")

    region_counts = frame["region_group"].value_counts()
    for region, count in region_counts.items():
        logger.info(f"{region}: {count} ДТП")

    logger.info(f"Сохранено: {LOCAL_PARQUET} и {report_path}")


if __name__ == "__main__":
    main()
