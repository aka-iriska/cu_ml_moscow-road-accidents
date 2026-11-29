import argparse
import json
import logging
import re
import time
import urllib.parse
import urllib.request
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from prep.coords import fit_district_centers, repair_coordinates
from prep.raw import REPORTS_DIR
from training.features import add_derived
from training.load import load_dataset
from training.split import split_by_time

logger = logging.getLogger(__name__)

NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"
POLICY_URL = "https://operations.osmfoundation.org/policies/nominatim/"
# сервис требует свой User-Agent; личных данных в нем нет
USER_AGENT = "cu-ml-road-accident-student-project/0.1"
MIN_DELAY_SECONDS = 1.1
CACHE_PATH = REPORTS_DIR / "geocoded_addresses.csv"
CACHE_COLUMNS = ["region_group", "address", "query", "lat", "lon", "status"]

ABBREVIATIONS = {
    "ул": "улица", "пр-кт": "проспект", "пер": "переулок", "б-р": "бульвар",
    "наб": "набережная", "пл": "площадь", "ш": "шоссе", "р-н": "район",
}


def is_road_km(address: str) -> bool:
    """Адрес вида 'трасса, 23 км': геокодер не знает километровые столбы."""
    pattern = r"\d+\s*км\b"
    match = re.search(pattern, address, flags=re.IGNORECASE)

    return bool(match)


def build_query(address: str, region_group: str) -> str:
    """Превращает адрес из данных в запрос для геокодера.

    Убирает 'г ' перед названием города, раскрывает сокращения (ул, ш, пр-кт и другие)
    и добавляет название области, чтобы не найти одноименную улицу в другом регионе.
    """
    stripped = address.strip()
    query = re.sub(r"(^|, )г\.? ", r"\1", stripped)  # убирает "г " перед названием города

    for short, full in ABBREVIATIONS.items():
        escaped = re.escape(short)
        whole_word = rf"(?<![\w-]){escaped}\.?(?![\w-])"
        query = re.sub(whole_word, full, query)

    if region_group == "Московская область":
        query = f"{region_group}, {query}"

    return query


def search_nominatim(query: str) -> list[dict]:
    """Один запрос к Nominatim со своим User-Agent.

    Вызывать напрямую не нужно: паузы и кеш обеспечивает geocode_addresses.
    """
    parameters = {
        "q": query,
        "format": "jsonv2",
        "addressdetails": 1,
        "limit": 1,
        "countrycodes": "ru",
        "accept-language": "ru",
    }
    encoded = urllib.parse.urlencode(parameters)
    url = f"{NOMINATIM_URL}?{encoded}"

    headers = {"User-Agent": USER_AGENT}
    request = urllib.request.Request(url, headers=headers)

    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)


def _pick_point(results: list[dict]) -> tuple[float, float, str]:
    """Координаты берутся, только если найден конкретный дом. Иначе пропуск.

    :returns: Тройку (широта, долгота, статус), статус: found, no_house или not_found.
    """
    if not results:
        return np.nan, np.nan, "not_found"

    best = results[0]
    address_parts = best.get("address", {})

    if not address_parts.get("house_number"):
        return np.nan, np.nan, "no_house"

    lat = float(best["lat"])
    lon = float(best["lon"])

    return lat, lon, "found"


def load_geocoded(path: Path = CACHE_PATH) -> pd.DataFrame | None:
    """Готовая таблица 'адрес -> координаты' или None, если поиск еще не запускали."""
    path = Path(path)
    if not path.exists():
        return None
    return pd.read_csv(path, encoding="utf-8")


def addresses_needing_coordinates(frame: pd.DataFrame, centers: pd.DataFrame) -> pd.DataFrame:
    """Уникальные адреса строк с плохими координатами.

    Берутся только строки, где не помогает перестановка широты и долготы и есть адрес.
    """
    repaired = repair_coordinates(frame, centers)

    unknown = repaired["geo_repair"] == "unknown"
    has_address = repaired["address"].notna()
    need = repaired[unknown & has_address]

    pairs = need[["region_group", "address"]].drop_duplicates()

    return pairs.reset_index(drop=True)


def geocode_addresses(
    items: pd.DataFrame,
    cache_path: Path = CACHE_PATH,
    search: Callable[[str], list[dict]] = search_nominatim,
    sleep: Callable[[float], None] = time.sleep,
    delay: float = MIN_DELAY_SECONDS,
) -> pd.DataFrame:
    """Ищет адреса по одному и сохраняет каждый ответ в кеш.

    Сервис Nominatim (OpenStreetMap) публичный, его правила:
    https://operations.osmfoundation.org/policies/nominatim/

    - не больше одного запроса в секунду, один поток и одна машина;
    - свой User-Agent и кеш: сохраненные адреса, в том числе неудачные, повторно не
      запрашиваются;
    - при любой ошибке сервиса работа останавливается, сделанное остается в кеше;
    - при использовании результатов нужно указывать OpenStreetMap (лицензия ODbL).

    Адреса вида 'N км' не отправляются.

    :param items: таблица с колонками region_group и address.
    :param cache_path: CSV с уже полученными ответами.
    :param search: функция запроса, в тестах подменяется.
    :param sleep: функция паузы, в тестах подменяется.
    :param delay: пауза между запросами в секундах, меньше 1 не бывает.
    :returns: Всю таблицу кеша с колонками CACHE_COLUMNS.
    """
    cached = load_geocoded(cache_path)
    rows = [] if cached is None else cached.to_dict("records")
    done = {(row["region_group"], row["address"]) for row in rows}

    unique_items = items[["region_group", "address"]].drop_duplicates()
    pairs = unique_items.itertuples(index=False)
    todo = [(region, address) for region, address in pairs if (region, address) not in done]
    logger.info(f"Адресов: {len(done)} уже в кеше, {len(todo)} новых")

    requests_sent = 0
    pause = max(delay, 1.0)  # чаще одного запроса в секунду сервис не разрешает

    for number, (region, address) in enumerate(todo, 1):
        query = build_query(address, region)

        if is_road_km(address):
            lat, lon, status = np.nan, np.nan, "road_km"
        else:
            if requests_sent:
                sleep(pause)
            requests_sent += 1

            try:
                results = search(query)
            except Exception as error:
                logger.error(f"Ошибка сервиса на запросе {requests_sent}: {error}. Останавливаюсь")
                raise

            lat, lon, status = _pick_point(results)

        values = (region, address, query, lat, lon, status)
        row = dict(zip(CACHE_COLUMNS, values))
        rows.append(row)

        # кеш сохраняется после каждого ответа, чтобы ничего не запрашивать повторно
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        table = pd.DataFrame(rows, columns=CACHE_COLUMNS)
        table.to_csv(cache_path, index=False, encoding="utf-8")

        if number % 50 == 0 or number == len(todo):
            logger.info(f"Обработано {number} из {len(todo)}, отправлено запросов: {requests_sent}")

    return pd.DataFrame(rows, columns=CACHE_COLUMNS)


def main() -> None:
    """Разовый поиск координат: uv run --directory src python -m prep.geocode [--run].

    Без --run только показывает, сколько адресов уйдет в сервис, и ничего не
    отправляет. Запускать с --run должен человек, который прочитал правила сервиса и
    отвечает за их соблюдение. Сборка данных и ноутбук в интернет не ходят.
    """
    parser = argparse.ArgumentParser(description="Поиск координат по адресам (OpenStreetMap)")
    parser.add_argument("--run", action="store_true", help="отправить запросы в Nominatim")
    arguments = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    frame = add_derived(load_dataset())
    centers = fit_district_centers(split_by_time(frame)[0])
    items = addresses_needing_coordinates(frame, centers)
    road = int(items["address"].map(is_road_km).sum())
    cached = load_geocoded()
    logger.info(
        f"Нужны координаты для {len(items)} адресов: {road} вида 'N км' не отправляются, "
        f"{len(items) - road} можно искать (в кеше всего строк: {0 if cached is None else len(cached)})"
    )
    if not arguments.run:
        minutes = (len(items) - road) * MIN_DELAY_SECONDS / 60
        logger.info(f"Пробный запуск, ничего не отправлено. Займет не меньше {minutes:.0f} мин")
        logger.info(f"Прочитайте правила сервиса: {POLICY_URL}")
        logger.info("Если согласны и отвечаете за их соблюдение: uv run --directory src python -m prep.geocode --run")
        return

    table = geocode_addresses(items)
    for status, count in table["status"].value_counts().items():
        logger.info(f"{status}: {count}")
    logger.info(f"Сохранено: {CACHE_PATH}. Данные (c) участники OpenStreetMap, лицензия ODbL")


if __name__ == "__main__":
    main()
