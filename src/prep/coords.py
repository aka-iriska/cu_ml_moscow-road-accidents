import numpy as np
import pandas as pd

from prep.raw import RAW_FILES


# Прямоугольник вокруг Москвы и Московской области: грубый фильтр, не граница региона.
BBOX = {"lat": (54.2, 57.0), "lon": (35.1, 40.3)}

# Перестановка широты и долготы принимается, только если точка оказалась рядом со своим районом
MAX_SWAP_KM = 30
KM_PER_DEGREE = {"lat": 111, "lon": 63}  # на широте Москвы


def inside_bbox(lat: pd.Series, lon: pd.Series) -> pd.Series:
    """True для точек внутри прямоугольника BBOX. Пропуски дают False."""
    lat_inside = lat.between(*BBOX["lat"])
    lon_inside = lon.between(*BBOX["lon"])

    return lat_inside & lon_inside


def is_placeholder(lat: pd.Series, lon: pd.Series) -> pd.Series:
    """Обе координаты - целые градусы (чаще всего ровно 55, 37). Нули считаются отдельно."""
    whole_degrees = (lat % 1 == 0) & (lon % 1 == 0)
    not_zero = (lat != 0) & (lon != 0)

    return whole_degrees & not_zero


def fit_district_centers(train: pd.DataFrame) -> pd.DataFrame:
    """Медианная точка каждого района по правдоподобным координатам.

    Центры нужны только для проверки других точек, вместо координат они не подставляются.

    :returns: Таблица с индексом (region_group, district) и колонками lat, lon.
    """
    lat, lon = train["lat"], train["lon"]
    inside = inside_bbox(lat, lon)
    placeholder = is_placeholder(lat, lon)

    region_names = RAW_FILES.values()
    whole_region = train["district"].isin(region_names)

    good = train[inside & ~placeholder & ~whole_region]
    by_district = good.groupby(["region_group", "district"])

    return by_district[["lat", "lon"]].median()


def _distance_km(lat: pd.Series, lon: pd.Series, center: pd.DataFrame) -> pd.Series:
    """Приближенное расстояние в километрах до центра района для каждой строки."""
    north_km = (lat - center["lat"]) * KM_PER_DEGREE["lat"]
    east_km = (lon - center["lon"]) * KM_PER_DEGREE["lon"]

    return np.hypot(north_km, east_km)


def _geocoded_points(frame: pd.DataFrame, geocoded: pd.DataFrame | None) -> pd.DataFrame:
    """Для каждой строки frame точка, найденная по ее адресу (или пропуски)."""
    if geocoded is None:
        return pd.DataFrame(np.nan, index=frame.index, columns=["lat", "lon"])

    found = geocoded[geocoded["status"] == "found"]
    found = found.set_index(["region_group", "address"])
    points = found[["lat", "lon"]].astype(float)

    keys = pd.MultiIndex.from_frame(frame[["region_group", "address"]])
    points_by_row = points.reindex(keys)

    return points_by_row.set_axis(frame.index)


def repair_coordinates(
    frame: pd.DataFrame, centers: pd.DataFrame, geocoded: pd.DataFrame | None = None
) -> pd.DataFrame:
    """
    Исправляет координаты.

    Для каждой строки берется первый подходящий вариант:

    - ok - исходная точка внутри прямоугольника и не заглушка, она не меняется;
    - swapped - широта и долгота переставлены местами, меняем их обратно;
    - geocoded - точка, найденная по адресу (таблица из prep.geocode);
    - unknown - достоверной точки нет, координаты становятся NaN.

    :param frame: Выборка с колонками lat, lon, region_group, district (и address, если
        передана таблица geocoded).
    :param centers: Результат fit_district_centers.
    :param geocoded: Таблица найденных по адресам точек или None.
    :returns: Копию frame с новыми lat, lon и колонкой geo_repair. Исходная таблица не меняется.
    """
    fixed = frame.copy()
    lat = frame["lat"].astype(float)
    lon = frame["lon"].astype(float)
    real = ~is_placeholder(lat, lon)

    district_keys = pd.MultiIndex.from_frame(frame[["region_group", "district"]])
    center = centers.reindex(district_keys).set_axis(frame.index)
    has_center = center["lat"].notna()

    def plausible(new_lat: pd.Series, new_lon: pd.Series) -> pd.Series:
        distance = _distance_km(new_lat, new_lon, center)
        near = ~has_center | (distance <= MAX_SWAP_KM)
        inside = inside_bbox(new_lat, new_lon)

        return inside & near

    # что можно взять для каждой строки, по убыванию доверия
    point = _geocoded_points(frame, geocoded)
    ok = real & inside_bbox(lat, lon)
    swapped = real & ~ok & plausible(lon, lat)
    by_address = ~ok & ~swapped & plausible(point["lat"], point["lon"])

    choices = [ok, swapped, by_address]
    new_lats = [lat, lon, point["lat"]]
    new_lons = [lon, lat, point["lon"]]
    statuses = ["ok", "swapped", "geocoded"]

    fixed["lat"] = np.select(choices, new_lats, np.nan)
    fixed["lon"] = np.select(choices, new_lons, np.nan)
    fixed["geo_repair"] = np.select(choices, statuses, "unknown")

    return fixed
