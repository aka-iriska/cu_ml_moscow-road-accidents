import pandas as pd
import pytest

from prep.geocode import (
    MIN_DELAY_SECONDS,
    USER_AGENT,
    addresses_needing_coordinates,
    build_query,
    geocode_addresses,
    is_road_km,
    load_geocoded,
)

HOUSE = [{"lat": "55.75", "lon": "37.60", "address": {"house_number": "10"}}]
STREET_ONLY = [{"lat": "55.70", "lon": "37.50", "address": {"road": "улица"}}]


class FakeSearch:
    def __init__(self, answers):
        self.answers, self.queries = answers, []

    def __call__(self, query):
        self.queries.append(query)
        for part, answer in self.answers.items():
            if part in query:
                if isinstance(answer, Exception):
                    raise answer
                return answer
        return []


def items(*addresses, region="Москва"):
    return pd.DataFrame({"region_group": [region] * len(addresses), "address": list(addresses)})


@pytest.mark.parametrize(
    "address, expected",
    [
        ("г Москва, ш Ленинградское, 23 км", True),
        ("Чеховский р-н, ЧЕХОВ-КРЕСТЫ, 1км", True),
        ("г Москва, ул Братиславская, 10", False),
    ],
)
def test_is_road_km(address, expected):
    assert is_road_km(address) is expected


def test_build_query_expands_abbreviations():
    assert build_query("г Москва, ул Братиславская, 10", "Москва") == "Москва, улица Братиславская, 10"
    assert build_query("г Химки, пр-кт Мира, 5", "Московская область") == (
        "Московская область, Химки, проспект Мира, 5"
    )


def test_policy_limits():
    assert MIN_DELAY_SECONDS >= 1.0
    assert "python" not in USER_AGENT.lower()
    assert "@" not in USER_AGENT


def test_only_house_level_result_gives_coordinates(tmp_path):
    search = FakeSearch({"Братиславская": HOUSE, "Заревый": STREET_ONLY})
    table = geocode_addresses(
        items("г Москва, ул Братиславская, 10", "г Москва, проезд Заревый, 10",
              "г Москва, ул Неизвестная, 1"),
        tmp_path / "cache.csv", search=search, sleep=lambda seconds: None,
    ).set_index("address")
    assert table.status.tolist() == ["found", "no_house", "not_found"]
    assert table.lat.iloc[0] == pytest.approx(55.75)
    assert table.lat.iloc[1:].isna().all()
    assert table.lon.iloc[1:].isna().all()


def test_road_km_is_not_sent(tmp_path):
    search = FakeSearch({})
    table = geocode_addresses(
        items("г Москва, ш Ленинградское, 23 км"), tmp_path / "cache.csv",
        search=search, sleep=lambda seconds: None,
    )
    assert search.queries == []
    assert table.status.tolist() == ["road_km"]


def test_cached_addresses_are_not_requested_again(tmp_path):
    cache = tmp_path / "cache.csv"
    data = items("г Москва, ул Братиславская, 10", "г Москва, ул Братиславская, 10",
                 "г Москва, ул Неизвестная, 1")
    first = FakeSearch({"Братиславская": HOUSE})
    geocode_addresses(data, cache, search=first, sleep=lambda seconds: None)
    assert len(first.queries) == 2
    second = FakeSearch({})
    table = geocode_addresses(data, cache, search=second, sleep=lambda seconds: None)
    assert second.queries == []
    assert sorted(table.status) == ["found", "not_found"]


def test_waits_between_requests(tmp_path):
    pauses = []
    geocode_addresses(
        items("г Москва, ул А, 1", "г Москва, ул Б, 2", "г Москва, ул В, 3"),
        tmp_path / "cache.csv", search=FakeSearch({}), sleep=pauses.append,
    )
    assert len(pauses) == 2
    assert min(pauses) >= 1.0


def test_stops_on_service_error_and_keeps_progress(tmp_path):
    cache = tmp_path / "cache.csv"
    search = FakeSearch({"Б,": OSError("HTTP Error 429")})
    with pytest.raises(OSError):
        geocode_addresses(
            items("г Москва, ул А, 1", "г Москва, ул Б, 2", "г Москва, ул В, 3"),
            cache, search=search, sleep=lambda seconds: None,
        )
    assert len(search.queries) == 2
    assert load_geocoded(cache).address.tolist() == ["г Москва, ул А, 1"]


def test_load_geocoded_without_file(tmp_path):
    assert load_geocoded(tmp_path / "missing.csv") is None


def test_addresses_needing_coordinates_skips_good_and_swapped_rows():
    centers = pd.DataFrame(
        {"lat": [55.76], "lon": [37.61]},
        index=pd.MultiIndex.from_tuples([("Москва", "Тверской")], names=["region_group", "district"]),
    )
    frame = pd.DataFrame(
        {
            "region_group": ["Москва"] * 5,
            "district": ["Тверской"] * 5,
            "lat": [55.75, 37.61, 55.0, 0.0, 0.0],
            "lon": [37.60, 55.75, 37.0, 0.0, 0.0],
            "address": ["хороший", "переставлен", "заглушка", "заглушка", None],
        }
    )
    result = addresses_needing_coordinates(frame, centers)
    assert result.address.tolist() == ["заглушка"]
