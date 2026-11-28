# netcontroller -- live speech-to-text and callsign matching for ham radio nets
# Copyright (C) 2026 Michelle Michaels
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU General Public License as published by the Free Software
# Foundation, either version 3 of the License, or (at your option) any later
# version.
#
# This program is distributed in the hope that it will be useful, but WITHOUT
# ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS
# FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License along with
# this program. If not, see <https://www.gnu.org/licenses/>.

"""Tests for the aprs.fi position lookup.

Most of these pin down aprs.fi's terms of use rather than features, because
breaking those is how an API key gets revoked the morning of an event. No test
here talks to aprs.fi: the fetch is replaced by a fake that records requests.
Callsigns are fictional placeholders.
"""

from __future__ import annotations

import time

from aprs import BATCH, Positions, from_config
from callsign_match import RosterEntry
from config import load_config

NOW = time.time()


class FakeAprs:
    """Stands in for aprs.fi: answers from a dict, and counts requests."""

    def __init__(self, positions: dict[str, tuple[float, float, float]], fail: bool = False):
        self.positions = positions
        self.fail = fail
        self.requests: list[list[str]] = []

    def __call__(self, names: list[str]) -> dict:
        self.requests.append(list(names))
        if self.fail:
            return {"result": "fail", "description": "authentication failed: wrong API key"}
        entries = [
            {"name": n, "lat": str(lat), "lng": str(lng), "lasttime": str(int(t)),
             "speed": "12", "comment": "SAG wagon"}
            for n, (lat, lng, t) in self.positions.items() if n in names
        ]
        return {"result": "ok", "found": len(entries), "entries": entries}


def positions(roster, fake, **kwargs) -> Positions:
    return Positions(api_key="test", roster=roster, fetch=fake, **kwargs)


ROSTER = [
    RosterEntry("K7AAA", "Ann", "Area C", tactical="Bike 4"),
    RosterEntry("K7BBB", "Ben", "MED 1", tactical="SAG 2|SAG two"),
    RosterEntry("K7CCC", "Cy", "Start", tactical="Net Control", aprs="K7CCC-12"),
]


def test_a_station_found_under_an_ssid_is_placed_on_the_map() -> None:
    fake = FakeAprs({"K7AAA-9": (47.6, -122.3, NOW - 60)})
    data = positions(ROSTER, fake).get()
    [station] = data["stations"]
    assert station["callsign"] == "K7AAA"
    assert station["aprs_name"] == "K7AAA-9"
    assert station["tactical"] == "Bike 4"
    assert (station["lat"], station["lng"]) == (47.6, -122.3)


def test_the_most_recent_ssid_wins() -> None:
    fake = FakeAprs({
        "K7AAA-7": (47.0, -122.0, NOW - 900),
        "K7AAA-9": (47.6, -122.3, NOW - 60),
    })
    [station] = positions(ROSTER, fake).get()["stations"]
    assert station["aprs_name"] == "K7AAA-9"


def test_an_aprs_column_replaces_the_ssid_guessing() -> None:
    names = positions(ROSTER, FakeAprs({})).names()
    assert [n for n, e in names.items() if e.callsign == "K7CCC"] == ["K7CCC-12"]
    assert "K7AAA-9" in names and "K7AAA" in names


def test_names_are_batched_twenty_to_a_request() -> None:
    """aprs.fi limits requests, not names, so fewer, fuller requests."""
    roster = [RosterEntry(f"K7A{chr(65 + i)}{chr(65 + j)}") for i in range(3) for j in range(4)]
    fake = FakeAprs({})
    positions(roster, fake).get()
    assert all(len(batch) <= BATCH for batch in fake.requests)
    assert len(fake.requests) == -(-len(roster) * 7 // BATCH)  # 7 default SSIDs


def test_nothing_is_fetched_until_somebody_asks() -> None:
    """aprs.fi: data may only be requested when actively needed. Building the
    object -- which happens at startup -- must cost no request."""
    fake = FakeAprs({})
    positions(ROSTER, fake)
    assert fake.requests == []


def test_viewers_share_one_fetch_per_refresh() -> None:
    fake = FakeAprs({"K7AAA-9": (47.6, -122.3, NOW)})
    p = positions(ROSTER, fake, refresh_s=120)
    for _ in range(5):  # five phones opening the map
        p.get()
    assert len(fake.requests) == 1  # all three stations fit in one batch


def test_a_stale_cache_is_refreshed() -> None:
    fake = FakeAprs({"K7AAA-9": (47.6, -122.3, NOW)})
    p = positions(ROSTER, fake, refresh_s=120)
    p.get()
    p._fetched_at -= 121
    p.get()
    assert len(fake.requests) == 2


def test_an_old_position_is_left_off_the_map() -> None:
    """A position from hours ago shown as current sends help to the wrong place."""
    fake = FakeAprs({"K7AAA-9": (47.6, -122.3, NOW - 3 * 3600)})
    assert positions(ROSTER, fake, max_age_s=7200).get()["stations"] == []


def test_a_failure_keeps_the_last_good_positions_and_says_why() -> None:
    fake = FakeAprs({"K7AAA-9": (47.6, -122.3, NOW)})
    p = positions(ROSTER, fake, refresh_s=120)
    p.get()
    fake.fail = True
    p._fetched_at -= 121
    data = p.get()
    assert len(data["stations"]) == 1
    assert "wrong API key" in data["error"]


def test_failures_back_off_rather_than_retrying_every_viewer() -> None:
    fake = FakeAprs({}, fail=True)
    p = positions(ROSTER, fake, refresh_s=120)
    p.get()
    p.get()
    p.get()
    assert len(fake.requests) == 1
    assert p._next_attempt > time.time() + 100


def test_a_network_error_never_reaches_the_caller() -> None:
    def broken(names):
        raise OSError("network is unreachable")

    data = positions(ROSTER, broken).get()
    assert data["stations"] == []
    assert "unreachable" in data["error"]


def test_strings_and_missing_fields_are_tolerated() -> None:
    def odd(names):
        return {"result": "ok", "entries": [
            {"name": "K7AAA-9", "lat": "47.6", "lng": "-122.3", "time": str(int(NOW))},
            {"name": "K7BBB-9", "lat": "", "lng": "-122.3", "lasttime": str(int(NOW))},
            {"name": "NOTOURS-9", "lat": "1", "lng": "2", "lasttime": str(int(NOW))},
        ]}

    [station] = positions(ROSTER, odd).get()["stations"]
    assert station["callsign"] == "K7AAA"
    assert station["speed_kmh"] is None


def test_the_map_is_off_by_default() -> None:
    assert from_config(load_config(None), ROSTER) is None


def test_enabled_without_a_key_stays_off(caplog) -> None:
    config = load_config(None)
    config.aprs.enabled = True
    assert from_config(config, ROSTER) is None
    assert "NETSTT_APRS_API_KEY" in caplog.text


def test_the_key_comes_from_the_environment(monkeypatch) -> None:
    monkeypatch.setenv("NETSTT_APRS_ENABLED", "true")
    monkeypatch.setenv("NETSTT_APRS_API_KEY", "from-env")
    p = from_config(load_config(None), ROSTER)
    assert p is not None and p.api_key == "from-env"


def test_the_endpoint_never_exposes_the_key() -> None:
    from fastapi.testclient import TestClient

    from server import Broadcaster, create_app
    from transcript_store import TranscriptStore

    fake = FakeAprs({"K7AAA-9": (47.6, -122.3, NOW)})
    app = create_app(TranscriptStore(), ROSTER, Broadcaster(),
                     positions=Positions(api_key="SECRET-KEY", roster=ROSTER, fetch=fake))
    client = TestClient(app)
    assert client.get("/api/history").json()["map"] is True
    body = client.get("/api/positions").text
    assert "SECRET-KEY" not in body
    assert '"K7AAA"' in body


def test_the_endpoint_says_disabled_without_positions() -> None:
    from fastapi.testclient import TestClient

    from server import Broadcaster, create_app
    from transcript_store import TranscriptStore

    client = TestClient(create_app(TranscriptStore(), ROSTER, Broadcaster()))
    assert client.get("/api/history").json()["map"] is False
    assert client.get("/api/positions").json() == {"enabled": False, "stations": []}


def test_a_dash_means_not_on_aprs() -> None:
    """Command staff who do not beacon should not cost aprs.fi a lookup."""
    roster = ROSTER + [RosterEntry("K7ZZZ", tactical="Incident Command", aprs="-")]
    names = positions(roster, FakeAprs({})).names()
    assert not any(e.callsign == "K7ZZZ" for e in names.values())
