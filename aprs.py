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

"""Where the roster's stations are, from aprs.fi, for the dashboard map.

On an event net the log says *who* spoke; a map says where they are, which is
what net control actually dispatches on -- the nearest SAG to a rider down.

Everything here follows aprs.fi's API terms (https://aprs.fi/page/api), which
are specific and worth keeping:

- **Only on demand.** "The application may only request data when it is
  actively needed by the end-user," and not "every minute on the background".
  So nothing polls. A dashboard with the map open asks; `Positions.get` answers
  from cache when it can and fetches when the cache is older than `refresh_s`.
  With the map closed, aprs.fi hears nothing from this app at all.
- **Shared, not per viewer.** Five phones looking at the map cost the same one
  fetch per refresh as one phone.
- **Batched.** Up to 20 names per request; the limit is on requests, not names.
- **The key stays on the server.** It never reaches the browser.
- **Not archived.** "Do not preload, pre-cache, or collect data ... for
  archival purposes." Positions live in memory and are never written to disk.
- **Backs off on failure**, exponentially, with a short request timeout.
- **Credited.** The map links to aprs.fi as the source (static/app.js).

aprs.fi has no wildcard search, so a callsign has to be asked for with each
SSID it might be beaconing under. The defaults cover the common ones; a roster
`aprs` column names them exactly where that is known.
"""

from __future__ import annotations

import json
import logging
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

from callsign_match import RosterEntry

log = logging.getLogger(__name__)

API_URL = "https://api.aprs.fi/api/get"
BATCH = 20
"""aprs.fi's maximum names per request."""
TIMEOUT_S = 8.0
"""aprs.fi asks for timeouts of "a few seconds"."""
MAX_BACKOFF_S = 1800.0


def _float(value) -> float | None:
    """aprs.fi sends numbers as strings, and omits what it does not know."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


@dataclass
class Positions:
    """Cached station positions, fetched from aprs.fi when a viewer asks."""

    api_key: str
    roster: list[RosterEntry]
    refresh_s: float = 120.0
    ssids: list[str] = field(default_factory=lambda: ["", "-1", "-5", "-7", "-8", "-9", "-10"])
    max_age_s: float = 7200.0
    user_agent: str = "netcontroller/0.1 (+https://github.com/shnikees/netcontroller)"
    fetch: object | None = None
    """Injected for tests: a callable taking a list of names and returning the
    decoded aprs.fi response. Defaults to a real HTTPS request."""

    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)
    _stations: list[dict] = field(default_factory=list, init=False, repr=False)
    _fetched_at: float = field(default=0.0, init=False, repr=False)
    _next_attempt: float = field(default=0.0, init=False, repr=False)
    _failures: int = field(default=0, init=False, repr=False)
    _error: str = field(default="", init=False, repr=False)

    # -- which names to ask for ---------------------------------------------

    def names(self) -> dict[str, RosterEntry]:
        """Every APRS name to query, mapped to the roster entry it belongs to."""
        wanted: dict[str, RosterEntry] = {}
        for entry in self.roster:
            if (entry.aprs or "").strip() == "-":
                continue  # known not to be on APRS: asking costs aprs.fi a lookup for nothing
            exact = [n.strip().upper() for n in (entry.aprs or "").split("|") if n.strip()]
            for name in exact or [f"{entry.callsign}{ssid}" for ssid in self.ssids]:
                wanted.setdefault(name, entry)
        return wanted

    # -- the one public call ------------------------------------------------

    def get(self) -> dict:
        """Current positions, refreshing from aprs.fi if the cache is stale.

        Never raises: a failed fetch keeps the last good positions on the map
        and reports the error beside them, because a map that empties itself
        when the internet blinks is worse than one that says it is behind.
        """
        with self._lock:
            now = time.time()
            if now - self._fetched_at >= self.refresh_s and now >= self._next_attempt:
                self._refresh(now)
            return {
                "enabled": True,
                "refresh_s": self.refresh_s,
                # How many stations the map is looking for: not the whole
                # roster when some are marked "-" (not on APRS).
                "tracked": sum(1 for e in self.roster if (e.aprs or "").strip() != "-"),
                "updated": self._fetched_at or None,
                "error": self._error,
                "stations": list(self._stations),
            }

    # -- internals ------------------------------------------------------------

    def _refresh(self, now: float) -> None:
        wanted = self.names()
        names = list(wanted)
        best: dict[str, dict] = {}
        try:
            for start in range(0, len(names), BATCH):
                response = self._fetch(names[start : start + BATCH])
                if response.get("result") != "ok":
                    raise RuntimeError(response.get("description") or "aprs.fi said no")
                for item in response.get("entries") or []:
                    station = self._station(item, wanted, now)
                    if station is None:
                        continue
                    # Several SSIDs may be beaconing; the most recent wins.
                    previous = best.get(station["callsign"])
                    if previous is None or station["lasttime"] > previous["lasttime"]:
                        best[station["callsign"]] = station
        except Exception as exc:  # network, HTTP, JSON, or an API refusal
            self._failures += 1
            delay = min(MAX_BACKOFF_S, self.refresh_s * 2 ** (self._failures - 1))
            self._next_attempt = now + delay
            self._error = f"aprs.fi: {exc}"
            log.warning(
                "aprs.fi lookup failed (%d in a row), next try in %.0fs: %s",
                self._failures, delay, exc,
            )
            return

        self._stations = sorted(best.values(), key=lambda s: s["callsign"])
        self._fetched_at = now
        self._failures = 0
        self._next_attempt = 0.0
        self._error = ""
        log.info("aprs.fi: %d of %d stations have a position", len(best), len(self.roster))

    def _station(self, item: dict, wanted: dict[str, RosterEntry], now: float) -> dict | None:
        name = str(item.get("name", "")).upper()
        entry = wanted.get(name)
        lat, lng = _float(item.get("lat")), _float(item.get("lng"))
        lasttime = _float(item.get("lasttime")) or _float(item.get("time"))
        if entry is None or lat is None or lng is None or lasttime is None:
            return None
        if now - lasttime > self.max_age_s:
            return None  # an old position shown as current sends help to the wrong place
        return {
            "callsign": entry.callsign,
            "aprs_name": name,
            "tactical": (entry.tactical or "").split("|")[0].strip(),
            "position": entry.position,
            "name": entry.name,
            "lat": lat,
            "lng": lng,
            "lasttime": lasttime,
            "speed_kmh": _float(item.get("speed")),
            "course": _float(item.get("course")),
            "comment": str(item.get("comment", ""))[:120],
        }

    def _fetch(self, names: list[str]) -> dict:
        if self.fetch is not None:
            return self.fetch(names)  # type: ignore[operator]
        query = urllib.parse.urlencode(
            {"name": ",".join(names), "what": "loc", "apikey": self.api_key, "format": "json"}
        )
        request = urllib.request.Request(
            f"{API_URL}?{query}", headers={"User-Agent": self.user_agent}
        )
        with urllib.request.urlopen(request, timeout=TIMEOUT_S) as response:
            return json.load(response)


def from_config(config, roster: list[RosterEntry]) -> Positions | None:
    """A Positions for this config, or None when the map is off or has no key."""
    settings = config.aprs
    if not settings.enabled:
        return None
    if not settings.api_key:
        log.warning(
            "aprs.enabled is on but there is no API key; set NETSTT_APRS_API_KEY. "
            "The map will stay empty."
        )
        return None
    return Positions(
        api_key=settings.api_key,
        roster=roster,
        refresh_s=float(settings.refresh_s),
        ssids=list(settings.ssids),
        max_age_s=float(settings.max_age_min) * 60,
        user_agent=settings.user_agent,
    )


def load_course(path: str) -> dict | None:
    """The course overlay, or None when there is none or it cannot be read.

    A bad file costs the overlay, never the app: the log is what matters on
    race day, and the map is a convenience beside it.
    """
    if not path:
        return None
    try:
        with open(Path(path).expanduser(), encoding="utf-8") as handle:
            course = json.load(handle)
        log.info("Course overlay: %d features from %s", len(course.get("features", [])), path)
        return course
    except (OSError, ValueError) as exc:
        log.warning("Could not load the course overlay %s: %s", path, exc)
        return None
