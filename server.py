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

"""HTTP + WebSocket server for the net control dashboard."""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import config_writer
import settings as settings_registry
from callsign_match import CallsignMatcher, RosterEntry
from feedback import FeedbackLog, record_correction
from health import HealthFleet
from session_writer import SessionWriter
from transcript_store import TranscriptStore

log = logging.getLogger(__name__)
STATIC_DIR = Path(__file__).parent / "static"


class CorrectionRequest(BaseModel):
    entry_id: int
    callsign: str


class ManualRequest(BaseModel):
    callsign: str = ""
    text: str = ""


class TrafficRequest(BaseModel):
    entry_id: int
    cleared: bool = True


class SettingRequest(BaseModel):
    path: str
    value: object


class Broadcaster:
    """Fan-out of new transcript entries to every connected dashboard."""

    def __init__(self) -> None:
        self._clients: set[WebSocket] = set()
        self._lock = asyncio.Lock()

    async def register(self, websocket: WebSocket) -> None:
        await websocket.accept()
        async with self._lock:
            self._clients.add(websocket)

    async def unregister(self, websocket: WebSocket) -> None:
        async with self._lock:
            self._clients.discard(websocket)

    async def broadcast(self, message: dict) -> None:
        async with self._lock:
            clients = list(self._clients)
        for client in clients:
            try:
                await client.send_json(message)
            except Exception:
                # A dead socket is normal (tab closed); drop it and move on.
                await self.unregister(client)


def create_app(
    store: TranscriptStore,
    roster: list[RosterEntry],
    broadcaster: Broadcaster,
    export_dir: str = ".",
    matcher: CallsignMatcher | None = None,
    feedback: FeedbackLog | None = None,
    health: HealthFleet | None = None,
    sources: list[str] | None = None,
    session: SessionWriter | None = None,
    acknowledge_traffic: bool = True,
    config=None,
    on_setting=None,
    config_path: str | None = None,
    positions=None,
    course: dict | None = None,
) -> FastAPI:
    app = FastAPI(title="Ham Net STT")
    by_callsign = {e.callsign: e for e in roster}
    app.state.settings_dirty: set[str] = set()
    app.state.settings_saved = True

    @app.middleware("http")
    async def no_cache(request, call_next):  # noqa: ANN001, ANN202
        """Never let a browser hold a stale dashboard.

        The operator reloads the tab when something looks wrong; serving them
        yesterday's JS at that moment is the worst possible answer.
        """
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        return response

    def script_version() -> int:
        """Changes whenever app.js does. See index() and the ws history."""
        return int((STATIC_DIR / "app.js").stat().st_mtime)

    @app.get("/")
    async def index() -> HTMLResponse:
        """The dashboard, with its script named by version.

        The no_cache middleware already stops a browser caching anything; the
        version is for the other way a page goes stale. A phone kept a tab open
        across a server restart and went on running the old script against the
        new server -- the map counted stations the old way and nothing on
        screen said so. The page now knows which script it is running, and the
        server tells every page that connects which one is current.
        """
        page = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
        page = page.replace('src="/static/app.js"', f'src="/static/app.js?v={script_version()}"')
        return HTMLResponse(page)

    @app.get("/api/history")
    async def history() -> JSONResponse:
        return JSONResponse(
            {
                "entries": store.all(),
                "roster": [
                    {"callsign": e.callsign, "name": e.name, "position": e.position,
                     "tactical": (e.tactical or "").split("|")[0].strip()}
                    for e in roster
                ],
                "check_ins": store.check_ins(),
                "holding_traffic": store.holding_traffic(),
                "acknowledge_traffic": acknowledge_traffic,
                "sources": sources or [],
                # Whether to offer the map. Saying so here, rather than having
                # the page probe /api/positions, keeps a page load from ever
                # costing an aprs.fi lookup.
                "map": positions is not None or course is not None,
            }
        )

    @app.post("/api/correct")
    async def correct(payload: CorrectionRequest) -> JSONResponse:
        """Apply an operator correction, and learn from it.

        Three things happen, in order: the log line is fixed so the display is
        right, the correction is appended to the feedback log, and the matcher
        learns the alias so the *next* transmission from that station matches on
        its own. The alias is what makes this worth clicking twice.
        """
        entry = store.get(payload.entry_id)
        if entry is None:
            return JSONResponse(
                {"error": f"No entry {payload.entry_id}"}, status_code=404
            )
        callsign = payload.callsign.strip().upper()
        if callsign not in by_callsign:
            return JSONResponse(
                {"error": f"{callsign} is not on the roster"}, status_code=400
            )

        was = entry.matched_callsign
        candidate = entry.candidate
        raw_text = entry.raw_text
        station = by_callsign[callsign]
        store.correct(payload.entry_id, callsign, station.name, station.position)

        if feedback is not None:
            record_correction(
                feedback,
                entry_id=payload.entry_id,
                candidate=candidate,
                from_callsign=was,
                to_callsign=callsign,
                raw_text=raw_text,
                confidence=entry.confidence,
                clip_duration=entry.clip_duration,
            )

        learned = False
        if matcher is not None:
            learned = matcher.learn_alias(candidate, callsign)

        # A corrected line is the best possible voice label: a human listened
        # and said whose it was.
        enrol = getattr(app.state, "enrol_voice", None)
        voice_learned = bool(enrol and enrol(payload.entry_id, callsign))
        log.info(
            "Correction: entry %d %s -> %s%s",
            payload.entry_id,
            was or "unmatched",
            callsign,
            f" (learned {candidate} -> {callsign})" if learned else "",
        )

        if session is not None:
            session.record_correction(entry)

        await broadcaster.broadcast(
            {"type": "correction", "entry": entry.to_dict(), "learned": learned}
        )
        return JSONResponse(
            {
                "entry": entry.to_dict(),
                "learned": learned,
                "alias": candidate,
                "voice_learned": voice_learned,
            }
        )

    @app.get("/api/audio/{entry_id}")
    async def entry_audio(entry_id: int):
        """The recording behind one log line, for listening to a garbled one."""
        directory = getattr(session, "audio_dir", None)
        path = directory / f"{entry_id}.wav" if directory is not None else None
        if path is None or not path.is_file():
            return JSONResponse({"error": "No audio for that line"}, status_code=404)
        return FileResponse(path, media_type="audio/wav")

    @app.post("/api/manual")
    async def manual(payload: ManualRequest) -> JSONResponse:
        """A line net control logs by hand: what the radio heard but the
        transcriber missed. Saved and broadcast exactly like a heard one, and
        marked `manual` so the record shows who wrote it."""
        callsign = payload.callsign.strip().upper()
        text = payload.text.strip()
        if not callsign and not text:
            return JSONResponse({"error": "Nothing to log"}, status_code=400)
        if callsign and callsign not in by_callsign:
            return JSONResponse({"error": f"{callsign} is not on the roster"}, status_code=400)
        station = by_callsign.get(callsign)
        entry = store.add(
            started_at=datetime.now(),
            matched=station is not None,
            matched_callsign=callsign or None,
            operator_name=station.name if station else "",
            position=station.position if station else "",
            raw_text=text or "(logged by net control)",
            confidence=1.0,
            match_score=100.0 if station else 0.0,
            clip_duration=0.0,
            unmatched_reason="" if station else "logged by hand",
            source="manual",
        )
        if session is not None:
            session.append(entry)
        log.info("Manual entry %d: %s | %s", entry.id, callsign or "-", entry.raw_text)
        await broadcaster.broadcast({"type": "entry", "entry": entry.to_dict()})
        return JSONResponse({"entry": entry.to_dict()})

    @app.post("/api/traffic")
    async def traffic(payload: TrafficRequest) -> JSONResponse:
        """Mark traffic passed, or put it back.

        A toggle rather than a one-way action: on a busy net a mis-click should
        cost a second click, not a restart. The declaration itself is never
        erased -- what was handled is part of the account of the net.
        """
        if not acknowledge_traffic:
            return JSONResponse({"error": "traffic acknowledgement is off"}, status_code=403)

        entry = store.set_traffic_cleared(payload.entry_id, payload.cleared)
        if entry is None:
            return JSONResponse(
                {"error": f"No traffic on entry {payload.entry_id}"}, status_code=404
            )
        if session is not None:
            session.record_traffic(entry)
        log.info(
            "Traffic on entry %d marked %s",
            payload.entry_id,
            "passed" if payload.cleared else "outstanding",
        )
        await broadcaster.broadcast({"type": "correction", "entry": entry.to_dict()})
        return JSONResponse(
            {"entry": entry.to_dict(), "outstanding": store.holding_traffic()}
        )

    @app.get("/api/settings")
    async def settings_list() -> JSONResponse:
        """The settings worth changing mid-net, with their current values."""
        if config is None:
            return JSONResponse({"settings": [], "config_path": None})
        return JSONResponse(
            {
                "settings": settings_registry.describe(config),
                "config_path": config_path,
                "saved": app.state.settings_saved,
            }
        )

    @app.post("/api/settings")
    async def settings_set(payload: SettingRequest) -> JSONResponse:
        """Change one setting, now, in memory.

        Deliberately not written to disk: a change made mid-net is often a
        change for tonight only, and quietly rewriting the config would make
        every experiment permanent. Saving is a separate button.
        """
        apply = on_setting or getattr(app.state, "apply_setting", None)
        if config is None or apply is None:
            return JSONResponse({"error": "settings are not editable"}, status_code=403)

        setting = settings_registry.find(config, payload.path)
        if setting is None:
            return JSONResponse(
                {"error": f"unknown setting {payload.path}"}, status_code=404
            )
        try:
            value = settings_registry.coerce(setting, payload.value)
        except ValueError as exc:
            return JSONResponse({"error": f"{setting.label}: {exc}"}, status_code=400)

        apply(payload.path, value)
        app.state.settings_dirty.add(payload.path)
        app.state.settings_saved = False
        return JSONResponse(
            {"path": payload.path, "value": value, "cost": setting.cost}
        )

    @app.post("/api/settings/save")
    async def settings_save() -> JSONResponse:
        """Write the changes made this session back to config.yaml.

        Only the keys that were actually changed, patched in place so the
        comments explaining them survive.
        """
        if config is None or not config_path:
            return JSONResponse({"error": "no config file to write"}, status_code=400)
        # Where a setting lives in the file is not always where it lives in
        # memory: a single-input setup has no `sources:` block.
        wanted = {
            settings_registry.file_path(config, path): settings_registry.get_value(
                config, path
            )
            for path in sorted(app.state.settings_dirty)
        }
        if not wanted:
            return JSONResponse({"written": [], "missing": []})

        result = config_writer.patch(config_path, wanted)
        if result.get("error"):
            return JSONResponse(result, status_code=400)
        if result["written"]:
            saved = set(result["written"])
            app.state.settings_dirty = {
                path
                for path in app.state.settings_dirty
                if settings_registry.file_path(config, path) not in saved
            }
            app.state.settings_saved = not app.state.settings_dirty
        log.info(
            "Settings saved to %s: %s",
            config_path,
            ", ".join(result["written"]) or "nothing",
        )
        return JSONResponse(result)

    @app.get("/api/course")
    async def course_overlay() -> JSONResponse:
        """The event's course and stations, loaded once at startup from a file
        -- see tools/fetch_caltopo.py. Never fetched live: race morning is no
        time to depend on somebody else's map server."""
        return JSONResponse(course or {"type": "FeatureCollection", "features": [], "layers": []})

    @app.get("/api/positions")
    async def station_positions() -> JSONResponse:
        """Where the roster's stations are, from aprs.fi, for the map.

        Fetches only because a viewer asked -- aprs.fi's terms forbid
        background polling -- and in a thread, because the lookup is a blocking
        HTTPS call that must not stall the live log. See aprs.py.
        """
        if positions is None:
            return JSONResponse({"enabled": False, "stations": []})
        return JSONResponse(await asyncio.to_thread(positions.get))

    @app.get("/api/health")
    async def health_check() -> JSONResponse:
        """Pipeline health, for the dashboard banner and for external checks.

        Returns 503 when the pipeline is in error, so a container healthcheck,
        systemd, or a one-line cron `curl -f` can act on it without parsing the
        body.
        """
        if health is None:
            return JSONResponse({"state": "unknown", "issues": []})
        snapshot = health.snapshot()
        return JSONResponse(
            snapshot, status_code=503 if snapshot["state"] == "error" else 200
        )

    @app.get("/api/aliases")
    async def aliases() -> JSONResponse:
        """What the matcher has learned so far, for inspection during a net."""
        return JSONResponse({"aliases": matcher.aliases if matcher else {}})

    @app.post("/api/export")
    async def export() -> JSONResponse:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        base = Path(export_dir) / f"net-log-{stamp}"
        written = [
            str(store.export_csv(base.with_suffix(".csv"))),
            str(store.export_text(base.with_suffix(".txt"))),
        ]
        log.info("Exported session log: %s", ", ".join(written))
        return JSONResponse({"files": written, "entries": len(store.entries)})

    @app.websocket("/ws")
    async def ws(websocket: WebSocket) -> None:
        await broadcaster.register(websocket)
        try:
            await websocket.send_json(
                {
                    "type": "history",
                    "version": script_version(),
                    "entries": store.all(),
                    "health": health.snapshot() if health else None,
                }
            )
            while True:
                # The dashboard is read-only; this just keeps the socket open
                # and gives us a clean disconnect signal.
                await websocket.receive_text()
        except WebSocketDisconnect:
            pass
        finally:
            await broadcaster.unregister(websocket)

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    return app
