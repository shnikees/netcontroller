/*
 * netcontroller -- live speech-to-text and callsign matching for ham radio nets
 * Copyright (C) 2026 Michelle Michaels
 *
 * This program is free software: you can redistribute it and/or modify it under
 * the terms of the GNU General Public License as published by the Free Software
 * Foundation, either version 3 of the License, or (at your option) any later
 * version.
 *
 * This program is distributed in the hope that it will be useful, but WITHOUT
 * ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS
 * FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License along with
 * this program. If not, see <https://www.gnu.org/licenses/>.
 */

/* Dashboard: connects to /ws, appends a row per transmission.
   No build step -- plain DOM, served straight off the app. */

const log = document.getElementById("log");
const rosterEl = document.getElementById("roster");
const emptyEl = document.getElementById("empty");
const dot = document.getElementById("dot");
const conn = document.getElementById("conn");
const stats = document.getElementById("stats");
const scrollBtn = document.getElementById("scrollBtn");
const clearFilterBtn = document.getElementById("clearFilter");
const exportBtn = document.getElementById("exportBtn");
const trafficBtn = document.getElementById("trafficBtn");

const toast = document.getElementById("toast");

let autoScroll = true;
let filter = null;
let trafficOnly = false;
let canAcknowledgeTraffic = true;
let roster = [];
let sources = [];
/* The active tab is a source name, or ALL for the combined view. The first
   configured source wins by default -- that is the repeater, the frequency
   being monitored, and it should be what is on screen when nobody has touched
   anything. */
const ALL = "\u0000all";
let activeTab = null;
const unread = new Map();
const counts = new Map();
const holdingTraffic = new Set();
const entries = [];
const rows = new Map(); // entry id -> <tr>, so a correction can update in place

function fmtTime(iso) {
  const d = new Date(iso);
  return isNaN(d) ? iso : d.toLocaleTimeString([], { hour12: false });
}

function renderRoster() {
  rosterEl.innerHTML = "";
  for (const station of roster) {
    const count = counts.get(station.callsign) || 0;
    const item = document.createElement("div");
    item.className = "roster-item";
    if (count > 0) item.classList.add("checked-in");
    if (filter === station.callsign) item.classList.add("selected");
    // The sidebar doubles as "who is where": position beats the operator's
    // first name for the space available.
    const detail = station.position || station.name;
    // A station holding traffic is the thing net control is trying not to
    // forget, so it is marked here as well as on the line itself.
    const holding = holdingTraffic.has(station.callsign)
      ? `<span class="traffic-dot" title="declared traffic">●</span>`
      : "";
    item.innerHTML =
      `<span><span class="call">${station.callsign}</span>` +
      (detail ? ` <span class="name">${escapeHTML(detail)}</span>` : "") +
      `</span><span class="count">${holding}${count || ""}</span>`;
    item.onclick = () => setFilter(filter === station.callsign ? null : station.callsign);
    rosterEl.appendChild(item);
  }
}

function setFilter(callsign) {
  filter = callsign;
  applyFilters();
  renderRoster();
}

/* The tab decides which rows exist; the callsign filter dims within them, so
   "everything KJ6TUV said on the repeater" still works. */
function applyFilters() {
  clearFilterBtn.hidden = !filter;
  // On a per-source tab the badge just repeats the tab name on every line;
  // it earns its place only in the combined view.
  const scoped = sources.length > 1 && activeTab && activeTab !== ALL;
  log.classList.toggle("scoped", !!scoped);
  for (const row of log.children) {
    const hidden = !rowInActiveTab(row) || (trafficOnly && row.dataset.traffic !== "yes");
    row.classList.toggle("hidden-source", hidden);
    row.classList.toggle("dim", !!filter && row.dataset.callsign !== filter);
  }
  updateStats();
}

function rowInActiveTab(row) {
  if (sources.length < 2 || activeTab === null || activeTab === ALL) return true;
  return (row.dataset.source || "") === activeTab;
}

/* One tab per receiver, plus a combined view.
   Each tab carries its own health dot, so a dead receiver is visible even
   while you are looking at a different frequency, and an unread count, so a
   check-in on the other tab does not go unnoticed. */
function renderTabs() {
  const bar = document.getElementById("tabs");
  if (!bar) return;
  if (sources.length < 2) {
    bar.hidden = true;
    return;
  }
  bar.hidden = false;
  if (activeTab === null) activeTab = sources[0];

  const tabs = [...sources, ALL];
  bar.innerHTML = tabs
    .map((name) => {
      const isAll = name === ALL;
      const state = isAll ? null : (sourceHealth[name] || {}).state || "unknown";
      const count = unread.get(name) || 0;
      const dot = isAll
        ? ""
        : `<span class="dot ${state === "ok" ? "live" : state}"></span>`;
      return (
        `<div class="tab${activeTab === name ? " active" : ""}" data-tab="${name}">` +
        dot +
        `<span>${isAll ? "All" : escapeHTML(name)}</span>` +
        `<span class="unread"${count ? "" : " hidden"}>${count}</span></div>`
      );
    })
    .join("");

  for (const tab of bar.querySelectorAll(".tab")) {
    tab.onclick = () => selectTab(tab.dataset.tab);
  }
}

function selectTab(name) {
  activeTab = name;
  unread.set(name, 0);
  applyFilters();
  renderTabs();
  if (autoScroll) scrollToBottom();
}

function scrollToBottom() {
  window.scrollTo({ top: document.body.scrollHeight, behavior: "smooth" });
}

function callsignCellHTML(entry) {
  if (!entry.matched) {
    const why = entry.candidate
      ? `heard “${entry.candidate}”`
      : (entry.unmatched_reason || "").replace(/_/g, " ");
    // A voice suggestion is an offer, not an answer: one click accepts it and
    // goes through the same correction path as any manual fix.
    const suggestion = entry.suggested_callsign
      ? `<button class="suggestion" data-callsign="${entry.suggested_callsign}"` +
        ` title="Sounds like ${entry.suggested_callsign} (${Math.round(entry.suggestion_score * 100)}% voice match). Click to confirm.">` +
        `sounds like ${entry.suggested_callsign}?</button>`
      : "";
    return `<span class="call-text">UNMATCHED</span><span class="reason">${why}</span>${suggestion}`;
  }
  // Position above name: on an event net the callsign is a location, and
  // "Turn 7" is what the reader needs at a glance. The name is the detail.
  const position = entry.position
    ? `<span class="position">${escapeHTML(entry.position)}</span>`
    : "";
  const name = entry.operator_name
    ? `<span class="name">${escapeHTML(entry.operator_name)}</span>`
    : "";
  const mark = entry.corrected
    ? `<span class="corrected-mark">✓ corrected${entry.original_callsign ? ` from ${entry.original_callsign}` : ""}</span>`
    : entry.via_alias
      ? `<span class="corrected-mark">✓ learned</span>`
      : entry.via_tactical
        // Said so the reader knows this rests on the net's protocol -- the
        // opening tactical call -- and not on an FCC callsign being heard.
        ? `<span class="corrected-mark" title="Identified by tactical call only; no FCC callsign heard">by tactical</span>`
        : "";
  return `<span class="call-text">${entry.matched_callsign}</span>${position}${name}${mark}`;
}

function paintRow(row, entry) {
  row.dataset.callsign = entry.matched_callsign || "";
  row.dataset.timestamp = entry.timestamp;
  row.classList.toggle("unmatched", !entry.matched);
  if (filter) row.classList.toggle("dim", row.dataset.callsign !== filter);

  const pct = Math.round((entry.confidence || 0) * 100);
  const late = entry.late
    ? `<span class="late-mark" title="Transcribed from the backlog after the transmission had passed">late</span>`
    : "";
  // Two different statements, so two different marks. "waiting" says do not
  // settle on this line yet; "2nd pass" says the better model has already had
  // it and this is as good as it gets.
  const escalation = entry.escalation_pending
    ? `<span class="pending-mark" title="Queued for a second pass with a bigger model — this line may still change">waiting</span>`
    : entry.escalated
      ? `<span class="escalated-mark" title="Re-transcribed by a bigger model after the first pass was unsure">2nd pass</span>`
      : "";
  const src = entry.source
    ? `<span class="src-mark" data-source="${entry.source}">${entry.source}</span>`
    : "";
  row.dataset.source = entry.source || "";
  // Only the positive is badged. "No traffic" is the common case and marking
  // it would put a badge on most of the net, which is the same as marking
  // nothing at all.
  // Clicking the badge marks the traffic passed, and clicking again puts it
  // back: on a busy net a mis-click should cost a second click.
  const outstanding = entry.traffic === "yes" && !entry.traffic_cleared;
  const traffic =
    entry.traffic === "yes"
      ? `<span class="traffic${entry.traffic_cleared ? " cleared" : ""}"` +
        (canAcknowledgeTraffic
          ? ` role="button" tabindex="0" title="${entry.traffic_cleared ? "Mark as still outstanding" : "Mark this traffic as passed"}"`
          : "") +
        `>${entry.traffic_cleared ? "passed" : "traffic"}</span>`
      : "";
  row.dataset.traffic = outstanding ? "yes" : "";
  row.innerHTML =
    `<td class="time">${fmtTime(entry.timestamp)}${src}${late}${escalation}</td>` +
    `<td class="call" title="Click to set the callsign">${callsignCellHTML(entry)}</td>` +
    `<td class="text">${entry.clip_duration > 0 ? `<button class="play" title="Listen to this transmission">▶</button>` : ""}${traffic}</td>` +
    `<td class="conf"><span class="bar${pct < 60 ? " low" : ""}"><span style="width:${pct}%"></span></span>${pct}%</td>`;
  // Transcript text is model output, so it is appended as text, never markup.
  row.querySelector(".text").appendChild(document.createTextNode(entry.raw_text));
  row.querySelector(".call").onclick = () => openCorrection(row, entry);
  const play = row.querySelector(".play");
  if (play) play.onclick = (event) => { event.stopPropagation(); playEntry(entry.id, play); };
  const trafficBadge = row.querySelector(".traffic");
  if (trafficBadge && canAcknowledgeTraffic) {
    const toggle = (event) => {
      event.stopPropagation();
      setTrafficCleared(entry.id, !entry.traffic_cleared);
    };
    trafficBadge.onclick = toggle;
    trafficBadge.onkeydown = (e) => {
      if (e.key === "Enter" || e.key === " ") toggle(e);
    };
  }
  const suggestion = row.querySelector(".suggestion");
  if (suggestion) {
    suggestion.onclick = (event) => {
      event.stopPropagation();  // do not open the picker as well
      submitCorrection(entry.id, suggestion.dataset.callsign);
    };
  }
  const badge = row.querySelector(".src-mark");
  if (badge) {
    badge.onclick = (event) => {
      event.stopPropagation();
      selectTab(badge.dataset.source);
    };
  }
}

function addEntry(entry, isNew) {
  entries.push(entry);
  if (entry.matched) {
    counts.set(entry.matched_callsign, (counts.get(entry.matched_callsign) || 0) + 1);
  }

  const row = document.createElement("tr");
  if (isNew) row.classList.add("new");
  paintRow(row, entry);
  rows.set(entry.id, row);

  // A clip recovered from the disk backlog arrives after later ones but was
  // spoken earlier, so it goes where it belongs rather than at the bottom.
  const after = [...log.children].find(
    (r) => (r.dataset.timestamp || "") > entry.timestamp
  );
  row.dataset.timestamp = entry.timestamp;
  if (after) log.insertBefore(row, after);
  else log.appendChild(row);

  if (isNew && entry.source && sources.length > 1 && activeTab !== entry.source
      && activeTab !== ALL) {
    unread.set(entry.source, (unread.get(entry.source) || 0) + 1);
    renderTabs();
  }
  row.classList.toggle("hidden-source", !rowInActiveTab(row));

  emptyEl.hidden = true;
  updateStats();
  renderRoster();
  // Only chase the bottom for a row the operator can actually see.
  if (autoScroll && rowInActiveTab(row)) scrollToBottom();
}

/* Corrections -------------------------------------------------------------
   Click a callsign cell, pick the right station. The server fixes the log
   line, records the correction, and teaches the matcher the alias so the next
   transmission from that station matches on its own. */

function openCorrection(row, entry) {
  const cell = row.querySelector(".call");
  if (cell.querySelector("select")) return; // already open

  const select = document.createElement("select");
  select.innerHTML =
    `<option value="">— pick station —</option>` +
    rosterByTactical()
      .map(
        (s) =>
          `<option value="${s.callsign}"${s.callsign === entry.matched_callsign ? " selected" : ""}>` +
          `${escapeHTML(stationLabel(s))}</option>`
      )
      .join("");

  cell.innerHTML = "";
  cell.appendChild(select);
  select.focus();

  const close = () => paintRow(row, findEntry(entry.id) || entry);
  select.onchange = () => (select.value ? submitCorrection(entry.id, select.value) : close());
  select.onblur = () => setTimeout(close, 150);
  select.onkeydown = (e) => {
    if (e.key === "Escape") close();
  };
}

function findEntry(id) {
  return entries.find((e) => e.id === id);
}

async function submitCorrection(entryId, callsign) {
  try {
    const res = await fetch("/api/correct", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ entry_id: entryId, callsign }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "correction failed");
    applyCorrection(data.entry);
    const learned = [];
    if (data.learned) learned.push(`learned “${data.alias}”`);
    if (data.voice_learned) learned.push("learned this voice");
    showToast(learned.length ? `${callsign} set — ${learned.join(", ")}` : `${callsign} set`);
  } catch (err) {
    showToast(`Could not save: ${err.message}`);
    const entry = findEntry(entryId);
    if (entry) paintRow(rows.get(entryId), entry);
  }
}

async function setTrafficCleared(entryId, cleared) {
  try {
    const res = await fetch("/api/traffic", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ entry_id: entryId, cleared }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "could not update");
    applyCorrection(data.entry);
    const left = (data.outstanding || []).length;
    showToast(
      cleared
        ? `Traffic passed — ${left || "no"} station${left === 1 ? "" : "s"} outstanding`
        : "Traffic put back as outstanding"
    );
  } catch (err) {
    showToast(`Could not update traffic: ${err.message}`);
  }
}

/* Applied both to our own corrections and to ones broadcast from another
   dashboard, so two operators never see different logs. */
function applyCorrection(updated) {
  const index = entries.findIndex((e) => e.id === updated.id);
  const previous = index >= 0 ? entries[index] : null;
  if (previous && previous.matched) {
    counts.set(previous.matched_callsign, Math.max(0, (counts.get(previous.matched_callsign) || 1) - 1));
  }
  if (index >= 0) entries[index] = updated;
  counts.set(updated.matched_callsign, (counts.get(updated.matched_callsign) || 0) + 1);

  const row = rows.get(updated.id);
  if (row) paintRow(row, updated);
  applyFilters();
  updateStats();
  renderRoster();
}

/* Health banner ------------------------------------------------------------
   The pipeline can be up and producing nothing — SDR app closed, squelch shut,
   sink repointed. The banner says so, and beeps, because the operator is
   usually looking at the radio rather than the screen. */

const banner = document.getElementById("banner");
const alertBtn = document.getElementById("alertBtn");
let alertsOn = localStorage.getItem("netstt.alerts") !== "off";
let lastHealthState = "ok";

alertBtn.classList.toggle("active", alertsOn);
alertBtn.textContent = `Alerts: ${alertsOn ? "on" : "off"}`;
alertBtn.onclick = () => {
  alertsOn = !alertsOn;
  localStorage.setItem("netstt.alerts", alertsOn ? "on" : "off");
  alertBtn.classList.toggle("active", alertsOn);
  alertBtn.textContent = `Alerts: ${alertsOn ? "on" : "off"}`;
  if (alertsOn) beep(660, 0.08); // confirm the browser will actually make noise
};

const sourceHealth = {};

function renderHealth(health) {
  if (!health) return;
  renderStatusStrip(health);
  const state = health.state || "ok";
  if (health.sources) {
    Object.assign(sourceHealth, health.sources);
    if (sources.length === 0) sources = Object.keys(health.sources);
    renderTabs();
  }

  dot.classList.remove("warning", "error");
  if (state !== "ok") dot.classList.add(state);

  if (state === "ok" || !health.issues || health.issues.length === 0) {
    banner.hidden = true;
    banner.className = "";
  } else {
    banner.hidden = false;
    banner.className = state;
    const label = state === "error" ? "Not logging" : "Check audio";
    const backlog =
      health.spill_pending > 0
        ? `<span class="backlog">${health.spill_pending} clip(s) catching up</span>`
        : "";
    banner.innerHTML =
      `<span class="label">${label}</span>` +
      `<ul>${health.issues.map((i) => `<li>${escapeHTML(i)}</li>`).join("")}</ul>` +
      backlog;
  }

  // Beep only on the transition into a worse state, not every poll.
  const rank = { ok: 0, warning: 1, error: 2 };
  if (alertsOn && rank[state] > rank[lastHealthState]) {
    beep(state === "error" ? 300 : 520, 0.25);
    if (state === "error") setTimeout(() => beep(300, 0.25), 350);
  }
  lastHealthState = state;
}

function escapeHTML(text) {
  const div = document.createElement("div");
  div.textContent = text;
  return div.innerHTML;
}

/* A short tone via Web Audio, so there is no asset to ship or path to get
   wrong on a machine that has never been online. */
let audioCtx = null;
function beep(frequency, seconds) {
  try {
    audioCtx = audioCtx || new (window.AudioContext || window.webkitAudioContext)();
    const osc = audioCtx.createOscillator();
    const gain = audioCtx.createGain();
    osc.frequency.value = frequency;
    osc.type = "sine";
    gain.gain.setValueAtTime(0.0001, audioCtx.currentTime);
    gain.gain.exponentialRampToValueAtTime(0.25, audioCtx.currentTime + 0.01);
    gain.gain.exponentialRampToValueAtTime(0.0001, audioCtx.currentTime + seconds);
    osc.connect(gain).connect(audioCtx.destination);
    osc.start();
    osc.stop(audioCtx.currentTime + seconds);
  } catch (err) {
    /* Autoplay policy blocks audio until the page is clicked; the banner is
       still the primary signal, so this is not worth surfacing. */
  }
}

let toastTimer = null;
function showToast(message) {
  toast.textContent = message;
  toast.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => (toast.hidden = true), 4000);
}

function refreshHoldingTraffic() {
  holdingTraffic.clear();
  for (const entry of entries) {
    if (entry.traffic === "yes" && !entry.traffic_cleared && entry.matched_callsign) {
      holdingTraffic.add(entry.matched_callsign);
    }
  }
}

function updateStats() {
  refreshHoldingTraffic();
  const shown =
    sources.length > 1 && activeTab && activeTab !== ALL
      ? entries.filter((e) => e.source === activeTab)
      : entries;
  const stations = new Set(shown.filter((e) => e.matched).map((e) => e.matched_callsign));
  const scope =
    sources.length > 1 && activeTab && activeTab !== ALL ? ` on ${activeTab}` : "";
  const holding = new Set(
    shown
      .filter((e) => e.traffic === "yes" && !e.traffic_cleared && e.matched_callsign)
      .map((e) => e.matched_callsign)
  );
  // Derived from the rows rather than from a server counter, so the strip and
  // the badges can never disagree about how much is still outstanding.
  const waiting = shown.filter((e) => e.escalation_pending).length;
  stats.textContent =
    `${shown.length} transmission${shown.length === 1 ? "" : "s"} · ` +
    `${stations.size} station${stations.size === 1 ? "" : "s"}${scope}` +
    (waiting ? ` · ${waiting} awaiting 2nd pass` : "");
  trafficBtn.hidden = holding.size === 0 && !trafficOnly;
  trafficBtn.textContent = `Traffic: ${holding.size}`;
}

scrollBtn.onclick = () => {
  autoScroll = !autoScroll;
  scrollBtn.classList.toggle("active", autoScroll);
  scrollBtn.textContent = `Auto-scroll: ${autoScroll ? "on" : "off"}`;
};
clearFilterBtn.onclick = () => setFilter(null);
trafficBtn.onclick = () => {
  trafficOnly = !trafficOnly;
  trafficBtn.classList.toggle("active", trafficOnly);
  applyFilters();
};
exportBtn.onclick = async () => {
  exportBtn.disabled = true;
  try {
    const res = await fetch("/api/export", { method: "POST" });
    const data = await res.json();
    exportBtn.textContent = `Saved ${data.files.length} files`;
  } catch (err) {
    exportBtn.textContent = "Export failed";
  }
  setTimeout(() => {
    exportBtn.textContent = "Export log";
    exportBtn.disabled = false;
  }, 3000);
};

async function loadHistory() {
  const res = await fetch("/api/history");
  const data = await res.json();
  roster = data.roster;
  fillManualStations();
  sources = data.sources || [];
  canAcknowledgeTraffic = data.acknowledge_traffic !== false;
  document.getElementById("mapBtn").hidden = !data.map;
  if (entries.length === 0) {
    for (const entry of data.entries) addEntry(entry, false);
  }
  renderRoster();
  renderTabs();
  applyFilters();
}

/* Live connection ----------------------------------------------------------
   Written for a phone on venue Wi-Fi, which is the hard case: the screen
   sleeps, the browser freezes the page, the network drops and comes back, and
   none of that reliably tells the page its socket is dead. Three rules:

   - Never trust a quiet socket. Health is pushed every few seconds, so a
     socket with nothing on it for STALE_MS is dead whatever it claims.
   - Reconnect the moment there is reason to: the page becoming visible again,
     the network coming back. Waiting out a backoff timer on wake is how a
     phone shows a stale log for a minute.
   - Never lose a line across a reconnect. The server re-sends its whole log
     on connect; anything missed while away is added, anything corrected is
     updated. An earlier version ignored that history whenever the page
     already had lines, so whatever was said during a dropout never appeared. */

const STALE_MS = 30000;

// Which script this page is running: index() stamps it into the URL. A page
// left open across a server restart keeps running its old code against the
// new server; when the server says a newer script is current, reload.
const PAGE_VERSION = new URL(document.currentScript.src).searchParams.get("v");
let socket = null;
let retryTimer = null;
let attempts = 0;
let lastMessageAt = 0;

function reconcileHistory(incoming) {
  if (entries.length === 0) {
    for (const entry of incoming) addEntry(entry, false);
    return;
  }
  // A different run of the server -- restarted, or a new session -- numbers
  // its lines from the start again. Merging would paint new lines over old
  // ones with the same id, so start clean instead.
  const ours = entries[0];
  const theirs = incoming[0];
  if (!theirs || theirs.id !== ours.id || theirs.timestamp !== ours.timestamp) {
    location.reload();
    return;
  }
  const known = new Map(entries.map((e) => [e.id, e]));
  let missed = 0;
  for (const entry of incoming) {
    const existing = known.get(entry.id);
    if (!existing) {
      addEntry(entry, true);
      missed += 1;
    } else if (JSON.stringify(existing) !== JSON.stringify(entry)) {
      applyCorrection(entry);
    }
  }
  if (missed) showToast(`Caught up ${missed} line${missed === 1 ? "" : "s"} from while disconnected`);
}

function scheduleReconnect(delay) {
  clearTimeout(retryTimer);
  retryTimer = setTimeout(connect, delay);
}

function connect() {
  clearTimeout(retryTimer);
  if (socket && (socket.readyState === WebSocket.OPEN || socket.readyState === WebSocket.CONNECTING)) {
    return;
  }
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const ws = new WebSocket(`${proto}://${location.host}/ws`);
  socket = ws;

  ws.onopen = () => {
    attempts = 0;
    lastMessageAt = Date.now();
    dot.classList.add("live");
    conn.textContent = "live";
    // Keeps the socket from idling out behind a proxy.
    ws.pingTimer = setInterval(() => ws.readyState === 1 && ws.send("ping"), 20000);
  };
  ws.onmessage = (event) => {
    lastMessageAt = Date.now();
    const msg = JSON.parse(event.data);
    if (msg.type === "entry") {
      addEntry(msg.entry, true);
    } else if (msg.type === "correction") {
      applyCorrection(msg.entry);
    } else if (msg.type === "health") {
      renderHealth(msg.health);
    } else if (msg.type === "history") {
      if (msg.version && PAGE_VERSION && String(msg.version) !== PAGE_VERSION) {
        location.reload();
        return;
      }
      reconcileHistory(msg.entries || []);
      if (msg.health) renderHealth(msg.health);
    }
  };
  ws.onclose = () => {
    clearInterval(ws.pingTimer);
    if (socket !== ws) return; // an older socket, already replaced
    socket = null;
    dot.classList.remove("live");
    attempts += 1;
    conn.textContent = attempts > 1 ? `reconnecting… (try ${attempts})` : "reconnecting…";
    renderHealth({
      state: "error",
      issues: ["Lost the connection to the app — this log is not updating"],
    });
    // Quick at first, then no slower than every five seconds: on race day a
    // long backoff is just a longer stretch of looking at a stale log.
    scheduleReconnect(Math.min(5000, 500 * 2 ** (attempts - 1)));
  };
  ws.onerror = () => ws.close();
}

// A frozen or half-dead socket: close it so onclose reconnects.
setInterval(() => {
  if (socket && socket.readyState === WebSocket.OPEN && Date.now() - lastMessageAt > STALE_MS) {
    socket.close();
  }
}, 5000);

function reconnectNow() {
  if (socket && socket.readyState === WebSocket.OPEN && Date.now() - lastMessageAt < STALE_MS) return;
  if (socket) {
    const stale = socket;
    socket = null;
    stale.onclose = null;
    clearInterval(stale.pingTimer);
    try { stale.close(); } catch (_) { /* already gone */ }
  }
  attempts = 0;
  connect();
}

document.addEventListener("visibilitychange", () => {
  if (document.visibilityState === "visible") reconnectNow();
});
window.addEventListener("online", reconnectNow);
window.addEventListener("pageshow", (event) => { if (event.persisted) reconnectNow(); });

loadHistory().then(connect);

/* Settings ----------------------------------------------------------------
   The handful of things somebody reaches for mid-event, where walking to a
   terminal costs transmissions. Changes apply immediately and in memory;
   writing them back to config.yaml is a separate, deliberate button, because
   a change made during a net is often a change for tonight only. */

const settingsPanel = document.getElementById("settings");
const settingsBody = document.getElementById("settingsBody");
const settingsBtn = document.getElementById("settingsBtn");
const settingsSave = document.getElementById("settingsSave");
const changedSettings = new Set();

settingsBtn.onclick = () => (settingsPanel.hidden ? openSettings() : closeSettings());
document.getElementById("settingsClose").onclick = closeSettings;
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && !settingsPanel.hidden) closeSettings();
});

function closeSettings() {
  settingsPanel.hidden = true;
  settingsBtn.classList.remove("active");
}

async function openSettings() {
  settingsPanel.hidden = false;
  settingsBtn.classList.add("active");
  try {
    const data = await (await fetch("/api/settings")).json();
    renderSettings(data.settings || [], data.config_path);
  } catch (err) {
    settingsBody.innerHTML = `<p class="help">Could not load settings: ${escapeHTML(err.message)}</p>`;
  }
}

function renderSettings(list, configPath) {
  settingsSave.disabled = !configPath;
  settingsSave.title = configPath
    ? `Write the changes into ${configPath}`
    : "No config file to write to — started without one";

  const groups = [];
  for (const setting of list) {
    let group = groups.find((g) => g.name === setting.group);
    if (!group) groups.push((group = { name: setting.group, items: [] }));
    group.items.push(setting);
  }

  settingsBody.innerHTML = groups
    .map(
      (group) =>
        `<div class="setting-group">${escapeHTML(group.name)}</div>` +
        group.items.map(settingHTML).join("")
    )
    .join("");

  for (const element of settingsBody.querySelectorAll("[data-path]")) {
    const commit = () => {
      const value =
        element.type === "checkbox" ? element.checked : element.value;
      applySetting(element.dataset.path, value, element);
    };
    // Ranges report live but only commit on release: dragging a slider should
    // not fire twenty model reloads.
    if (element.type === "range") {
      element.oninput = () => {
        const readout = element.parentElement.querySelector(".value");
        if (readout) readout.textContent = element.value;
      };
      element.onchange = commit;
    } else {
      element.onchange = commit;
    }
  }
}

function settingHTML(setting) {
  const id = `set-${setting.path.replace(/[^a-z0-9]/gi, "-")}`;
  const changed = changedSettings.has(setting.path) ? " changed" : "";
  let control;

  if (setting.kind === "bool") {
    control =
      `<input type="checkbox" id="${id}" data-path="${setting.path}"` +
      `${setting.value ? " checked" : ""}>`;
  } else if (setting.kind === "choice") {
    control =
      `<select id="${id}" data-path="${setting.path}">` +
      setting.choices
        .map(
          (choice) =>
            `<option value="${choice}"${choice === setting.value ? " selected" : ""}>${choice}</option>`
        )
        .join("") +
      `</select>`;
  } else {
    // A slider for anything with bounds: mid-net, dragging beats typing.
    control =
      `<input type="range" id="${id}" data-path="${setting.path}"` +
      ` min="${setting.min}" max="${setting.max}" step="${setting.step || 1}"` +
      ` value="${setting.value}"><span class="value">${setting.value}</span>`;
  }

  return (
    `<div class="setting${changed}" data-setting="${setting.path}">` +
    `<div class="setting-row"><label for="${id}">${escapeHTML(setting.label)}</label>${control}</div>` +
    `<span class="help">${escapeHTML(setting.help)}</span>` +
    (setting.cost ? `<span class="cost">${escapeHTML(setting.cost)}</span>` : "") +
    `</div>`
  );
}

async function applySetting(path, value, element) {
  try {
    const res = await fetch("/api/settings", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ path, value }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "rejected");

    changedSettings.add(path);
    const row = settingsBody.querySelector(`[data-setting="${path}"]`);
    if (row) row.classList.add("changed");
    settingsSave.classList.add("active");
    showToast(data.cost ? `${path} set — ${data.cost}` : `${path} set to ${data.value}`);
  } catch (err) {
    showToast(`Could not change ${path}: ${err.message}`);
    openSettings(); // re-read, so the control shows what is actually in force
  }
}

settingsSave.onclick = async () => {
  try {
    const res = await fetch("/api/settings/save", { method: "POST" });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "could not save");
    const written = (data.written || []).length;
    const missing = (data.missing || []).length;
    showToast(
      written
        ? `Saved ${written} setting${written === 1 ? "" : "s"}` +
          (missing ? ` — ${missing} not found in the file` : "")
        : "Nothing to save"
    );
    if (written) {
      changedSettings.clear();
      settingsSave.classList.remove("active");
      for (const row of settingsBody.querySelectorAll(".setting.changed")) {
        row.classList.remove("changed");
      }
    }
  } catch (err) {
    showToast(`Could not save: ${err.message}`);
  }
};


/* Status strip -------------------------------------------------------------
   The banner only speaks when something is already wrong. This is the other
   half: seeing the level sag, the buffer fill or the machine saturate while
   there is still time to do something about it. */

const statusStrip = document.getElementById("status");
const statusBtn = document.getElementById("statusBtn");
let statusVisible = localStorage.getItem("netstt.status") !== "off";

statusStrip.hidden = !statusVisible;
statusBtn.classList.toggle("active", statusVisible);
statusBtn.onclick = () => {
  statusVisible = !statusVisible;
  statusStrip.hidden = !statusVisible;
  statusBtn.classList.toggle("active", statusVisible);
  localStorage.setItem("netstt.status", statusVisible ? "on" : "off");
};

function stat(key, value, level = "") {
  return `<span class="stat" data-key="${key}"><span class="k">${key}</span><span class="v ${level}">${value}</span></span>`;
}

function meter(fraction, level = "") {
  const width = Math.max(0, Math.min(1, fraction)) * 100;
  return `<span class="meter"><span class="${level}" style="width:${width}%"></span></span>`;
}

/* Speech sits well above this; the scale is logarithmic because the ear is,
   and a linear meter spends most of its length on the loudest tenth. */
function levelFraction(rms) {
  if (!rms || rms <= 1) return 0;
  return Math.min(1, Math.log10(rms) / Math.log10(8000));
}

function renderStatusStrip(health) {
  if (statusStrip.hidden && !statusVisible) return;
  const parts = [];
  const sources = health.sources || {};
  const names = Object.keys(sources);

  for (const name of names) {
    const source = sources[name];
    const rms = source.signal_rms || 0;
    // Quiet is not necessarily wrong -- a net has gaps -- so a low level is
    // only called out once the source itself has decided it has been silent
    // too long.
    const level = source.state === "error" ? "bad" : rms < 15 ? "warn" : "";
    const label = names.length > 1 ? `<span class="src">${escapeHTML(name)}</span>` : "level";
    parts.push(
      `<span class="stat"><span class="k">${label}</span>` +
        meter(levelFraction(rms), level) +
        `<span class="v ${level}">${Math.round(rms)}</span></span>`
    );
  }

  const fill = health.buffer_fill || 0;
  parts.push(
    `<span class="stat"><span class="k">buffer</span>` +
      meter(fill, fill > 0.5 ? "bad" : fill > 0.25 ? "warn" : "") +
      `<span class="v">${Math.round(fill * 100)}%</span></span>`
  );

  const backlog = health.backlog || 0;
  const pending = health.spill_pending || 0;
  parts.push(
    stat("queue", pending ? `${backlog} +${pending} disk` : backlog,
         pending ? "warn" : backlog > 4 ? "warn" : "")
  );

  // The number that decides whether this machine can hold a busy net: above
  // 1.0 a clip takes longer to transcribe than it took to say.
  const rtf = health.realtime_factor || 0;
  if (rtf) {
    parts.push(stat("speed", `${rtf.toFixed(2)}×`, rtf > 1 ? "bad" : rtf > 0.7 ? "warn" : ""));
  }

  const system = health.system || {};
  const gpu = system.gpu;
  const compute = health.compute || {};

  if (gpu) {
    const vram = gpu.memory_total_mb
      ? `${(gpu.memory_used_mb / 1024).toFixed(1)}/${(gpu.memory_total_mb / 1024).toFixed(1)} GB`
      : "";
    parts.push(
      `<span class="stat"><span class="k">gpu</span>` +
        meter((gpu.utilisation || 0) / 100) +
        `<span class="v">${gpu.utilisation}%</span>` +
        (vram ? `<span class="v">${vram}</span>` : "") +
        `</span>`
    );
  }

  // What inference actually resolved to. A GPU sitting there unused because
  // `device: auto` fell back to the CPU is exactly the thing to notice before
  // an event rather than during one.
  if (compute.device) {
    const idle = gpu && compute.device !== "cuda";
    parts.push(
      stat(
        "compute",
        `${compute.model || ""} ${compute.device}/${compute.compute_type}`.trim(),
        idle ? "warn" : ""
      )
    );
  }

  if (system.load_per_core !== undefined) {
    const load = system.load_per_core;
    parts.push(stat("load", `${load.toFixed(2)}/core`, load > 1 ? "bad" : load > 0.7 ? "warn" : ""));
  }
  if (system.memory_percent !== undefined) {
    parts.push(
      stat("memory", `${Math.round(system.memory_percent)}%`,
           system.memory_percent > 90 ? "bad" : system.memory_percent > 75 ? "warn" : "")
    );
  }
  if (system.rss_mb !== undefined) parts.push(stat("app", `${system.rss_mb} MB`));

  // The fleet snapshot did not carry uptime -- only each source did -- so this
  // read 0 and showed "0m" for the whole net. Fall back to the longest-running
  // source for servers that predate the fix in health.py.
  const sourceUptimes = Object.values(health.sources || {}).map((s) => s.uptime_s || 0);
  const uptime = health.uptime_s ?? Math.max(0, ...sourceUptimes);
  const minutes = Math.floor(uptime / 60);
  parts.push(stat("up", minutes < 60 ? `${minutes}m` : `${Math.floor(minutes / 60)}h${minutes % 60}m`));
  parts.push(stat("lines", health.transcriptions || 0));

  statusStrip.innerHTML = parts.join("");
}

/* Map ----------------------------------------------------------------------
   Where stations are, from aprs.fi via the server (aprs.py). The server holds
   the API key and the cache; this only asks while the map is open and the page
   is visible, because aprs.fi's terms allow lookups only when somebody is
   actually looking. Leaflet is loaded on first open, so with the map off the
   dashboard makes no request to the internet at all. */

const mapBtn = document.getElementById("mapBtn");
const mapPanel = document.getElementById("mapPanel");
const mapStatus = document.getElementById("mapStatus");
const LEAFLET = "https://cdnjs.cloudflare.com/ajax/libs/leaflet/1.9.4/";
let leafletMap = null;
let mapMarkers = new Map();
let mapTimer = null;
let mapFitted = false;
let courseBounds = null;

/* Stop labels: "auto" decides by zoom, "all" and "off" are the operator's
   call. Remembered per device -- a phone and a laptop want different things --
   and only as a convenience: if storage is unavailable it is simply "auto". */
const LABEL_MODES = ["auto", "all", "off"];
let labelMode = "auto";
try {
  const saved = localStorage.getItem("mapLabels");
  if (LABEL_MODES.includes(saved)) labelMode = saved;
} catch (_) { /* private mode or blocked storage */ }

function applyLabels() {
  const button = document.getElementById("mapLabels");
  if (button) {
    button.textContent = `Labels: ${labelMode}`;
    button.classList.toggle("active", labelMode !== "auto");
  }
  if (!leafletMap) return;
  const box = leafletMap.getContainer().classList;
  const zoom = leafletMap.getZoom();
  box.toggle("labels-none", labelMode === "off");
  // In auto, 12.5: a laptop frames the course at about 12.75 and has room for
  // the water labels; a phone frames it lower, where they would pile up.
  box.toggle("water-labels-off", labelMode === "auto" && zoom < 12.5);
  box.toggle("zoom-lt-14", labelMode === "auto" && zoom < 14);
}

function cycleLabels() {
  labelMode = LABEL_MODES[(LABEL_MODES.indexOf(labelMode) + 1) % LABEL_MODES.length];
  try { localStorage.setItem("mapLabels", labelMode); } catch (_) { /* fine */ }
  applyLabels();
}
let courseLoaded = false;

/* The event's course, from tools/fetch_caltopo.py via /api/course. Each
   CalTopo folder becomes a layer that can be switched on and off; the busy
   ones (mile markers, police posts) start switched off. Sectors are drawn
   wide and faint underneath, labelled, because Bike assignments are by area. */
async function loadCourse() {
  if (courseLoaded) return;
  courseLoaded = true;
  let data;
  try {
    data = await (await fetch("/api/course")).json();
  } catch (_) {
    return;
  }
  if (!data.features || !data.features.length) return;

  // Drawn bottom to top: sectors under the course, medical last so a medical
  // station sharing a spot with a water station (Med 1 is at W3) stays visible.
  const order = (name) =>
    ({ Sectors: 0, Course: 1, Water: 3, Medical: 9 })[name] ?? 5;
  const layers = [...(data.layers || [])].sort((a, b) => order(a.name) - order(b.name));
  const groups = new Map(layers.map((l) => [l.name, { group: L.layerGroup(), visible: l.visible }]));
  const all = [];

  for (const feature of data.features) {
    const p = feature.properties;
    const entry = groups.get(p.layer);
    if (!entry) continue;
    const colour = p.colour || "#6fb3ff";
    if (feature.geometry.type === "Point") {
      const [lng, lat] = feature.geometry.coordinates;
      const small = /MPs$/.test(p.layer) || p.layer === "Seattle PD";
      // Which labels show at which zoom: medical always (eight of them, and
      // what dispatch is about), water from 12.5, the rest from 14. Hiding
      // everything below 14 made the stops look like they had vanished.
      const labelClass =
        p.layer === "Medical" ? "medical-label"
        : p.layer === "Water" ? "water-label"
        : p.layer === "Landmarks" ? "landmark-label"
        : "minor-label";
      const marker = L.circleMarker([lat, lng], {
        radius: small ? 3 : 7, weight: 1.5, color: "#0d1017",
        fillColor: colour, fillOpacity: 0.95,
      }).bindTooltip(escapeHTML(p.title), {
        permanent: p.layer !== "Seattle PD", direction: "top",
        className: `map-label course-label ${labelClass}`,
        offset: [0, -5],
      });
      // Every stop answers a tap, labelled or not -- at overview zoom the
      // water labels are hidden, and an unexplained dot is no help.
      marker.bindPopup(
        `<strong>${escapeHTML(p.title)}</strong>` +
        (p.description ? `<br>${escapeHTML(p.description)}` : "")
      );
      entry.group.addLayer(marker);
    } else {
      const sector = p.layer === "Sectors";
      const line = L.geoJSON(feature, {
        style: { color: colour, weight: sector ? 9 : p.weight || 4, opacity: sector ? 0.3 : 0.9 },
      });
      entry.group.addLayer(line);
      const coords = feature.geometry.type === "LineString" ? feature.geometry.coordinates : [];
      // The event area is the route itself; markers all sit along it.
      for (const [lng, lat] of coords) all.push([lat, lng]);
      if (sector && coords.length) {
        const [lng, lat] = coords[Math.floor(coords.length / 2)];
        entry.group.addLayer(
          L.tooltip({ permanent: true, direction: "center", className: "map-label sector-label" })
            .setLatLng([lat, lng]).setContent(escapeHTML(p.title))
        );
      }
    }
  }

  const overlays = {};
  for (const [name, { group, visible }] of groups) {
    overlays[name] = group;
    if (visible) group.addTo(leafletMap);
  }
  L.control.layers(null, overlays, { collapsed: true, position: "topright" }).addTo(leafletMap);
  // Station labels only once zoomed in: across the whole course on a phone
  // they pile into an unreadable stack. Sector labels and live stations stay.
  leafletMap.on("zoomend", applyLabels);
  applyLabels();
  if (all.length) {
    courseBounds = L.latLngBounds(all);
    fitMap();
    mapFitted = true;
  }
}

function loadLeaflet() {
  if (window.L) return Promise.resolve();
  return new Promise((resolve, reject) => {
    const css = document.createElement("link");
    css.rel = "stylesheet";
    css.href = LEAFLET + "leaflet.min.css";
    document.head.appendChild(css);
    const js = document.createElement("script");
    js.src = LEAFLET + "leaflet.min.js";
    js.onload = resolve;
    js.onerror = () => reject(new Error("could not load the map library — is there internet?"));
    document.head.appendChild(js);
  });
}

function ageText(seconds) {
  if (seconds < 90) return "just now";
  const minutes = Math.round(seconds / 60);
  return minutes < 90 ? `${minutes}m ago` : `${Math.round(minutes / 60)}h ago`;
}

function markerColour(ageS) {
  // Fresh, getting old, stale: a position from half an hour ago is a guess.
  return ageS < 600 ? "#6fb3ff" : ageS < 1800 ? "#ffcc66" : "#8d97a8";
}

function renderPositions(data) {
  const now = Date.now() / 1000;
  const seen = new Set();
  for (const s of data.stations || []) {
    seen.add(s.callsign);
    const age = now - s.lasttime;
    const label = s.tactical || s.callsign;
    const lines = [
      `<strong>${escapeHTML(label)}</strong>`,
      `${escapeHTML(s.aprs_name)}${s.name ? " · " + escapeHTML(s.name) : ""}`,
      s.position ? escapeHTML(s.position) : "",
      `last heard ${ageText(age)}` + (s.speed_kmh ? ` · ${Math.round(s.speed_kmh * 0.621)} mph` : ""),
      s.comment ? `<em>${escapeHTML(s.comment)}</em>` : "",
    ].filter(Boolean);
    let marker = mapMarkers.get(s.callsign);
    if (!marker) {
      marker = L.circleMarker([s.lat, s.lng], { radius: 9, weight: 3, fillOpacity: 0.85, pane: "markerPane" })
        .bindTooltip(escapeHTML(label), { permanent: true, direction: "right", className: "map-label aprs-label", offset: [10, 0] })
        .addTo(leafletMap);
      mapMarkers.set(s.callsign, marker);
    }
    const colour = markerColour(age);
    marker.setLatLng([s.lat, s.lng]).setStyle({ color: colour, fillColor: colour }).bindPopup(lines.join("<br>"));
  }
  for (const [callsign, marker] of mapMarkers) {
    if (!seen.has(callsign)) { marker.remove(); mapMarkers.delete(callsign); }
  }

  const total = data.tracked ?? roster.length;
  const when = data.updated ? ageText(now - data.updated) : "never";
  if (data.enabled === false) {
    mapStatus.textContent = "course only — APRS positions are off (no aprs.fi key)";
    mapStatus.classList.remove("bad");
    return;
  }
  mapStatus.textContent = data.error
    ? `${data.error} — showing positions from ${when}`
    : `${mapMarkers.size} of ${total} stations · updated ${when}`;
  mapStatus.classList.toggle("bad", Boolean(data.error));
  if (!mapFitted && mapMarkers.size) { fitMap(); mapFitted = true; }
}

function fitMap() {
  // The event area, and only that, when there is a course. Including every
  // APRS station let one SAG beaconing from home in another town zoom the
  // whole map out of the city. Without a course, the stations are all there is.
  if (!leafletMap) return;
  if (courseBounds) {
    leafletMap.fitBounds(courseBounds.pad(0.03));
    return;
  }
  const points = [...mapMarkers.values()].map((m) => m.getLatLng());
  if (points.length) leafletMap.fitBounds(L.latLngBounds(points).pad(0.2), { maxZoom: 15 });
}

async function refreshPositions() {
  clearTimeout(mapTimer);
  if (mapPanel.hidden || document.visibilityState !== "visible") return;
  let refreshS = 120;
  try {
    const res = await fetch("/api/positions");
    const data = await res.json();
    refreshS = data.refresh_s || refreshS;
    renderPositions(data);
  } catch (err) {
    mapStatus.textContent = `could not reach the app: ${err.message}`;
    mapStatus.classList.add("bad");
  }
  mapTimer = setTimeout(refreshPositions, refreshS * 1000);
}

async function openMap() {
  mapPanel.hidden = false;
  mapBtn.classList.add("active");
  try {
    await loadLeaflet();
  } catch (err) {
    mapStatus.textContent = err.message;
    mapStatus.classList.add("bad");
    return;
  }
  if (!leafletMap) {
    // Quarter-step zoom: with whole steps only, a course a little too wide
    // for a phone at one level dropped a whole level and filled a third of
    // the screen.
    leafletMap = L.map("mapView", { zoomControl: true, zoomSnap: 0.25 }).setView([47.62, -122.33], 12);
    L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
      maxZoom: 18,
      attribution:
        '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> · ' +
        'positions: <a href="https://aprs.fi/">aprs.fi</a>',
    }).addTo(leafletMap);
  }
  setTimeout(() => leafletMap.invalidateSize(), 0);
  await loadCourse();
  refreshPositions();
}

function closeMap() {
  mapPanel.hidden = true;
  mapBtn.classList.remove("active");
  clearTimeout(mapTimer);
}

mapBtn.onclick = () => (mapPanel.hidden ? openMap() : closeMap());
document.getElementById("mapClose").onclick = closeMap;
document.getElementById("mapFit").onclick = fitMap;
document.getElementById("mapLabels").onclick = cycleLabels;
applyLabels();
document.addEventListener("visibilitychange", () => {
  if (document.visibilityState === "visible" && !mapPanel.hidden) refreshPositions();
});

// Phones only: the roster is a toggle, not a permanent column.
document.getElementById("rosterBtn").onclick = (event) => {
  const showing = document.body.classList.toggle("show-roster");
  event.currentTarget.classList.toggle("active", showing);
};

// Manual log entries: what the radio carried but the transcriber missed.
const manualForm = document.getElementById("manualForm");
const manualStation = document.getElementById("manualStation");
const manualText = document.getElementById("manualText");

// Both station pickers: tactical call first, because that is what is said on
// the air ("Bike 4"), with the FCC callsign beside it.
function rosterByTactical() {
  return [...roster].sort((a, b) =>
    (a.tactical || a.callsign).localeCompare(b.tactical || b.callsign, undefined, { numeric: true }));
}

function stationLabel(s) {
  return s.tactical ? `${s.tactical} — ${s.callsign}` : `${s.callsign}${s.name ? ` — ${s.name}` : ""}`;
}

function fillManualStations() {
  const keep = manualStation.value;
  manualStation.innerHTML = '<option value="">Station…</option>';
  for (const s of rosterByTactical()) {
    const opt = document.createElement("option");
    opt.value = s.callsign;
    opt.textContent = stationLabel(s);
    manualStation.appendChild(opt);
  }
  manualStation.value = keep;
}

manualForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const body = { callsign: manualStation.value, text: manualText.value };
  if (!body.callsign && !body.text.trim()) return;
  try {
    const res = await fetch("/api/manual", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const data = await res.json();
    if (!res.ok) { showToast(data.error || "Could not log it"); return; }
    manualText.value = "";
    manualStation.value = "";
    manualText.focus();
  } catch (err) {
    showToast("Could not log it: " + err);
  }
});

// Listen to one transmission: the check on a garbled line.
let playing = null;
function playEntry(id, button) {
  if (playing) {
    const [audio, btn] = playing;
    audio.pause();
    btn.textContent = "▶";
    playing = null;
    if (btn === button) return;  // second tap stops it
  }
  const audio = new Audio(`/api/audio/${id}`);
  audio.onended = () => { button.textContent = "▶"; playing = null; };
  audio.onerror = () => { button.textContent = "▶"; playing = null; showToast("No audio saved for that line"); };
  button.textContent = "■";
  playing = [audio, button];
  audio.play().catch(() => { button.textContent = "▶"; playing = null; });
}
