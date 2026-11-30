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

"""Normalize Whisper output into callsign candidates and match them to a roster.

This is the highest-risk part of the pipeline: Whisper hears "whiskey six alpha
bravo charlie" as anything from "Whiskey 6 Alpha Bravo Charlie" to "whisky sex
alfabravo charlie", and net control needs the right roster entry out the far end.

The flow is:

    raw text -> normalize() -> extract_candidates() -> match() -> MatchResult

Each stage is separately testable; see test_callsign_match.py.
"""

from __future__ import annotations

import csv
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

from rapidfuzz import fuzz, process

log = logging.getLogger(__name__)

# --------------------------------------------------------------------------
# Phonetic + digit vocabulary
# --------------------------------------------------------------------------

# Standard NATO/ITU phonetics plus the spellings Whisper actually emits. Keys
# are lowercase, whitespace-free. Anything added here should be something a
# transcript has plausibly contained -- this table is the main lever for
# improving matching against real net audio.
PHONETIC_MAP: dict[str, str] = {
    # A
    "alpha": "A", "alfa": "A", "alph": "A",
    # B
    "bravo": "B", "brava": "B", "bravos": "B",
    # C
    "charlie": "C", "charley": "C", "charly": "C",
    # D
    "delta": "D", "adelta": "D",
    # E
    "echo": "E", "eco": "E", "ekko": "E",
    # F
    "foxtrot": "F", "fox": "F", "foxtrott": "F",
    # G
    "golf": "G", "gulf": "G",
    # H
    "hotel": "H", "hotell": "H",
    # I
    "india": "I", "indias": "I",
    # J
    "juliet": "J", "juliett": "J", "julliet": "J", "juliette": "J",
    # K
    "kilo": "K", "keelo": "K", "kilos": "K", "kelo": "K", "killo": "K",
    # L
    "lima": "L", "leema": "L", "limo": "L",
    # M
    "mike": "M", "mic": "M", "mikes": "M",
    # N
    "november": "N", "novembre": "N",
    # O
    "oscar": "O", "oskar": "O",
    # P
    "papa": "P", "poppa": "P", "papas": "P",
    # Q
    "quebec": "Q", "quebeck": "Q", "kebec": "Q", "quibbic": "Q", "quibec": "Q",
    # R
    "romeo": "R", "romio": "R",
    # S
    "sierra": "S", "siera": "S", "sera": "S",
    # T
    "tango": "T", "tanga": "T",
    # U
    "uniform": "U", "unicorn": "U",
    # V
    "victor": "V", "viktor": "V",
    # W
    "whiskey": "W", "whisky": "W", "wiskey": "W",
    # X
    "xray": "X", "x-ray": "X", "exray": "X",
    # Y
    "yankee": "Y", "yanky": "Y", "yankie": "Y",
    # Z
    "zulu": "Z", "zuluu": "Z",
}

DIGIT_MAP: dict[str, str] = {
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3", "tree": "3",
    "four": "4",
    "five": "5", "fife": "5",
    "six": "6", "sex": "6", "sixe": "6",
    "seven": "7", "sevin": "7",
    "eight": "8",
    "nine": "9", "niner": "9", "niner's": "9",
}

# Homophones that are digits inside a spelled callsign but ordinary English
# everywhere else ("checking in to the net" must not yield a 2). These convert
# only when flanked by spelling tokens -- see _is_digit_position.
#
# The ordinals are here because Whisper reliably renders a spoken digit between
# two phonetics as an ordinal: "november five delta" comes back as "november
# fifth delta".
AMBIGUOUS_DIGIT_MAP: dict[str, str] = {
    "oh": "0", "owe": "0",
    "won": "1", "wun": "1", "first": "1",
    "to": "2", "too": "2", "second": "2",
    "third": "3",
    "for": "4", "fore": "4", "fourth": "4",
    "fifth": "5",
    "sixth": "6",
    "seventh": "7",
    "ate": "8", "eighth": "8",
    "ninth": "9",
    # Whisper sometimes writes a spoken digit between two phonetics as a Roman
    # numeral: "victor echo three zulu" comes back as "Victor Echo III Zulu".
    # Only the multi-character numerals are here -- "i", "v" and "x" are far
    # likelier to be a spelled letter (or the word "I") than a number, and
    # since these convert only in digit position, the ambiguous ones are not
    # worth the risk of inventing a digit inside somebody's suffix.
    "ii": "2", "iii": "3", "iv": "4",
    "vi": "6", "vii": "7", "viii": "8", "ix": "9",
}

# Words that show up glued around callsigns in net traffic and should never be
# treated as part of one. Digit homophones like "for" are handled by
# AMBIGUOUS_DIGIT_MAP instead, and are dropped as filler when no callsign
# context surrounds them.
FILLER_WORDS: frozenset[str] = frozenset(
    {
        "this", "is", "here", "and", "the", "a", "de", "from",
        "net", "control", "station", "check", "checking", "in", "into",
        "over", "out", "back", "clear", "roger", "copy", "thanks", "thank",
        "you", "please", "go", "ahead", "good", "morning", "evening",
        "afternoon", "hello", "hi", "my", "callsign", "call", "sign",
        "sign's", "name", "with", "traffic", "no", "nothing", "qni", "qrz",
        "qsl", "qth", "monitoring", "listening", "standing", "by",
    }
)

# How people say a callsign when they are not using phonetics, which on a
# conversational net is most of the time: "kay jay seven jay ex em".
#
# Every one of these is also an ordinary English word, so they are converted
# only inside a *run* of them -- see _letter_run_indices. "oh" is deliberately
# absent: it is already read as a zero in digit position, which is the likelier
# reading inside a callsign.
LETTER_NAME_MAP: dict[str, str] = {
    "ay": "A", "eh": "A",
    "bee": "B", "be": "B",
    "see": "C", "sea": "C", "cee": "C",
    "dee": "D",
    "ee": "E",
    "ef": "F", "eff": "F",
    "gee": "G",
    "aitch": "H", "haitch": "H",
    "eye": "I",
    "jay": "J",
    "kay": "K",
    "el": "L", "ell": "L",
    "em": "M",
    "en": "N",
    "pee": "P",
    "cue": "Q", "queue": "Q",
    "ar": "R", "are": "R",
    "ess": "S", "es": "S",
    "tee": "T", "tea": "T",
    "yew": "U", "youu": "U", "you": "U",
    "vee": "V",
    "dubya": "W", "doubleu": "W",
    "ex": "X",
    "why": "Y", "wye": "Y",
    "zee": "Z", "zed": "Z",
}

MIN_LETTER_RUN = 3
"""Shortest run of letter names read as a spelled callsign. The shortest US
callsign is three characters, so this cannot go lower; the digit requirement
below is what keeps ordinary speech out."""

BREAK = "\x00"
"""Marks where a word was dropped, so gluing does not run across the gap."""

# US amateur callsign structure: 1-2 letter prefix, one digit, 1-3 letter suffix.
CALLSIGN_RE = re.compile(r"\b([A-Z]{1,2}[0-9][A-Z]{1,3})\b")

# Digit-bearing token that is *nearly* callsign shaped -- used to salvage
# candidates that a mis-heard letter pushed outside the strict pattern.
LOOSE_CALLSIGN_RE = re.compile(r"\b([A-Z]{1,3}[0-9][A-Z]{0,4})\b")


@dataclass(frozen=True)
class RosterEntry:
    callsign: str
    name: str = ""
    position: str = ""
    """Where this operator is posted -- "Turn 7", "Mile 8", "Medical 1".

    On an event net the callsign *is* a location: knowing who transmitted is
    knowing where it came from, and "car off, need a tow" is only actionable
    once you know which corner it came from."""
    sources: tuple[str, ...] = ()
    """Which receivers this station is expected on; empty means all of them.

    With 40-100 stations across two frequencies, no single prompt can bias
    Whisper toward all of them -- see CallsignMatcher.bias_terms.
    """
    tactical: str = ""
    """The tactical call this station answers to on the net -- "Aid 3", "Net
    Control". On an event net it is said far more often than the FCC callsign,
    so it is how most transmissions identify themselves. See
    CallsignMatcher.match_tactical for when it is trusted as the speaker."""
    aprs: str = ""
    """Exact APRS names to look this station up by on aprs.fi -- "W6ABC-9",
    or several separated by |. Empty means try the callsign with the usual
    SSIDs (see config.AprsConfig.ssids)."""

    def on_source(self, source: str) -> bool:
        return not self.sources or not source or source in self.sources


@dataclass
class MatchResult:
    """Outcome of matching one transmission against the roster."""

    matched: bool
    callsign: str | None = None
    name: str = ""
    position: str = ""
    """Where the matched station is posted; empty when unmatched or unset."""
    score: float = 0.0
    candidate: str | None = None
    """The callsign-shaped token we matched from, before roster correction."""
    runner_up: str | None = None
    runner_up_score: float = 0.0
    reason: str = ""
    """Why an unmatched result was rejected: no_candidate/below_threshold/ambiguous."""
    via_alias: bool = False
    """True when an operator correction, not fuzzy matching, produced this."""
    via_tactical: bool = False
    """True when the station was identified by its tactical call alone, with no
    FCC callsign to confirm it. Shown on the dashboard, because it rests on the
    net's protocol being followed rather than on a callsign being heard."""
    start: int = -1
    end: int = -1
    """Where in the raw transcript this callsign was heard; -1 when unknown."""


# --------------------------------------------------------------------------
# Roster loading
# --------------------------------------------------------------------------


HEADER_NAMES = {"callsign", "call", "call_sign"}
COLUMNS = ("callsign", "name", "sources", "position")
"""Positional order when there is no header row, kept for existing files."""


def load_roster(path: str | Path) -> list[RosterEntry]:
    """Load a roster CSV.

    Columns are read by name when the file has a header, so any of these work
    and the order does not matter:

        callsign,name
        callsign,name,position
        callsign,position,sources,name

    Without a header the order is assumed to be callsign, name, sources,
    position. Lines starting with "#" are comments -- rosters get annotated by
    hand, and a note about who is away should not become a station.
    """
    entries: list[RosterEntry] = []
    seen: set[str] = set()
    columns: dict[str, int] | None = None

    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.reader(fh):
            if not row or not row[0].strip() or row[0].lstrip().startswith("#"):
                continue

            first = row[0].strip().lower()
            if columns is None and first in HEADER_NAMES:
                columns = {
                    cell.strip().lower(): index
                    for index, cell in enumerate(row)
                    if cell.strip()
                }
                continue
            if first in HEADER_NAMES:
                continue  # a repeated header, pasted in from another file

            def field(name: str) -> str:
                if columns is not None:
                    index = columns.get(name)
                else:
                    index = COLUMNS.index(name) if name in COLUMNS else None
                if index is None or index >= len(row):
                    return ""
                return row[index].strip()

            callsign = field("callsign").upper()
            if not callsign or callsign in seen:
                continue
            seen.add(callsign)

            # Frequencies are separated by ";" or "|" -- a comma would break
            # the CSV.
            sources = tuple(
                part.strip()
                for part in re.split(r"[;|]", field("sources"))
                if part.strip()
            )
            entries.append(
                RosterEntry(
                    callsign=callsign,
                    name=field("name"),
                    position=field("position"),
                    sources=sources,
                    tactical=field("tactical") or field("tac"),
                    aprs=field("aprs"),
                )
            )
    return entries


# --------------------------------------------------------------------------
# Normalization
# --------------------------------------------------------------------------


ORDINAL_SUFFIX_RE = re.compile(r"^([0-9]+)(st|nd|rd|th)$")

NINER_SUFFIX_RE = re.compile(r"^([0-9]+)er$")
""""9er" -- Whisper writing the spoken "niner" half numerically."""

MAX_COLLAPSED_RUN = 3
"""Longest alphabetic remnant still read as spelled-out characters rather than
a word. Two or three letters left over beside a phonetic ("...4pq") are the
model running "papa quebec" together; anything longer is probably English."""


def _split_alphanumeric(token: str) -> list[str]:
    """Pull apart tokens where Whisper mixed digits and letters in one word.

    Prompting the model with the phonetic alphabet makes it write callsigns in
    a more clipped style, and these are the forms that come back:

        "5th"        an ordinal written numerically  -> 5
        "9er"        "niner", half in digits         -> 9
        "3zulu"      a digit welded to a phonetic    -> 3, zulu
        "7xy"        a run of spelled characters     -> 7, x, y
        "alpha4pq"   a phonetic welded to both       -> alpha, 4, p, q

    Left alone each of these blocks a match that would otherwise have worked.
    """
    ordinal = ORDINAL_SUFFIX_RE.match(token)
    if ordinal:
        return [ordinal.group(1)]

    niner = NINER_SUFFIX_RE.match(token)
    if niner:
        return [niner.group(1)]

    # A *phonetic word* welded to digits or stray letters. Requiring a known
    # phonetic among the pieces is what keeps this off ordinary English: "mile12"
    # has no phonetic in it and is left alone, where an unconditional split
    # would turn it into a callsign-shaped "MILE" plus "12".
    pieces = re.findall(r"[a-z]+|[0-9]+", token)
    if len(pieces) > 1 and any(piece in PHONETIC_MAP for piece in pieces):
        out: list[str] = []
        for piece in pieces:
            if piece.isdigit() or piece in PHONETIC_MAP:
                out.append(piece)
            elif len(piece) <= MAX_COLLAPSED_RUN:
                out.extend(_spelled(piece))  # spelled characters run together
            else:
                out.append(piece)
        return out

    leading = re.fullmatch(r"([0-9]+)([a-z]+)", token)
    if leading and leading.group(2) in PHONETIC_MAP:
        return [leading.group(1), leading.group(2)]
    trailing = re.fullmatch(r"([a-z]+)([0-9]+)", token)
    if trailing and trailing.group(1) in PHONETIC_MAP:
        return [trailing.group(1), trailing.group(2)]

    # A short mixed run is the model collapsing spelled-out characters
    # ("x-ray yankee" -> "XY"); splitting it back recovers them.
    if (leading or trailing) and len(token) <= 5:
        return _spelled(token)
    return [token]


def _spelled(chars: str) -> list[str]:
    """Individual characters pulled out of a collapsed run, marked as letters.

    Uppercased on purpose. Everything else in `tokenize` arrives lowercased and
    is looked up as a *word*, and one of those lookups is `FILLER_WORDS` --
    which contains "a". So the letter A, written by Whisper as part of a
    collapsed suffix ("whiskey 6ABC"), was being read as the English article,
    dropped, and -- because a dropped word emits a BREAK -- taking the rest of
    the callsign with it: W6ABC came out as "W6 BC".

    These characters are already known to be spelled letters, since they were
    split out of a token that had a phonetic welded to it. Uppercasing says so,
    and costs nothing: the word tables are all lowercase, so an uppercase token
    falls straight through to being emitted as itself.
    """
    return [c.upper() if c.isalpha() else c for c in chars]


MAX_MERGED_CALLSIGN = 7
"""Longest hyphen-joined fragment still read as one callsign rather than two."""


def _split_hyphens(token: str) -> list[str]:
    """Split hyphen-joined words, unless the hyphen belongs to the word itself.

    Whisper hyphenates adjacent spelled-out words freely -- "kilo juliet
    six-tango uniform victor" -- and treating that as one token loses both the
    digit and the letter. But "x-ray" is a vocabulary entry in its own right, so
    anything already in the tables is left alone.

    The other direction matters too. Whisper also hyphenates a callsign it heard
    as one word -- "KJ7-JXM" -- and *splitting* that loses it just as
    thoroughly, because neither half is callsign-shaped and neither is a single
    character, so nothing glues them back. When the pieces are short, not
    vocabulary, and short enough together to be one callsign, they are joined
    instead. Two full callsigns hyphenated together stay split, because the
    join would be longer than any callsign.
    """
    if "-" not in token or token in PHONETIC_MAP or token in DIGIT_MAP:
        return [token]
    parts = [part for part in token.split("-") if part]
    vocabulary = {**PHONETIC_MAP, **DIGIT_MAP}
    merged = "".join(parts)
    if (
        len(parts) > 1
        and not any(part in vocabulary for part in parts)
        and len(merged) <= MAX_MERGED_CALLSIGN
        and any(c.isdigit() for c in merged)
        and merged.isalnum()
    ):
        return [merged]
    return parts


def _split_glued_phonetics(token: str) -> list[str]:
    """Split tokens Whisper ran together, e.g. "alfabravo" -> ["alfa", "bravo"].

    Only splits when the *entire* token decomposes into known phonetic/digit
    words, so ordinary English is left alone.
    """
    vocab = {**PHONETIC_MAP, **DIGIT_MAP}
    max_word = max(len(w) for w in vocab)


    n = len(token)
    # best[i] = word list spelling token[:i], or None if unreachable.
    best: list[list[str] | None] = [None] * (n + 1)
    best[0] = []
    for i in range(1, n + 1):
        for length in range(1, min(max_word, i) + 1):
            start = i - length
            if best[start] is None:
                continue
            piece = token[start:i]
            if piece in vocab:
                best[i] = best[start] + [piece]
                break
    result = best[n]
    # A single-word "split" is not a split; require at least two pieces so we
    # don't churn on tokens that were already fine.
    return result if result and len(result) > 1 else [token]


@dataclass(frozen=True)
class Token:
    """A normalized token, and the span of raw text it came from."""

    text: str
    start: int
    end: int


def normalize(text: str) -> str:
    """Turn spoken-form transcript text into a compact letters/digits string.

    Phonetics become letters, spoken digits become numerals, filler is dropped,
    and runs of adjacent single characters are glued into callsign-shaped tokens.
    """
    return " ".join(token.text for token in tokenize(text))


def tokenize(text: str) -> list[Token]:
    """normalize(), but keeping each token's position in the original text.

    The positions are what let a clip containing two stations be split at the
    right place: find the callsigns in the text, then find the pause between
    them in the word timings.
    """
    lowered = text.lower()
    # Keep letters, digits, and the hyphen/apostrophe that appear inside
    # vocabulary entries ("x-ray", "niner's"); everything else is a separator.
    matches = list(re.finditer(r"[a-z0-9'\-]+", lowered))

    expanded: list[str] = []
    spans: list[tuple[int, int]] = []
    for match in matches:
        for hyphenated in _split_hyphens(match.group()):
            for part in _split_alphanumeric(hyphenated):
                for piece in _split_glued_phonetics(part):
                    expanded.append(piece)
                    # Every piece of a split token points at the whole token;
                    # good enough to locate a callsign, simpler than sub-spans.
                    spans.append((match.start(), match.end()))

    expanded, spans = _merge_double_u(expanded, spans)
    letter_run = _letter_run_indices(expanded)

    out: list[Token] = []
    for i, token in enumerate(expanded):
        start, end = spans[i]

        def emit(value: str) -> None:
            out.append(Token(value, start, end))

        if i in letter_run and token in LETTER_NAME_MAP:
            # Inside a run of letter names -- somebody spelling without
            # phonetics. Placed ahead of FILLER_WORDS because several letter
            # names ("you", "are") are filler in every other context.
            emit(LETTER_NAME_MAP[token])
            continue

        if _is_niner_tail(expanded, i):
            # Deliberately emits nothing at all -- not even a BREAK. The word is
            # not a word, it is the back half of "niner", and separating the
            # prefix from the suffix is exactly the damage being repaired.
            continue

        if token in PHONETIC_MAP:
            emit(PHONETIC_MAP[token])
        elif token in DIGIT_MAP:
            emit(DIGIT_MAP[token])
        elif token in AMBIGUOUS_DIGIT_MAP:
            if _is_digit_position(expanded, i):
                emit(AMBIGUOUS_DIGIT_MAP[token])
            else:
                emit(BREAK)
        elif token in FILLER_WORDS:
            # A dropped word still separates what was on either side of it.
            # Without this, "W6ABC no traffic K7XYZ" leaves the two callsigns
            # adjacent and they weld into one nonsense token -- losing both
            # stations, which is exactly what happens on a fast net where two
            # people key up inside one VAD gap.
            emit(BREAK)
        elif re.fullmatch(r"[0-9]+", token):
            emit(token)
        else:
            emit(token.replace("-", "").replace("'", "").upper())

    return _glue_singles(out)


def _merge_double_u(
    tokens: list[str], spans: list[tuple[int, int]]
) -> tuple[list[str], list[tuple[int, int]]]:
    """"double u" is one letter, and a common one in US callsigns.

    Left as two tokens it also breaks the letter run in half, so W6ABC spoken
    without phonetics loses its prefix entirely.
    """
    out: list[str] = []
    kept: list[tuple[int, int]] = []
    i = 0
    while i < len(tokens):
        if (
            tokens[i] == "double"
            and i + 1 < len(tokens)
            and tokens[i + 1] in ("u", "you", "yew")
        ):
            out.append("doubleu")
            kept.append((spans[i][0], spans[i + 1][1]))
            i += 2
            continue
        out.append(tokens[i])
        kept.append(spans[i])
        i += 1
    return out, kept


def _letter_run_indices(tokens: list[str]) -> set[int]:
    """Indices sitting inside a callsign spelled with letter names.

    Every letter name is also an English word, so converting them wherever they
    appear would manufacture callsigns out of "see you", "are we", "be there".
    A run is only read as spelling when it is long enough to be a callsign
    *and* contains a digit -- and since nothing without a digit is callsign
    shaped, a false run cannot produce a candidate even if one slips through.

    "I see you" stays English: three tokens, no digit. "kay jay seven jay ex
    em" converts.
    """
    def spellable(token: str) -> bool:
        # Phonetics count towards the run even though they need no help
        # themselves: people mix the two freely -- "kay jay seven juliet xray
        # mike" -- and a phonetic in the middle should not end the run and
        # strand the letter names on either side.
        return (
            token in LETTER_NAME_MAP
            or token in PHONETIC_MAP
            or token in DIGIT_MAP
            or token.isdigit()
            or (len(token) == 1 and token.isalnum())
        )

    found: set[int] = set()
    start = 0
    while start < len(tokens):
        if not spellable(tokens[start]):
            start += 1
            continue
        end = start
        while end < len(tokens) and spellable(tokens[end]):
            end += 1
        run = tokens[start:end]
        has_digit = any(t.isdigit() or t in DIGIT_MAP for t in run)
        letters = sum(1 for t in run if t in LETTER_NAME_MAP or t.isalpha())
        if len(run) >= MIN_LETTER_RUN and has_digit and letters >= 2:
            found.update(range(start, end))
        start = end
    return found


def _is_digit_position(tokens: list[str], index: int) -> bool:
    """True if the token at `index` sits where a callsign's digit would sit.

    US callsigns put the digit between prefix and suffix letters, so an
    ambiguous homophone only counts as a digit when it is flanked on *both*
    sides by spelling tokens. "foxtrot for net control" keeps "for" as filler;
    "alpha for bravo" reads it as A-4-B.
    """
    if index == 0 or index + 1 >= len(tokens):
        return False
    return all(_is_spelling_token(tokens[i]) for i in (index - 1, index + 1))


NINER_TAILS: frozenset[str] = frozenset({"or", "er"})
"""What is left when Whisper splits "niner" across two words: "9 or", "9 er"."""


def _is_niner_tail(tokens: list[str], index: int) -> bool:
    """True if this token is the orphaned second syllable of "niner".

    "kilo delta niner mike november oscar" comes back as "Kilo Delta 9 or Mike
    November Oscar", and that stray "or" is not filler -- treating it as filler
    ends the run and throws the whole suffix away, leaving KD9 to be rejected.

    Kept narrow on both sides: the previous token must actually be a 9, and the
    next must be a phonetic word, so this only fires mid-spelling. "Nine or ten
    people" has no phonetic after it; "W6ABC or K7XYZ" has a letter, not a 9,
    before it.
    """
    if tokens[index] not in NINER_TAILS or index == 0 or index + 1 >= len(tokens):
        return False
    previous = tokens[index - 1]
    if DIGIT_MAP.get(previous, previous) != "9":
        return False
    return tokens[index + 1] in PHONETIC_MAP


def _is_spelling_token(token: str) -> bool:
    return (
        token in PHONETIC_MAP
        or token in DIGIT_MAP
        or (len(token) == 1 and token.isalnum())
    )


def _glue_singles(tokens: list[Token]) -> list[Token]:
    """Join runs of 1-char tokens into words: [W,6,A,B,C] -> "W6ABC".

    BREAK markers end a run without contributing anything themselves, so words
    that were dropped still keep their neighbours apart. A glued token spans
    from the first contributing raw word to the last.
    """
    result: list[Token] = []
    run: list[Token] = []

    def flush() -> None:
        if run:
            result.append(
                Token("".join(t.text for t in run), run[0].start, run[-1].end)
            )
            run.clear()

    for token in tokens:
        if token.text == BREAK:
            flush()
        elif len(token.text) == 1:
            run.append(token)
        else:
            flush()
            result.append(token)
    flush()
    return _join_prefix_to_suffix(
        [piece for token in result for piece in _split_at_callsign_boundary(token)]
    )


_CALLSIGN_PIECE = re.compile(r"[A-Z]{1,2}[0-9][A-Z]{1,3}")


def _split_at_callsign_boundary(token: Token) -> list[Token]:
    """Cut a glued run that is too long to be one callsign at the callsign edge.

    People say their callsign twice back to back, the second time differently:
    "November seven Bravo Charlie November, N seven BCN". Gluing every single
    character in sight turned that into "N7BCNN7" and then "BCN" -- not
    callsign shaped, so nothing was found at all. Heard live on a repeater on
    2026-11-27. A US callsign ends after at most three suffix letters, so a
    run that is not itself callsign shaped is cut where one ends.

    A run that already is callsign shaped, strictly or loosely, is left alone:
    the loose shape exists to salvage near-misses, and cutting those would undo
    it.
    """
    text = token.text.upper()
    if (
        len(text) <= 4
        or not any(c.isdigit() for c in text)
        or CALLSIGN_RE.fullmatch(text)
        or LOOSE_CALLSIGN_RE.fullmatch(text)
    ):
        return [token]
    pieces: list[Token] = []
    cursor = 0
    for found in _CALLSIGN_PIECE.finditer(text):
        if found.start() > cursor:
            pieces.append(Token(text[cursor : found.start()], token.start, token.end))
        pieces.append(Token(found.group(), token.start, token.end))
        cursor = found.end()
    if cursor < len(text):
        pieces.append(Token(text[cursor:], token.start, token.end))
    return pieces if len(pieces) > 1 else [token]


_BARE_PREFIX = re.compile(r"[A-Z]{1,2}[0-9]")
_BARE_SUFFIX = re.compile(r"[A-Z]{1,3}")


def _join_prefix_to_suffix(tokens: list[Token]) -> list[Token]:
    """ "N7" then "BCN" is one callsign said as letter, digit, then initials.

    The model writes a suffix it heard as letters as a capitalised word, so it
    arrives as a separate token and the prefix was left stranded. Only a bare
    prefix-and-digit followed by one to three letters is joined; filler words
    have already become breaks by this point, so "N7 THE" never gets here.
    """
    out: list[Token] = []
    i = 0
    while i < len(tokens):
        current = tokens[i]
        following = tokens[i + 1] if i + 1 < len(tokens) else None
        if (
            following is not None
            and _BARE_PREFIX.fullmatch(current.text.upper())
            and _BARE_SUFFIX.fullmatch(following.text.upper())
        ):
            out.append(
                Token(current.text.upper() + following.text.upper(), current.start, following.end)
            )
            i += 2
            continue
        out.append(current)
        i += 1
    return out


# --------------------------------------------------------------------------
# Candidate extraction
# --------------------------------------------------------------------------


def extract_candidate_tokens(tokens: list[Token]) -> list[Token]:
    """Callsign-shaped tokens, in the order they were spoken.

    Unlike extract_candidates() this keeps positions and does not reorder, so
    the caller can line the callsigns up against the word timings.
    """
    found: list[Token] = []
    for token in tokens:
        text = token.text.upper()
        if CALLSIGN_RE.fullmatch(text) or LOOSE_CALLSIGN_RE.fullmatch(text):
            found.append(Token(text, token.start, token.end))
    return found


def extract_candidates(normalized: str) -> list[str]:
    """Pull callsign-shaped tokens out of a normalized string, best first."""
    text = normalized.upper()
    strict = CALLSIGN_RE.findall(text)
    loose = [c for c in LOOSE_CALLSIGN_RE.findall(text) if c not in strict]
    # Strict hits first; among loose hits, longer tokens carry more signal.
    return strict + sorted(loose, key=len, reverse=True)


# --------------------------------------------------------------------------
# Tactical calls
#
# Kept separate from callsign matching on purpose. A callsign is matched
# fuzzily, because the model mangles it in structured ways. A tactical call is
# matched *exactly*, modulo how it is written: "Aid 3" vs "Aid 7" is one
# character apart, and a fuzzy score would happily confuse them. The only
# looseness allowed is rendering -- "Aid three", "Aid-3", "Aid Station 3" --
# never a different number.
# --------------------------------------------------------------------------

_NUMBER_WORDS = {
    0: "zero", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six",
    7: "seven", 8: "eight", 9: "nine", 10: "ten", 11: "eleven", 12: "twelve",
    13: "thirteen", 14: "fourteen", 15: "fifteen", 16: "sixteen",
    17: "seventeen", 18: "eighteen", 19: "nineteen", 20: "twenty",
}

_BEFORE_NUMBER = r"[\s\-#.,]*(?:(?:station|number|no)\b[\s\-#.,]*)?"
"""What may sit between a word and the number after it: "Aid 3", "Aid-3",
"Aid #3", "Aid Station 3", "Aid number 3"."""

_LEADING_FILLER = {"uh", "um", "er", "ah", "okay", "ok", "so", "and", "yeah",
                   "this", "is"}
"""Words allowed before a tactical call that still count as opening the
transmission. Includes "this is", so "This is Aid 3" opens with Aid 3."""

_CALLING_GAP_RE = re.compile(r"^[\s,.;:!\-]*(?:this\s+is[\s,.;:!\-]*)?$", re.I)
"""What may separate two calls in the calling pattern: "Net Control, Aid 3",
"Net Control this is Aid 3"."""

_SELF_ID_BEFORE_RE = re.compile(r"\bthis(?:\s+is|'s)[\s,.;:!\-]*$", re.I)
_SELF_ID_AFTER_RE = re.compile(r"^[\s,.;:!\-]*(?:checking\s+in|calling)\b", re.I)
"""Self-identification anywhere in a transmission. "from Aid 3" is deliberately
absent -- "runner from Aid 3 just arrived" is a mention, not an ID -- and so is
a bare "here" outside the opening, which turns up in ordinary sentences."""

_FCC_SELF_ID_BEFORE_RE = re.compile(r"\b(?:this(?:\s+is|'s)|de)[\s,.;:!\-]*$", re.I)
"""Self-identification before an FCC callsign. Adds the CW-style "de" that
some operators say on voice ("N7KJK de N3HFS"); never used for tactical calls,
where "de" could be part of an ordinary sentence."""

_OPENING_HERE_RE = re.compile(r"^[\s,.;:!\-]*here\b", re.I)
""""Net Control here" -- self-identification, but only trusted at the opening."""

_ADDRESSED_AFTER_RE = re.compile(
    r"^[\s,.;:!\-]*(?:go\s+ahead|stand\s*by|say\s+again|this\s+is)\b", re.I
)
"""What follows an opening call when that call is the station being *spoken
to*. "Bike 2, go ahead" and "SAG 1, stand by" are net control talking. "Net
Control, this is <something not on the roster>" is a caller whose own call was
misheard -- the opening call is still the addressee, and the speaker is unknown.
Each of these turned a would-be wrong attribution into an unmatched line on
synthetic test audio."""

_HUB_FORMS = {"net control", "ncs", "net control station"}
"""Tactical calls for the hub of the net. On a hub-and-spoke net the hub is
*addressed* at the opening of most transmissions -- "Net Control, Bike 4" -- and
when the caller's own call is misheard ("Net Control, bike for") the hub is all
that is left at the front. Treating it as the speaker there logged net control
for three of ten synthetic test lines. So the hub is only the speaker when it
says so: "this is Net Control", "Net Control here", or as the second call of a
calling pattern ("Bike 2, Net Control")."""

_WORD_SOUNDALIKES = {"bike": ("type", "fight", "back", "bite", "twice")}
"""What Parakeet wrote for "bike" on air on 2026-11-29, through a weak repeater:
"Control type four", "Control fight for", "Okay, back five", "this is bite",
"Twice three". Only ever part of a tactical pattern -- the word followed by
the station's number -- and a speaker only where the protocol puts one, so
"back four blocks" mid-sentence is a mention at most."""

_EVERYDAY_SOUNDALIKES = {"back"}
"""Soundalikes that are also everyday words, so they never pair with a number
homophone: "back to copy" opened a transmission on air and is not Bike 2."""

_NUMBER_HOMOPHONES = {2: ("to", "too"), 3: ("free", "tree"), 4: ("for", "fore")}
"""How a number after a tactical word gets written by an engine that heard it
correctly but chose the wrong spelling. Measured, not guessed: Parakeet wrote
"Net control, sag to" for SAG 2 and "bike for" for Bike 4 on synthetic test
audio, and on air on 2026-11-29 wrote "this is bike free" for Bike 3 ("tree"
is the same mishearing without the F). Only those observed are included. A homophone only counts inside a
tactical pattern -- "sag to", never a bare "to" -- and a mid-sentence "bike to
the start" is at worst a mention, which never names a speaker."""

_WORD_RE = re.compile(r"[a-z0-9']+", re.I)


_NOT_BEFORE_HOMOPHONE = r"(?![\s\-#.,]+(?:%s)\b)" % "|".join(
    w for words in _NUMBER_HOMOPHONES.values() for w in words
)


def _tactical_regex(tactical: str) -> re.Pattern | None:
    tokens = re.findall(r"[A-Za-z]+|\d+", tactical)
    if not tokens:
        return None
    parts: list[str] = []
    for index, token in enumerate(tokens):
        if token.isdigit():
            number = int(token)
            alternatives = [str(number)]
            if number in _NUMBER_WORDS:
                alternatives.append(_NUMBER_WORDS[number])
            alternatives.extend(_NUMBER_HOMOPHONES.get(number, ()))
            piece = "(?:" + "|".join(alternatives) + ")"
            separator = _BEFORE_NUMBER
        else:
            word = token.lower()
            following = tokens[index + 1].lower() if index + 1 < len(tokens) else ""
            if word == "net" and following == "control":
                # "Net" is the word the engine drops: "Control, bike four",
                # "Next control". Optional, so "Control" alone opens as the hub.
                piece = "(?:net|next)?"
            else:
                piece = "(?:" + "|".join(
                    re.escape(w) + (_NOT_BEFORE_HOMOPHONE if w in _EVERYDAY_SOUNDALIKES else "")
                    for w in (word, *_WORD_SOUNDALIKES.get(word, ()))
                ) + ")"
            separator = r"[\s\-]*"
        if index:
            parts.append(separator)
        parts.append(piece)
    return re.compile(r"(?<![a-z0-9])" + "".join(parts) + r"(?![a-z0-9])", re.I)


def _tactical_patterns(roster: list[RosterEntry]) -> list[tuple[RosterEntry, re.Pattern]]:
    """One compiled pattern per spoken form, for stations that have a tactical.

    Several forms may be given, separated by ";" or "|" as in `sources` --
    "Net Control|NCS". A form claimed by two stations is dropped for both:
    there is no right answer to which of them said it, and a roster typo
    should cost an unmatched line, not a wrong one.
    """
    claimed: dict[str, list[RosterEntry]] = {}
    for entry in roster:
        for form in re.split(r"[;|]", entry.tactical or ""):
            key = " ".join(re.findall(r"[a-z]+|\d+", form.lower()))
            if key:
                claimed.setdefault(key, []).append(entry)

    patterns = []
    for key, entries in claimed.items():
        if len(entries) > 1:
            log.warning(
                "Tactical call %r is on %d roster entries (%s); ignoring it for all "
                "of them", key, len(entries), ", ".join(e.callsign for e in entries),
            )
            continue
        pattern = _tactical_regex(key)
        if pattern is not None:
            patterns.append((entries[0], pattern))
    return patterns


def _tactical_mentions(text: str, patterns) -> list[tuple[RosterEntry, int, int]]:
    """Every tactical call in `text`, in order, longest first where they overlap
    -- so "Aid 1 North" is not also read as "Aid 1"."""
    found = []
    for entry, pattern in patterns:
        for match in pattern.finditer(text):
            found.append((entry, match.start(), match.end()))
    found.sort(key=lambda item: (item[1], -(item[2] - item[1])))
    kept: list[tuple[RosterEntry, int, int]] = []
    for item in found:
        if kept and item[1] < kept[-1][2]:
            continue
        kept.append(item)
    return kept


def _is_hub(entry: RosterEntry) -> bool:
    forms = {
        " ".join(re.findall(r"[a-z]+|\d+", form.lower()))
        for form in re.split(r"[;|]", entry.tactical or "")
    }
    return bool(forms & _HUB_FORMS)


def _tactical_speakers(text: str, mentions) -> list[tuple[RosterEntry, int, int]]:
    """The mentions that sit in a speaker position under the net's protocol."""
    speakers = []
    first = mentions[0]
    before = [w.lower() for w in _WORD_RE.findall(text[: first[1]])]
    if all(word in _LEADING_FILLER for word in before):
        # The opening call. If more calls follow straight on, this is the
        # calling pattern and the speaker is the last of them.
        chain = [first]
        for mention in mentions[1:]:
            if not _CALLING_GAP_RE.match(text[chain[-1][2] : mention[1]]):
                break
            chain.append(mention)
        distinct = [m for i, m in enumerate(chain) if i == 0 or m[0] is not chain[i - 1][0]]
        if len(distinct) > 1:
            speakers.append(distinct[-1])
        else:
            after = text[first[2] :]
            said_this_is = bool(_SELF_ID_BEFORE_RE.search(text[: first[1]]))
            said_here = bool(_OPENING_HERE_RE.match(after))
            if said_this_is or said_here:
                speakers.append(first)
            elif _ADDRESSED_AFTER_RE.match(after):
                pass  # the opening call is being spoken to
            elif not _is_hub(first[0]):
                # The protocol case: a field station opening with its own call.
                speakers.append(first)

    for mention in mentions:
        entry, start, end = mention
        if _SELF_ID_BEFORE_RE.search(text[max(0, start - 20) : start]) or (
            _SELF_ID_AFTER_RE.match(text[end:])
        ):
            speakers.append(mention)
    return speakers


# --------------------------------------------------------------------------
# Matching
# --------------------------------------------------------------------------


@dataclass
class CallsignMatcher:
    """Fuzzy-matches transcript text against a fixed roster.

    threshold: minimum rapidfuzz score (0-100) to accept a match. The default
        of 78 is just under the 80 that one wrong character in a five-character
        callsign scores, so a single Whisper slip still matches; two do not.
    ambiguity_margin: if the runner-up is within this many points of the best
        match, the result is rejected as ambiguous rather than guessed at --
        net control would rather see "unmatched" than a confident wrong call.
    """

    roster: list[RosterEntry]
    threshold: float = 78.0
    ambiguity_margin: float = 5.0
    aliases: dict[str, str] = field(default_factory=dict)
    """Learned candidate -> callsign corrections, e.g. {"E3Z": "K7XYZ"}."""
    _by_callsign: dict[str, RosterEntry] = field(init=False, repr=False)
    _tactical_patterns: list = field(init=False, repr=False, default_factory=list)

    MIN_ALIAS_LENGTH = 3
    """Shorter candidates carry too little signal to key a correction on."""

    def __post_init__(self) -> None:
        self._by_callsign = {e.callsign: e for e in self.roster}
        self._tactical_patterns = _tactical_patterns(self.roster)
        # Drop aliases pointing at stations no longer on the roster; a stale
        # alias would silently resurrect a callsign the operator removed.
        self.aliases = {
            candidate: callsign
            for candidate, callsign in self.aliases.items()
            if callsign in self._by_callsign
        }

    def learn_alias(self, candidate: str | None, callsign: str) -> bool:
        """Record that `candidate` really means `callsign`. Returns whether it took.

        Called from the web thread while the capture thread reads `aliases`.
        Individual dict get/set are atomic under the GIL, and a correction that
        lands mid-transmission simply applies to the next one, so no lock is
        needed here.
        """
        if not candidate or len(candidate) < self.MIN_ALIAS_LENGTH:
            return False
        if callsign not in self._by_callsign:
            return False
        if candidate == callsign:
            return False  # nothing to learn; fuzzy matching already gets this
        self.aliases[candidate.upper()] = callsign
        return True

    @property
    def callsigns(self) -> list[str]:
        return list(self._by_callsign)

    def hotwords(self, extra_vocabulary: list[str] | None = None) -> str:
        """Whisper prompt for the whole roster. Small nets only -- see below."""
        return " ".join(self.bias_terms(extra_vocabulary))

    def bias_terms(
        self,
        extra_vocabulary: list[str] | None = None,
        *,
        source: str = "",
        heard: set[str] | None = None,
        limit: int | None = None,
        attendance: dict[str, float] | None = None,
    ) -> list[str]:
        """Terms to bias decoding, most valuable first.

        Whisper's prompt window is 224 tokens, and a written callsign costs
        about four of them -- so roughly 48 fit, total. A net with 40-100
        stations across two frequencies cannot be covered by one prompt, and a
        prompt that overflows is silently truncated at an arbitrary point,
        which is worse than a short one chosen on purpose.

        So the list is ordered by how likely each station is to be the next
        voice on *this* receiver:

        1. The phonetic alphabet itself, then net vocabulary. Spelling out one
           callsign per station would cost seven tokens each; the alphabet they
           are all spelled from costs about thirty once, and biases toward
           every phonetic spelling on the net rather than a chosen few.
        2. Stations assigned to this source who have not checked in yet. On a
           check-in net those are precisely the ones about to speak.
        3. Stations assigned to this source who already have.
        4. Everyone else, in case somebody turns up on the wrong frequency.

        Within each group, stations are ordered by how often they have actually
        turned up before (see attendance.py) -- roster order says nothing, and
        on an event net where everyone speaks repeatedly, attendance is the
        stronger signal of who is about to talk.

        The caller trims to whatever the token budget allows; this only decides
        the order. Matching still runs against the entire roster, so a station
        that never makes the prompt is still matched correctly -- they just do
        not get the decoding hint.
        """
        heard = heard or set()
        mine = [e for e in self.roster if e.on_source(source)]
        others = [e for e in self.roster if not e.on_source(source)]

        def expected_first(entries):
            if not attendance:
                return [e.callsign for e in entries]
            return [
                e.callsign
                for e in sorted(
                    entries,
                    key=lambda e: (-attendance.get(e.callsign, 0.0), e.callsign),
                )
            ]

        pending = expected_first([e for e in mine if e.callsign not in heard])
        already = expected_first([e for e in mine if e.callsign in heard])
        elsewhere = expected_first(others)

        terms = (
            PHONETIC_ALPHABET
            + list(extra_vocabulary or [])
            + pending
            + already
            + elsewhere
        )
        return terms[:limit] if limit else terms

    def nearest(self, candidate: str, limit: int = 8) -> list[str]:
        """Roster callsigns closest to a heard token.

        This is what makes a second pass affordable on a big roster: instead of
        biasing toward 100 stations -- impossible inside the prompt window --
        bias toward the handful the first pass was already close to. A short,
        targeted list fits easily and pushes hard in the right direction.
        """
        if not candidate:
            return []
        scored = process.extract(
            candidate, self._by_callsign.keys(), scorer=fuzz.ratio, limit=limit
        )
        return [name for name, _score, _index in scored]

    def match_all(self, text: str) -> list[MatchResult]:
        """Every distinct roster station heard in this text, in order.

        A clip can catch two transmissions when stations key up inside one VAD
        gap. This finds each of them; deciding whether they really were two
        transmissions is the caller's job, and needs the word timings -- a
        transcript naming somebody else's callsign ("traffic for K7XYZ") looks
        identical here.
        """
        results: list[MatchResult] = []
        seen: set[str] = set()
        for token in extract_candidate_tokens(tokenize(text)):
            result = self._match_candidate(token.text)
            if not result.matched or result.callsign in seen:
                continue
            seen.add(result.callsign)
            result.start = token.start
            result.end = token.end
            results.append(result)
        return results

    def match_tactical(self, text: str) -> MatchResult:
        """Who is speaking, judged by tactical calls under the net's protocol.

        The protocol on an event net: a field station opens with its own
        tactical call and closes with its FCC callsign -- "Aid 3, runner 214
        through at 9:42, KJ7RAB". So a tactical call is trusted as the *speaker*
        only where the protocol puts one:

        - **At the very start of the transmission.** "Aid 3, runner through."
        - **Second of two back-to-back calls at the start**, which is the
          calling pattern: "Net Control, Aid 3" is Aid 3 calling net control.
          The first call is the station being addressed.
        - **After a self-identification** anywhere: "this is Aid 3", "Aid 3
          here", "Aid 3 checking in".

        A tactical call anywhere else -- "runner heading to Aid 4" -- is a
        mention, and is reported as the candidate without being assigned. This
        is the asymmetry the whole matcher is built on: an unmatched line sends
        somebody to read it, a wrong one puts a station where they never were.

        The case this cannot get right is a station *addressed* at the start
        without a second call: net control answering "Aid 3, go ahead" reads,
        under the field-station protocol, as Aid 3 speaking. The FCC callsign
        is the guard -- see app.py, where a matched FCC callsign overrules a
        tactical one -- so it holds as long as net control IDs too.
        """
        if not self._tactical_patterns:
            return MatchResult(matched=False, reason="no_candidate")
        mentions = _tactical_mentions(text, self._tactical_patterns)
        if not mentions:
            return MatchResult(matched=False, reason="no_candidate")

        speakers = {
            entry.callsign: (entry, start, end)
            for entry, start, end in _tactical_speakers(text, mentions)
        }
        if len(speakers) == 1:
            entry, start, end = next(iter(speakers.values()))
            return MatchResult(
                matched=True,
                callsign=entry.callsign,
                name=entry.name,
                position=entry.position,
                score=100.0,
                candidate=entry.tactical,
                via_tactical=True,
                start=start,
                end=end,
            )

        first = mentions[0][0]
        return MatchResult(
            matched=False,
            candidate=first.tactical,
            # Two different stations both in a speaker position is a protocol
            # breach or a transcription error; either way, not ours to settle.
            reason="tactical_conflict" if speakers else "tactical_mention_only",
        )

    def match(self, text: str) -> MatchResult:
        # A callsign the speaker marks as their own outranks every other one
        # in the transmission. "N7KJK, N7KJK, are you out there? This is
        # N3HFS" is N3HFS calling, and taking the first callsign heard put the
        # station being *called* on the log -- seen live on 2026-11-29.
        self_ids = [
            token
            for token in extract_candidate_tokens(tokenize(text))
            if _FCC_SELF_ID_BEFORE_RE.search(text[max(0, token.start - 20) : token.start])
            or _SELF_ID_AFTER_RE.match(text[token.end :])
        ]
        if self_ids:
            best_self: MatchResult | None = None
            for token in self_ids:
                result = self._match_candidate(token.text)
                if result.matched:
                    result.start, result.end = token.start, token.end
                    return result
                if best_self is None or result.score > best_self.score:
                    best_self = result
            # The speaker said who they were and it did not match: better an
            # unmatched line than the station they were calling.
            assert best_self is not None
            return best_self

        normalized = normalize(text)
        candidates = extract_candidates(normalized)
        if not candidates:
            return MatchResult(matched=False, reason="no_candidate")

        best: MatchResult | None = None
        for candidate in candidates:
            result = self._match_candidate(candidate)
            if result.matched:
                return result
            if best is None or result.score > best.score:
                best = result
        assert best is not None
        return best

    def _match_candidate(self, candidate: str) -> MatchResult:
        # A learned correction is operator ground truth: it beats anything the
        # fuzzy matcher would have concluded, including an "ambiguous" refusal.
        learned = self.aliases.get(candidate)
        if learned is not None:
            entry = self._by_callsign[learned]
            return MatchResult(
                matched=True,
                callsign=entry.callsign,
                name=entry.name,
                position=entry.position,
                score=100.0,
                candidate=candidate,
                via_alias=True,
            )

        scored = process.extract(
            candidate,
            self._by_callsign.keys(),
            scorer=fuzz.ratio,
            limit=2,
        )
        if not scored:
            return MatchResult(matched=False, candidate=candidate, reason="no_candidate")

        top_call, top_score, _ = scored[0]
        runner_up, runner_up_score = (None, 0.0)
        if len(scored) > 1:
            runner_up, runner_up_score = scored[1][0], scored[1][1]

        base = MatchResult(
            matched=False,
            candidate=candidate,
            score=top_score,
            runner_up=runner_up,
            runner_up_score=runner_up_score,
        )

        if top_score < self.threshold:
            base.reason = "below_threshold"
            return base
        # An exact hit is never ambiguous, even if a roster neighbor scores close.
        if (
            candidate != top_call
            and runner_up is not None
            and top_score - runner_up_score < self.ambiguity_margin
        ):
            base.reason = "ambiguous"
            return base

        entry = self._by_callsign[top_call]
        base.matched = True
        base.callsign = entry.callsign
        base.name = entry.name
        base.position = entry.position
        return base


PHONETIC_ALPHABET: list[str] = [
    "alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel",
    "india", "juliet", "kilo", "lima", "mike", "november", "oscar", "papa",
    "quebec", "romeo", "sierra", "tango", "uniform", "victor", "whiskey",
    "xray", "yankee", "zulu", "niner",
]
"""Spoken once, biases every callsign spelled from it -- see bias_terms."""


_LETTER_TO_PHONETIC = {
    "A": "alpha", "B": "bravo", "C": "charlie", "D": "delta", "E": "echo",
    "F": "foxtrot", "G": "golf", "H": "hotel", "I": "india", "J": "juliet",
    "K": "kilo", "L": "lima", "M": "mike", "N": "november", "O": "oscar",
    "P": "papa", "Q": "quebec", "R": "romeo", "S": "sierra", "T": "tango",
    "U": "uniform", "V": "victor", "W": "whiskey", "X": "xray", "Y": "yankee",
    "Z": "zulu",
}
_DIGIT_TO_SPOKEN = {
    "0": "zero", "1": "one", "2": "two", "3": "three", "4": "four",
    "5": "five", "6": "six", "7": "seven", "8": "eight", "9": "niner",
}


def _spell_phonetically(callsign: str) -> str:
    return " ".join(
        _LETTER_TO_PHONETIC.get(ch, _DIGIT_TO_SPOKEN.get(ch, ch)) for ch in callsign
    )
