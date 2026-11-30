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

"""Tests for identifying stations by tactical call.

The protocol under test, as the race net runs it: a field station opens with
its own tactical call and closes with its FCC callsign --

    "Aid 3, runner 214 through at 9:42, KJ7RAB"

Callsigns below are fictional placeholders in the shape of real ones; no real
roster is used here.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from callsign_match import CallsignMatcher, RosterEntry, load_roster

ROSTER = [
    RosterEntry("W6NCS", "Pat", "Net Control", tactical="Net Control|NCS"),
    RosterEntry("K7AAA", "Ann", "Aid 1", tactical="Aid 1"),
    RosterEntry("K7BBB", "Ben", "Aid 3", tactical="Aid 3"),
    RosterEntry("K7CCC", "Cy", "Aid 7", tactical="Aid 7"),
    RosterEntry("K7DDD", "Di", "Aid 10", tactical="Aid 10"),
    RosterEntry("K7EEE", "Ed", "Sweep", tactical="Sweep"),
    RosterEntry("K7FFF", "Flo", "Medical", tactical="Medical 1"),
    RosterEntry("K7GGG", "Gus", "SAG", tactical="SAG 2"),
    RosterEntry("K7HHH", "Hal", "Bike", tactical="Bike 4"),
]
MATCHER = CallsignMatcher(roster=ROSTER)


def speaker(text: str) -> str | None:
    result = MATCHER.match_tactical(text)
    return result.callsign if result.matched else None


# -- the protocol ----------------------------------------------------------


def test_an_opening_tactical_call_is_the_speaker() -> None:
    assert speaker("Aid 3, runner 214 through at 9:42") == "K7BBB"


def test_the_calling_pattern_names_the_second_call() -> None:
    """ "Net Control, Aid 3" is Aid 3 calling net control. """
    assert speaker("Net Control, Aid 3.") == "K7BBB"
    assert speaker("Aid 3, Net Control.") == "W6NCS"


def test_this_is_in_the_calling_pattern() -> None:
    assert speaker("Net Control, this is Aid 3, I have traffic") == "K7BBB"


def test_a_repeated_opening_call_is_not_read_as_a_calling_pattern() -> None:
    """ "Net Control, Net Control, Aid 3" -- calling twice is common on a busy
    net, and must not make net control its own caller. """
    assert speaker("Net Control, Net Control, Aid 3") == "K7BBB"


def test_self_identification_later_in_the_line() -> None:
    assert speaker("Good morning, this is Sweep, all runners clear") == "K7EEE"
    assert speaker("Okay, Medical 1 checking in") == "K7FFF"


def test_leading_filler_still_counts_as_opening() -> None:
    assert speaker("Uh, Aid 3, two runners through") == "K7BBB"
    assert speaker("This is Aid 3, all quiet") == "K7BBB"


def test_an_alternative_spoken_form() -> None:
    assert speaker("NCS, Aid 1") == "K7AAA"
    assert speaker("NCS here, all stations stand by") == "W6NCS"


# -- how the model writes it -----------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "Aid 3, runner through",
        "Aid three, runner through",
        "Aid-3, runner through",
        "aid 3 runner through",
        "Aid #3, runner through",
        "Aid Station 3, runner through",
        "Aid station three, runner through",
        "AID 3. Runner through",
        "Aid3, runner through",
    ],
)
def test_renderings_of_the_same_call(text: str) -> None:
    """Choices about how to write a correctly-heard call, which generalise to
    real audio -- unlike mishearings, which are not modelled here at all."""
    assert speaker(text) == "K7BBB"


# -- what must be refused --------------------------------------------------


def test_a_tactical_call_mid_sentence_is_a_mention_not_a_speaker() -> None:
    """The line that matters most: the station is being *talked about*."""
    result = MATCHER.match_tactical("Runner 214 is heading to Aid 3 now")
    assert not result.matched
    assert result.candidate == "Aid 3"
    assert result.reason == "tactical_mention_only"


def test_from_is_not_self_identification() -> None:
    assert speaker("Runner from Aid 3 just arrived") is None


def test_a_different_number_never_matches() -> None:
    """Aid 3 and Aid 7 differ by one character. A fuzzy match would confuse
    them; these are matched exactly, so a misheard number is unmatched."""
    assert speaker("Aid 7, runner through") == "K7CCC"
    assert speaker("Aid 4, runner through") is None
    assert speaker("Aid 2, runner through") is None


def test_aid_1_is_not_found_inside_aid_10() -> None:
    assert speaker("Aid 10, runner through") == "K7DDD"
    assert speaker("Aid 1, runner through") == "K7AAA"


def test_aid_1_is_not_found_inside_a_longer_number() -> None:
    assert speaker("Aid 13, runner through") is None


def test_two_stations_both_claiming_to_speak_is_refused() -> None:
    result = MATCHER.match_tactical("Aid 3 here. This is Aid 7.")
    assert not result.matched
    assert result.reason == "tactical_conflict"


def test_a_tactical_word_inside_another_word_does_not_count() -> None:
    assert speaker("Sweeping the course now") is None


def test_text_with_no_tactical_call() -> None:
    result = MATCHER.match_tactical("runner 214 through at 9:42")
    assert not result.matched
    assert result.candidate is None


def test_a_roster_without_tactical_calls_matches_nothing() -> None:
    matcher = CallsignMatcher(roster=[RosterEntry("K7BBB", "Ben", "Aid 3")])
    assert not matcher.match_tactical("Aid 3, runner through").matched


def test_a_tactical_call_on_two_entries_is_ignored_for_both(caplog) -> None:
    """A roster typo should cost an unmatched line, never a wrong one."""
    matcher = CallsignMatcher(roster=[
        RosterEntry("K7AAA", tactical="Aid 3"),
        RosterEntry("K7BBB", tactical="Aid 3"),
    ])
    assert not matcher.match_tactical("Aid 3, runner through").matched
    assert "aid 3" in caplog.text


# -- the result carries what the dashboard needs ---------------------------


def test_the_result_carries_position_and_provenance() -> None:
    result = MATCHER.match_tactical("Aid 3, runner through")
    assert result.position == "Aid 3"
    assert result.name == "Ben"
    assert result.via_tactical
    assert result.candidate == "Aid 3"


# -- FCC callsign and tactical call together, as app.py combines them ------


def identify(text: str):
    import app

    fake = SimpleNamespace(matcher=MATCHER)
    return app.Pipeline._identify(fake, text)


def test_tactical_and_fcc_agreeing_is_a_plain_fcc_match() -> None:
    result = identify("Aid 3, runner 214 through at 9:42, K7BBB")
    assert result.callsign == "K7BBB"
    assert not result.via_tactical


def test_the_fcc_callsign_wins_a_disagreement() -> None:
    """Net control answering with its own ID: the opening tactical is the
    station being addressed, and the closing callsign is who spoke."""
    result = identify("Aid 3, go ahead, W6NCS")
    assert result.callsign == "W6NCS"


def test_tactical_fills_in_when_the_callsign_was_lost() -> None:
    result = identify("Aid 3, runner 214 through at 9:42, kilo seven mumble")
    assert result.callsign == "K7BBB"
    assert result.via_tactical


def test_an_unmatched_line_shows_the_mentioned_tactical() -> None:
    result = identify("Runner 214 is heading to Aid 3 now")
    assert not result.matched
    assert result.candidate == "Aid 3"


# -- the roster file -------------------------------------------------------


def test_the_roster_reads_a_tactical_column(tmp_path) -> None:
    path = tmp_path / "roster.csv"
    path.write_text(
        "callsign,name,tactical,position\n"
        "K7BBB,Ben,Aid 3,Mile 12.4\n"
        "W6NCS,Pat,Net Control|NCS,Start\n"
    )
    entries = load_roster(path)
    assert [(e.callsign, e.tactical, e.position) for e in entries] == [
        ("K7BBB", "Aid 3", "Mile 12.4"),
        ("W6NCS", "Net Control|NCS", "Start"),
    ]


def test_a_session_written_before_tactical_calls_still_loads() -> None:
    from transcript_store import TranscriptEntry

    old = {
        "id": 1, "timestamp": "2026-08-16T12:00:00", "matched": True,
        "matched_callsign": "K7BBB", "operator_name": "Ben", "raw_text": "hi",
        "confidence": 0.9, "match_score": 100.0, "clip_duration": 2.0,
    }
    assert TranscriptEntry(**old).via_tactical is False


# -- found by running synthetic speech through both engines ----------------
#
# Each of these was a wrong station on the log before the rule that covers it.


def test_net_control_at_the_opening_is_the_station_being_called() -> None:
    """ "Net control, 8-7" -- Aid 7 calling, its own call misheard as "8-7".
    Net control was logged as the speaker; on a hub-and-spoke net the hub is
    the one being addressed at the opening. """
    assert speaker("Net control, 8-7") is None
    assert speaker("Net control.") is None


def test_net_control_is_the_speaker_when_it_says_so() -> None:
    assert speaker("This is Net Control, all stations stand by") == "W6NCS"
    assert speaker("Net Control here, all stations stand by") == "W6NCS"
    assert speaker("Bike 4, Net Control") == "W6NCS"


def test_a_misheard_caller_after_this_is_leaves_the_speaker_unknown() -> None:
    """Whisper wrote "this is sweet" for "this is sweep"."""
    assert speaker("Net control, this is sweet, last runner past mile 12") is None


def test_go_ahead_and_stand_by_mark_the_opening_call_as_addressed() -> None:
    assert speaker("Bike 4, go ahead") is None
    assert speaker("SAG 2, stand by") is None
    assert speaker("SAG 2, say again") is None


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Net control, sag to", "K7GGG"),  # Parakeet, for "SAG two"
        ("Net control, bike for, rider down in area C.", "K7HHH"),  # Parakeet
        ("SAG to, rider needs a pickup", "K7GGG"),
        ("Net control, SAG2", "K7GGG"),  # Whisper
        ("Net control, this is aid free.", "K7BBB"),  # Parakeet on air, for "three"
        ("Aid tree, runner through", "K7BBB"),
        # On air 2026-11-29: "bike" misheard, and "net" dropped from Net Control.
        ("Control type four.", "K7HHH"),
        ("Control fight for fight for Marty", "K7HHH"),
        ("Okay, back four.", "K7HHH"),
        ("Next control, bite four", "K7HHH"),
    ],
)
def test_number_homophones_written_by_the_engines(text, expected) -> None:
    assert speaker(text) == expected


def test_a_homophone_mid_sentence_is_only_a_mention() -> None:
    assert speaker("Rider took the bike to the start") is None
    assert speaker("The runner went back four blocks") is None
    assert speaker("Back to copy your born and late") is None  # not Bike 2, on air
    assert speaker("Back for the next one") is None
