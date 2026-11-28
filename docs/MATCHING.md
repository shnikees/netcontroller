<!-- Split out of README.md, which had grown to a thirty-minute read. -->

# Callsign matching

**TL;DR**

- The roster is a CSV of `callsign`, `name`, `tactical`, `position`, `sources`.
- An FCC callsign is matched fuzzily, because the model mangles it in
  predictable ways. A tactical call ("Bike 4") is matched exactly, because "Bike
  4" and "Bike 7" are one character apart.
- A tactical call names the speaker only where the net's protocol puts one: at
  the opening, as the second call of "Net Control, Bike 4", or after "this
  is". Said anywhere else, it's a mention. "Net Control" at the opening is
  treated as the station being called.
- The FCC callsign wins any disagreement. When in doubt the line stays
  unmatched, because a wrong station is worse than none.

The roster, how a spoken callsign becomes a match, and the two things that
identify a station when the callsign itself is unusable.

## The roster

Columns are read by name when the file has a header, so the order does not
matter and anything but `callsign` can be left out:

```csv
callsign,name,tactical,position,sources
W6ABC,Alice,Net Control|NCS,Start/Finish,Repeater
K7XYZ,Bob,Bike 4,Area C - Mile 3 to Mile 7,Repeater
N5DEF,Carol,SAG 2,Water Station 3,Repeater;Simplex
KJ6TUV,Frank,Sweep,,
```

**`tactical`** is what the station is called on air. Several spoken forms can
be given, separated by `|`. See [Tactical calls](#tactical-calls) for when one
is trusted.

**`position`** is where the operator is posted. On an event net this is the
point of identifying them at all — the callsign is how net control knows where
a transmission came from — so it shows on every line and in the exported log:

```
[19:04:12] N5DEF (Mile 8 / Carol): rider down, need medical at my location
```

**`sources`** is which receivers to expect them on, separated by `;` or `|`
(a comma would break the CSV). Lines starting with `#` are comments, so a
station who is away can be commented out rather than deleted.

Files without a header still work and are read as `callsign, name, sources,
position`. A tactical column needs the header.

## Tactical calls

On an event net most transmissions identify by tactical call, with the FCC
callsign at the end or only every ten minutes. The protocol this follows: a
field station opens with its own tactical and closes with its FCC callsign.

```
Bike 4, rider down in area C, KM7XYZ
```

**When a tactical call names the speaker:**

| Transmission | Speaker | Why |
|---|---|---|
| "Bike 4, rider down in area C" | Bike 4 | opens with its own call |
| "Net Control, Bike 4" | Bike 4 | calling pattern: called, then caller |
| "Bike 4, Net Control" | Net Control | the same pattern, the other way round |
| "Net Control, this is Bike 4" | Bike 4 | self-identification |
| "This is Net Control, all stations" | Net Control | self-identification |

**When it does not:**

| Transmission | Result | Why |
|---|---|---|
| "Rider heading to Bike 4's area" | unmatched, *heard "Bike 4"* | a mention, not an opening |
| "Bike 4, go ahead" | unmatched | `go ahead`, `stand by` and `say again` mark the opening call as the one being spoken to |
| "Net Control, 8-7" | unmatched | the caller's own call was misheard, and net control at the opening is the station being called |
| "Net Control, this is sweet" | unmatched | the same, after "this is" |
| "Bike 3, rider down" with only Bike 4 on the roster | unmatched | numbers are matched exactly |

**The FCC callsign wins.** It is the legal identification and comes last, so
when the opening tactical and the closing callsign disagree ("Bike 4, go ahead,
W6ABC"), the callsign is the speaker. A line identified by tactical alone shows
*by tactical* on the dashboard.

**Rendering is allowed, a different number is not.** "Bike 4", "bike four",
"Bike-4", "Bike #4", "Bike Station 4" and "Bike4" all match. So do the two
number homophones the engines were seen writing: "to"/"too" for 2 and
"for"/"fore" for 4 ("Net control, sag to"). Nothing else is accepted.

**Known hazards, measured on synthetic speech:**

- **"Aid" is written as "8"** by both engines ("8-3", "81, 810"). A roster that
  uses Aid stations will see most of those calls unmatched. Not fixed, because
  accepting "8" would collide with every number on the net.
- **Unusual words get misheard.** "SAG reception" came back as "Sagri section",
  and "Bike 2" as "Spike 2" and "FY2". Those are safe failures (unmatched) but
  frequent ones. Plain words make better tactical calls.
- **Net control's replies without an ID.** "Bike 2, copy" from net control,
  with no callsign, reads as Bike 2 speaking. Net control saying its own call
  ("Bike 2, Net Control, copy") avoids it.

A tactical call on two roster entries is ignored for both, with a warning at
startup. A roster typo should cost unmatched lines, not wrong ones.

## How callsign matching works

This is the part worth understanding, because it is where the app earns its
keep. Whisper does not know your net; it hears "kilo delta niner mike november
oscar" and writes something approximate. Four stages fix that:

1. **Normalize** — phonetics become letters, spoken digits become numerals,
   filler ("this is", "net control", "over") is stripped. The tables in
   `callsign_match.py` include the ways Whisper actually mangles phonetics, and
   handle words it runs together (`alfabravo` → `A B`).
2. **Extract** — pull tokens shaped like a US callsign (1–2 letters, a digit,
   1–3 letters).
3. **Match** — fuzzy-match against the roster with `rapidfuzz`.
4. **Accept or flag** — a match is accepted only if it clears
   `roster.threshold` *and* no other roster entry is within
   `roster.ambiguity_margin` of it.

That last rule is deliberate. One wrong character in a five-character callsign
scores 80, so the default threshold of 78 forgives a single Whisper slip. But
if two roster entries are equally plausible, the app flags the line
**unmatched** rather than guessing — a wrong callsign in the log is worse than
a blank one, because net control will not notice the wrong one. Unmatched lines
show the callsign the app *heard*, so it can be resolved by ear.

### Spelling without phonetics

The phonetic alphabet is the exception outside a formal net, not the rule. On a
conversational net people say "kay jay seven jay ex em", and a recording of a
real repeater confirmed it. Left alone, that produced *no candidate at all* --
worse, a mixed rendering like "kay jay seven juliet xray mike" silently dropped
the prefix and kept the rest.

Letter names are handled, but only inside a **run**. Every one of them is also
an ordinary English word -- *see, you, are, be, ex, em, why* -- so converting
them wherever they appear would manufacture callsigns out of "see you at
eight". A run has to be at least three tokens, contain a digit, and hold two
letters before any of it is read as spelling. Phonetics count towards a run
without needing conversion themselves, because people mix the two freely.

There is a second backstop: nothing without a digit is callsign-shaped, so even
a false run cannot become a candidate. "I see you over there" stays English.

"double u" is merged first, since W is common in US callsigns and two tokens
would otherwise split the run in half.

Measured honestly, this recovered only two extra callsigns across 223
transmissions of real audio -- Whisper usually writes spoken letters as letters
("KJ7EXM") rather than spelling them out. It closes a category of silent
failure rather than moving a number.

## Homophones

"For" is a preposition in "standing by for traffic" and a 4 in "alpha for
bravo". The normalizer converts an ambiguous word to a digit only when it sits
between two spelling tokens, which is where a callsign's digit always sits.
Ordinals are handled the same way, because Whisper reliably turns a spoken
digit between two phonetics into one ("november five delta" → "november fifth
delta").

### Corrections, and what the app learns from them

Click any callsign in the dashboard and pick the right station. Three things
happen:

1. The log line is fixed, and marked `✓ corrected` — the export keeps a note of
   what the matcher originally said, so the record still shows where it was
   wrong.
2. The correction is appended to `feedback.jsonl` (transcript, what was heard,
   what it actually was).
3. The matcher **learns the alias**, so the next time that station is mangled
   the same way, it matches on its own.

That third step is the point. If Whisper reliably hears `KJ6TUV` as `E3Z` on
your repeater, you fix it once and the app has it from then on — including
after a restart, since aliases are replayed from the log at startup.

A learned match shows `✓ learned` rather than `✓ corrected`, so you can always
tell which lines the machine got by itself and which came from an alias.

Aliases only ever point at stations on your roster, are dropped automatically if
you remove a station from `roster.csv`, and override even an "ambiguous"
refusal — an operator's word beats the fuzzy matcher's. Set
`roster.learn_aliases: false` to keep logging corrections without applying them.

`feedback.jsonl` is also your labelled dataset: each line pairs Whisper's
output with a human-confirmed callsign, which is exactly what a fine-tuning run
would need later. Back it up alongside `roster.csv`; it is gitignored because
it contains real net traffic.

### Tuning it for your net

`test_callsign_match.py` has a "Regressions from real transcripts" section
holding verbatim Whisper output. When your net turns up a new mis-transcription:

1. Add the exact string as a test case.
2. Add the missing spelling to `PHONETIC_MAP` / `AMBIGUOUS_DIGIT_MAP`.
3. Run `pytest` and confirm nothing else broke.

## Recognising a station by voice

> **Measured, and it does not currently work well enough to use.** Over 194
> clips from 24 nets, same-callsign pairs beat different-callsign pairs 59.6% of
> the time against a 50% baseline. The signal is real and far too weak to
> identify anybody. `voice.enabled` stays off, and the likeliest cause -- a
> hand-rolled feature front end rather than the audio itself -- is item 4 in
> [STATUS.md](STATUS.md#worth-doing-next). What follows describes how the
> feature works, not a claim that it does.


Everything above works on what was *said*. This works on *who said it*, for the
case nothing else can reach: **a transmission with no usable callsign in it**.
"Back to you, net control" stays unmatched no matter how good transcription
gets — but it is still Frank's voice, and Frank checked in ten minutes ago.

```yaml
voice:
  enabled: true
```

The training data is already being produced. Every clean roster match, and
every line you correct by hand, is a labelled (audio, callsign) pair. Profiles
persist in `voices.json`, so the system knows more voices every week without
anyone doing anything extra.

The clips behind each profile are kept too (`voice.keep_audio`, on by
default). Embeddings from two different models are not comparable, so without
the audio, changing the embedder later would void every profile and enrolment
would start from nothing. With it, `python tools/rebuild_voices.py` re-embeds
everything in a single pass — and `--compare` scores two embedders on
identical clips, which is the only fair way to test one. Budget about a
megabyte per station.

**Suggestions only, and only on unmatched lines.** An unmatched row shows
`sounds like KJ6TUV?` — one click confirms it, through the same correction path
as any manual fix, which also learns the alias *and* the voice. A voice match
never overrides a callsign that was actually heard and never fills one in
silently, because the failure modes are real: FM narrowband flattens the
features that distinguish speakers, two operators share one radio, and a
relayed transmission is somebody else's voice entirely.

`min_similarity` (0.82) is the number to tune against your own net; it is the
one thing no amount of synthetic testing can set correctly. Start high — a
suggestion you have to think about is worse than no suggestion.

## Getting an ONNX speaker model

`voice.backend: onnx` needs a model, and the path in the config starts empty
because a 25 MB download does not belong in the repository. A known-good one:

```bash
mkdir -p models
curl -L -o models/speaker.onnx \
  https://huggingface.co/Wespeaker/wespeaker-ecapa-tdnn512-LM/resolve/main/voxceleb_ECAPA512_LM.onnx
```

That is wespeaker's ECAPA-TDNN trained on VoxCeleb2 -- 80-dimensional features
in, a 192-dimensional embedding out. The adapter inspects the model and works
out how to feed it, so a different export has a fair chance of working without
a code change.

Check it discriminates before trusting it. Embed a few clips of different
people and look at the cosine similarities: they should spread over something
like 0.1-0.2. If every pair comes back above 0.98, the features are wrong
rather than the voices being alike -- that is what an un-normalised feed looks
like, and it does not raise an error.

## Which embedder

Two, chosen with `voice.backend`:

**`builtin`** (default) — log-mel cepstral statistics in numpy. Nothing to
install, runs on a Pi, and honest about being weak: 24 hand-picked numbers that
were never trained to tell one speaker from another. It also partly identifies
the *radio* rather than the operator, so a profile built from somebody's HT
breaks when they check in mobile.

**`onnx`** — a trained speaker model (ECAPA-TDNN, TitaNet, or similar) run
through `onnxruntime`: an 18 MB wheel plus a model of about the same, against
hundreds of megabytes for PyTorch or NeMo. Discriminatively trained on
thousands of speakers and augmented specifically for changes of microphone.
Download an ONNX export, point `voice.model_path` at it, and set the backend:

```yaml
voice:
  enabled: true
  backend: onnx
  model_path: models/speaker.onnx
```

It runs on the **CPU on purpose**. A speaker embedding is a small model over a
few seconds of audio — milliseconds either way — and any GPU present belongs
to Whisper.

Exported speaker models disagree about their inputs: waveform or features,
which way round the feature axes go, whether a length is passed alongside. The
model is inspected and the input built to match, so a model downloaded later
has a fair chance of working without a code change. A missing or unreadable
model logs one line and falls back to `builtin` rather than stopping the net.

**Switching backends invalidates every stored profile** — vectors from two
models mean nothing to each other. That is what the kept enrolment audio is
for:

```bash
python tools/rebuild_voices.py --compare
```

re-embeds the stored clips in one pass and scores the new embedder on the same
audio, so the two can be compared honestly rather than across two different
months of traffic.
