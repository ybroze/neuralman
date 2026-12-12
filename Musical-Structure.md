# Musical Structure of the Corpus

What the NES-MDB register logs turn out to contain, measured rather than
assumed. Everything here comes from `score.py`, which reads a register log as
notes, voices and bars, over the 2,400 USA songs the corpus is restricted to.

Numbers are reproducible from the corpus; the method is named beside each so a
wrong one can be re-run rather than argued about.

## The instrument is four tracks

Two pulses and a triangle for three-part writing, noise for percussion. No DMC
and no expansion audio — a decision, not a gap. The DMC's samples live in
cartridge ROM the logs do not carry, and three melodic voices is both what the
hardware gives and what Huron argues is the ceiling for hearing parts as
independent.

Register medians across the Mega Man soundtracks, and the share of each voice's
pitches inside Huron's strong-toneness band (about F2–G5, MIDI 41–79):

| Voice | Role | Median | Inside the band |
|---|---|---|---|
| Pulse 1 | melody | MIDI 73 (C#5) | 83.3% |
| Pulse 2 | counter-voice | MIDI 67 (G4) | 91.9% |
| Triangle | bass | MIDI 54 (F#3) | 98.0% |

Three melodic voices are *sounding* 85.9% of frames (two 9.2%, one 4.9%).
Sounding is not the same as being heard as separate — see the fusion axis below.

## Meter: 4/4, with real exceptions

Of 942 loops that resolve to bars, **840 are 4/4 (89%)**, 69 are 12/16 (3/4 or
6/8), 21 are 2/4 and 12 are 24/16.

The bar length cannot be recovered from the loop length alone. A 1920-frame
loop divides exactly into twenty bars at 150 BPM, fifteen at 112, or twelve at
90 — all whole numbers. An earlier attempt picked the lowest tempo in range as
a tie-break and produced a bars-per-loop distribution dominated by multiples of
three, with a suspiciously low repeat rate. Both were artifacts of misplaced
bar lines.

What settles it is **note onsets**: they are spaced in whole sixteenths, so the
commonest gap between consecutive onsets is the sixteenth or a small multiple
of it. `score.meter_of` takes the candidate that explains the most gaps,
divides the loop into whole bars, and implies a musical tempo — trying 4/4
first, because the alternatives would also "fit" a great deal of 4/4 music.

| Track | 16th | Bar | Tempo | Loop |
|---|---|---|---|---|
| Mega Man 1, Wily Stage 1 | 6 frames | 96 | 150.2 BPM | 20 bars |
| Mega Man 2, Metal Man | 6 frames | 96 | 150.2 BPM | 24 bars |
| Mega Man 2, Wily Stage 1 | 5 frames | 80 | 180.3 BPM | 56 bars |
| Silver Surfer, Title | 7 frames | 112 | 128.8 BPM | 48 bars |

## The frame rate is 60.0985 Hz, not 60

`1789773 × 3 ÷ (341 × 262)`. The 0.16% error matters: at 60.0 only **4 of 110**
Mega Man loop lengths looked like a whole number of frames, and at the true
rate **105 of 110** are exact integers. The wrong constant was smearing the one
piece of structural annotation the corpus ships with.

(`nsf.py` still defines `NTSC_FRAME_RATE = 60.0`; `score.py` computes the true
value. Unifying them changes the NSF header's play period and the tick
bucketing, so every rendered file shifts slightly in speed — a deliberate
change on its own, still outstanding.)

## Loops are the form

VGM headers carry a loop offset at `0x1C` and a loop length at `0x20`, which
`vgm.py` originally ignored. **110 of 160 Mega Man tracks have one.** The 50
without are exactly the jingles — Game Start, Stage Clear, All Stage Clear —
which genuinely do not loop, so the annotation is meaningful rather than
missing at random.

So the form of a looped piece is given, not inferred: an intro of
`total − loop` frames, then a loop that repeats forever. A stage theme is not a
sequence with an ending; it is a cycle, and the Schenkerian `Ursatz` — a theory
of closure — is the wrong plan grammar for it.

## The four-bar phrase is the unit

Loop lengths, in bars: `8:85  16:82  24:72  4:70  12:67  20:35  6:34  32:32`.
Multiples of four dominate.

Within a loop, **15% of bars repeat an earlier bar exactly** (pitch and rhythm),
and **32% repeat an earlier bar's rhythm exactly**. How far back:

```
   1 bar    3.6%  ##
   2 bars  13.0%  #######
   3 bars   2.8%  #
   4 bars  29.9%  #################
   6 bars   6.5%  ###
   8 bars  16.1%  #########
   odd lags 5, 7, 9      about 1% each
```

Repetition clusters at lag 4, then 8, then 2; odd lags are essentially absent.
That is periodic phrase structure, and it has a direct consequence for
generation: **a third of the material is literal restatement.** A model that
emits bars one at a time has to re-invent sameness and will approximate it,
which is how generated music turns to mush. The generator should emit phrases
and a repeat plan.

## The fusion axis: where the artistic expression lives

Huron's principles say two voices fuse into one perceived line when their
onsets coincide and the interval between them stays fixed — parallel motion
plus onset synchrony. Both are measurable: the share of pulse 1 onsets that
coincide with a pulse 2 onset, and the standard deviation of the interval
between them when they do.

| | Onset sync | Interval SD |
|---|---|---|
| Follin, Silver Surfer (n=6) | 20.5% | 9.26 st |
| Follin, Solstice (n=4) | 25.8% | 7.99 st |
| Capcom, Mega Man 1–2 (n=32) | 68.7% | 4.02 st |

Across 1,329 measurable songs the median is 64%, quartiles 37–90%. Ranked by
game (115 games with four or more songs):

```
most contrapuntal                      most fused
 16.5%  Super C                         88.0%  Super Mario Bros 3
 20.5%  Silver Surfer                   88.7%  Robocop
 20.6%  Castlevania III                 92.5%  S.C.A.T.
 23.4%  Contra                          97.7%  The Karate Kid
 25.8%  Solstice                       100.0%  Mighty Bomb Jack
```

The contrapuntal end is Konami and Follin; the fused end writes one line
doubled. Mighty Bomb Jack is 100% synchronous with an interval SD of 0.78 —
every pulse 2 note attacks with pulse 1, a fixed distance away, for the whole
soundtrack. That the ranking agrees with received musical opinion is the best
evidence the metric measures something real.

Mega Man sits mid-field: `MM1 68.3  MM2 69.0  MM3 62.3  MM4 63.4  MM5 71.5
MM6 50.5`.

Note density does *not* separate the two camps (Follin 38.8 notes/sec, Capcom
34.9), and neither does pitch-class count. The difference is voice
independence alone.

This makes "how contrapuntal is this piece" a **conditioning dial** rather than
a hope — one number, with the two most admired NES composers at one end and
the workmanlike soundtracks at the other.

## A driver idiom that corrupts naive note extraction

Capcom's driver zeroes a channel's timer registers one frame **before** writing
the real pitch:

```
f24    $4002=00  $4003=00  $4006=00  $4007=00  $400A=00  $400B=00
f25    $4002=FE  $4003=08  $4006=2E  $4007=09  $400A=2E  $400B=09
```

Both frames write a length-counter register, so both look like note onsets. A
period below 8 silences the chip, so the first is the **note-off that
articulates the gap** and only the second starts a note. Reading both as onsets
invented a silent note before every real one: Dr. Wily Stage 1 came out as 763
notes, 301 of them unplayable, instead of 462.

## Corrections worth keeping visible

- **"Capcom writes three-voice counterpoint 86% of the time" was wrong.** Three
  voices are sounding that often, but in Dr. Wily Stage 1 the two pulses move
  in parallel thirds with identical rhythm — maximal fusion, one thickened
  line. Sounding voices are not perceived voices, which is the distinction the
  fusion axis exists to measure.
- **"The bass runs hardest" was inflated.** The triangle does lead on note
  count (162 against pulse 1's 128 in Wily Stage 1), but the raw corpus figure
  of 36,801 against 23,891 double-counted the zero-then-set idiom above.
- **"About 8 tokens per note onset"** is an underestimate for the same reason:
  roughly half the counted retriggers are note-offs, so the real figure for the
  register-level representation is nearer 16 tokens per note. It needs a
  recount.
- **Validation of the trained model was measuring the wrong thing.** NES-MDB's
  split holds out 18 entire games with zero overlap in the training set, so
  every validation window carries a conditioning tag the model never saw.
  The 31× train/valid gap is substantially that artifact, and there is
  currently no in-distribution validation at all.

## Decisions taken

- Four tracks, three-part counterpoint plus noise percussion. No DMC, no
  samples, no expansion audio.
- Thirty-second-note grid, for room below the sixteenth.
- Pulse 1 and 2 may trade melody and counter-voice, or stay fixed. Which one a
  piece does is part of the art, and the fusion axis measures it.
- Functional diatonic harmony, chromatic mediants allowed.
- No Lakh MIDI pretraining.
- Hierarchical generation: plan first, notes second — but with a loop-and-phrase
  grammar, not a Schenkerian `Ursatz`.

## Reading

- Huron, *Voice Leading: The Science Behind a Musical Art* (MIT Press) —
  voice-leading rules derived from perceptual principles. The fusion axis above
  is his onset-synchrony and pitch-co-modulation criteria, made numeric.
- Broze, *Animacy, Anthropomimesis, and Musical Line* (Ohio State, 2013) —
  music as animacy cues: voice, gait, language. The three cues map onto what
  this project lacked: voice identity, meter, and phrase syntax. Chapter 4's
  voice numerosity is why fusion matters, not just counts.
- Schenker: *Harmonielehre* (1906) and *Kontrapunkt* (1910, 1922) are US public
  domain and OCR'd scans are on archive.org. *Der freie Satz* (1935), where the
  levels and the `Ursatz` actually live, is **not** US public domain until 2031.
  `Urlinie` appears 165 times in *Das Meisterwerk* (1925) and not once in the
  earlier volumes.
- Kirlin, *A Data Set for Computational Studies of Schenkerian Analysis* (ISMIR
  2014) — 41 excerpts, MusicXML plus a parseable analysis tree, CC-BY, at
  `https://www.cs.rhodes.edu/~kirlinp/dissdata.zip`. Ni-Hahn et al. 2024
  (arXiv:2408.07184) extends it past 140.
