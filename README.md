# neuralman
Playing with neural networks to generate MegaMan music.

Yet another work in progress that may or may not turn into something
interesting.

This is published publicly at [neuralman.net](https://neuralman.net).


## NES Audio Processing Unit (APU)

Two good references:
  * [http://wiki.nesdev.com/w/index.php/APU](http://wiki.nesdev.com/w/index.php/APU)
  * [http://nesdev.com/apu_ref.txt](http://nesdev.com/apu_ref.txt)


### Memory-mapped Registers

To create sound on the NES, assembly code writes to addresses `$4000` through
`$4017` of the 2a03 CPU. The sound is actually produced by the CPU reading
instructions that have been placed in these registers.

A trained neural network would seem more likely able to develop its own idea
of what kind of sound should be output by the APU, rather than how 6502
assembly itself works. After all, the former is the nonsemantic musical output
we seek, and the latter is the expressive and grammatical semantic tool that we
use. Let's target the output!

The problem arises, however: NSF files contain assembly code to be executed,
not actual performances. We want to train against the raw words, and develop
code to produce NEW performances. This means we'll need to build (or find) a
way to record the NES APU performance, and a way to programmatically generate
(unoptimized) assembly code to reproduce register states.

> **Found it, and built the other half.** Donahue et al. did the recording in
> 2018 — see [NES-MDB](#the-corpus) below. Emitting 6502 to replay a
> performance on real hardware is [the driver](#the-driver-nsfpy). Both halves
> of that paragraph are now closed, and the model does target the output
> directly: its vocabulary *is* the register writes.


## Computer Composition

### Recurrent Neural Networks
RNNs have been used to understand visual images by artifically adding a time
component -- essentially, sweeping across the image as one would a cushion with
a Hoover's hose. So, it seems natural that RNNs ought to be applicable to time
based arts like music.

But music, while perceived and locally conceived based on short-term temporal
coherence, isn't really *composed* this way. Instead, oughtn't the time-based
component mimic the composer's time? Looked at this way, we should be able to
similarly sweep over a piano roll representation, and construct things that
way, right?

I wonder who has done this.


## Modeling

"Music box" is probably sufficient for a first pass. No need for duration; the
hard part is getting the attacks correct.


---

# What's Built

A Mega Man music generator in four pieces: a corpus of real APU register
writes, a sound driver that turns them into a playable NSF, the reference NES
emulator to hear it, and a small transformer that writes new ones.

```
NES-MDB VGM ──> register tokens ──> transformer ──> register tokens
 (register log)     (data.py)        (model.py)           │
                                                          v
                              wav <── libgme <── .nsf <── 6502 + register log
                                     (gme.py)            (nsf.py)
```

The representation is the chip's own interface the whole way through. Nothing
in this pipeline knows what a note is: the model's tokens are
`(register, value)` writes, and the driver is a replay engine. "Getting the
attacks correct" turned out to be exactly a question of *not* abstracting over
the registers — see [The Representation](#the-representation-datapy).

## The Corpus

[NES-MDB](https://github.com/chrisdonahue/nesmdb) (Donahue, Mao & McAuley,
[ISMIR 2018](https://arxiv.org/abs/1806.04278)) is 5,278 songs from 397 NES
games. It publishes several formats; this uses the **raw VGM** — a timestamped
log of every write the game's own sound driver made to the APU, at full time
resolution. The score formats are resampled to 24 Hz and are lossy in a way
that matters (below).

The corpus is restricted to **USA releases**: 173 games, 2,400 songs. The
reason is hardware, not taste. Expansion audio (FDS wavetable, VRC6, VRC7,
MMC5, Namco 163, Sunsoft 5B) needs the Famicom cartridge audio pin, which the
NES does not have — so a USA cartridge is necessarily plain 2A03, which is the
only chip the driver here implements. Checking it empirically: of 480 sampled
USA songs, **zero** write a register outside `$4000-$4017`.

A ROM set under `roms/NES Fullset/USA/` is the authority on which releases those
are. Matching its titles to NES-MDB's needs a little normalization — the ROM set
writes `Guardian Legend, The (USA)` where NES-MDB writes `TheGuardianLegend` —
after which the unmatched remainder is almost purely Famicom exclusives (Mother,
Fire Emblem Gaiden, Ys, Lagrange Point, Captain Tsubasa).

All six NES Mega Man soundtracks survive the filter, 160 tracks:

| | | | | | |
|---|---|---|---|---|---|
| MegaMan 16 | MegaMan2 26 | MegaMan3 24 | MegaMan4 30 | MegaMan5 27 | MegaMan6 37 |

Only 173 of the 677 USA titles have music in NES-MDB, so coverage — not the ROM
set — is the binding constraint.

## The Driver (`nsf.py`)

Writes a real `.nsf`: 128-byte header, 58 bytes of hand-assembled 6502, and a
register log.

The play routine reads one tick — a count byte, then that many
`(register, value)` pairs — and writes each to `$4000 + register`. A tick that
changes nothing costs one byte. `init` only points a zero-page cursor at the
stream: an NSF player clears `$4000-$4013` and sets `$4015`/`$4017` before
calling it, and after that the log's own writes are authoritative.

The stream is paged in 4 KB banks through a window at `$9000`, so length is no
longer a constraint: a count byte of `0xFE` closes a bank and the driver pages
in the next one without costing a frame. Silver Surfer's title theme needs
49.7 KB and plays. The ceiling is now the one-byte bank number — 255 banks,
about 45 minutes.

`dedupe` drops writes that re-send a register's current value, which halves the
stream and is what keeps a full-resolution 60 Hz log inside 32 KB.

**The length-counter registers are exempt, and that exemption is the whole
ballgame.** Writing `$4003/$4007/$400B/$400F` reloads its channel's length
counter, restarts the phase and sets the envelope start flag — so re-sending an
*identical* value there restarts the note. That is how a driver articulates a
repeated pitch. Deduping them was silently discarding **22% of all retriggers**
(1,828 across ten Mega Man tracks) and smearing the notes together.

A correction to an earlier version of this file, which is worth keeping
visible: it claimed "rests never touch `$4015`", on the theory that clearing an
enable bit forces a length counter to zero. The premise is true and the
conclusion was backwards — *that zeroing is the gap*. The real Capcom driver
writes `$4015` 1,345 times in Wily Stage 1, and channel gating is precisely
where the note separation lives. Avoiding it was the articulation bug, not a
fix for one.

Output is a genuine NSF: it plays in any chiptune player, and on hardware.

## The Synthesizer (`gme.py`)

[game-music-emu](https://github.com/libgme/game-music-emu) — blargg's `Nes_Apu`,
the implementation most chiptune players are built on — bound with `ctypes`, so
there is no subprocess and the audio never round-trips through a file.
`gme.stems()` mutes voices to give one wav per APU channel.

### Why not a hand-written synth

There was one here: duty sequencers, a 32-step triangle, a 15-bit LFSR, the
nonlinear mixer, output filters, 268 lines, 59 passing tests. It is deleted.

It sounded wrong, and the tests could not tell. It had a phantom 440 Hz
highpass that does not exist on the NES ([the hardware has one highpass, at
90 Hz](https://www.nesdev.org/wiki/APU_Mixer)), which gutted the bass register.
The tests all passed because they tested the chip's logic faithfully and said
nothing about the analog stage — and worse, a spectral test *did* flag the
symptom and got loosened to accommodate it.

Correctness here decomposes better than it tests: the register writes are
checked exactly, and everything downstream is somebody else's twenty-year-old
reference implementation. That is strictly less code that can be subtly wrong.

## The Representation (`data.py`)

One token per `(register, value)` pair that actually occurs in the corpus, plus
run-length wait tokens for the ticks between writes. **Exactly invertible**
(there is a test), because the model's output goes straight to the chip's pins
with nothing in between to notice a lossy round trip.

```
GAME_225_MegaMan2 <bos> W_15_0F W_00_BF W_02_FD W_03_F8 WT_1 W_02_FE WT_4 ...
```

2,634 symbols: 2,426 observed register writes, 32 waits, 173 game tags, 3
special. A median song is ~2,100 tokens at 60 Hz.

Nothing is quantized and nothing is reconstructed into notes, which is the
point. The 24 Hz score formats destroy exactly what this keeps: for Wily Stage 1
they render notes as 4 frames with a 2-step envelope decay out of 15, and **149
of 204 pulse onsets have no silent frame before them at all**. The attacks
survived resampling; the gaps did not. In the raw log the same track has 3,848
writes to `$4002` alone (≈50/s — that is vibrato), 579 retriggers on `$4003`,
and `$4000` never reaching zero — proving the articulation was never in the
volume envelope, so no amount of modeling the envelope could recover it.

| | 24 Hz score | 60 Hz register log |
|---|---|---|
| note gating (`$4015`) | gone | kept |
| vibrato (`$4002` ≈50/s) | aliased | kept |
| retriggers (`$4003`) | gone | kept |
| tokens / song (median) | ~1,300 | ~2,100 |

## The Model (`model.py`)

A 10.8M-parameter decoder-only transformer: 6 layers, 6 heads, 384 dim, **2048
context**, dropout 0.15, weight-tied head, fused causal attention.

2048 tokens is ~14 seconds of music at 60 Hz, which is long enough for a phrase
rather than just a texture.

Deliberately small, and *not* scaled up alongside the context. The corpus is
~10M training tokens, so at 10.8M parameters the model is already carrying about
one parameter per token; a bigger one would memorize Mega Man 2 and hand it
back, which is a worse outcome than one forced to generalize.

Mega Man is a **prompt, not a dataset**. Training on 160 tracks alone is far too
little; training on all 2,400 with a per-game conditioning tag means the model
learns NES music generally and `--game 225_MegaMan2` steers it. Fine-tuning on
the subset is then two flags, not a second code path.

# Usage

```sh
brew install game-music-emu          # or: apt install libgme-dev
uv sync

uv run neuralman fetch               # NES-MDB VGM register logs
uv run neuralman build               # tokenize to data/{train,valid,test}.npz
uv run neuralman render MegaMan2 --limit 3 --stems   # ground truth, as .nsf + .wav
uv run neuralman games MegaMan       # conditioning tags

uv run neuralman train --out models/nes.pt --block-size 2048 --batch-size 16
uv run neuralman train --out models/megaman.pt \
    --init-from models/nes.pt --only MegaMan --steps 1200 --learning-rate 1e-4

uv run neuralman sample models/megaman.pt --game 225_MegaMan2 --count 5
uv run pytest
```

`build` needs the ROM set present to resolve the USA filter; `fetch` only
downloads NES-MDB.

`render` is the control: it puts real Mega Man through the same driver and
emulator the model's output goes through, so anything that sounds wrong is the
model's fault and not the chip's.

# What's not done

- **No DMC channel, by design.** Its samples live in cartridge ROM the logs do
  not carry, and the instrument is deliberately four tracks: two pulses and a
  triangle for three-part writing, noise for percussion. No samples.
- **No expansion audio**, which is what confines the corpus to USA releases. FDS
  and VRC6 games are in NES-MDB and are excluded here; supporting them means
  NSF expansion flags and a wider register range.
- **No Lakh MIDI pretraining.** LakhNES's main result is that pretraining on
  9,000 hours of generic MIDI and fine-tuning on NES beats training on NES
  alone. A 5 GB download and an ensemble-mapping pipeline.

- **No composer conditioning.** NES-MDB ships composer metadata; tagging by
  Matsumae vs. Tateishi rather than by cartridge might steer better.

# License

Copyright 2026 Yuri Broze. Licensed under [Creative Commons Attribution 4.0
International](LICENSE) (`CC-BY-4.0`): use it, change it, build on it,
commercially or not, so long as you credit the source.

**Scope.** That covers the code, the prose and the measurements in this
repository. It does *not* cover `research/`, which holds other people's work
under its own terms — Schenker's texts are public domain, Kirlin's analysis
data is CC-BY with its own attribution; see
[research/Sources.md](research/Sources.md). It also does not cover the NES-MDB
corpus or the ROM set, neither of which is distributed here.

Creative Commons [does not recommend](https://creativecommons.org/faq/#can-i-apply-a-creative-commons-license-to-software)
CC licences for software, since they carry no patent grant and say nothing
about source versus binary distribution. That is a considered choice here, not
an oversight: this is a research repository whose most reusable part is what it
measured.
