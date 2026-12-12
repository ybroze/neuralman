"""Read a register log as music: notes, voices, bars.

`vgm.py` and `nsf.py` deal in register writes, which is the right currency for
replaying a performance and the wrong one for composing. This module is the
other reading of the same data: when did each voice start a note, on what
pitch, for how long, and where are the bar lines.

Nothing here is a synthesis concern. The 2A03 gives three melodic voices and
one noise voice, so a piece is three-part counterpoint over a rhythm part --
that is the compositional object, and this module recovers it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

CPU_HZ = 1789773.0
NTSC_FRAME_RATE = CPU_HZ * 3 / (341 * 262)  # 60.0985 Hz, not 60

# Channel index -> (name, timer divider). The noise channel has no timer.
MELODIC = {0: ("pulse1", 16), 1: ("pulse2", 16), 2: ("triangle", 32)}
NOISE = 3
VOICES = ("pulse1", "pulse2", "triangle", "noise")

GRID = 32  # thirty-second notes to a bar of 4/4
# Sixteenths to the bar, tried in this order. 4/4 is overwhelmingly the norm in
# these games, so it wins whenever it fits; the rest are for the exceptions.
METERS = (16, 12, 8, 24)


@dataclass(frozen=True)
class Note:
    voice: str
    start: int          # frame of onset
    end: int            # frame after the last sounding frame
    pitch: float | None  # MIDI number; None for noise
    period: int          # raw timer value, kept because it is the ground truth

    @property
    def frames(self) -> int:
        return self.end - self.start


def pitch_of(period: int, divider: int) -> float | None:
    """MIDI number for a timer period, or None when the channel cannot sound."""
    if period < 8:  # the chip silences periods below 8
        return None
    return 69 + 12 * math.log2(CPU_HZ / (divider * (period + 1)) / 440.0)


def notes_of(ticks) -> list[Note]:
    """Recover notes from per-frame register writes.

    An onset is a write to a channel's length-counter register -- the write
    that reloads the length counter and restarts the envelope, which is how a
    driver articulates -- or a channel becoming audible after silence. A note
    ends when its channel is gated off, its volume reaches zero, or the next
    onset arrives.
    """
    lo = dict.fromkeys(MELODIC, 0)
    hi = dict.fromkeys(MELODIC, 0)
    vol = {0: 0, 1: 0, 2: 1, NOISE: 0}  # triangle has no volume register
    noise_period = 0
    enabled = 0
    open_note: dict[int, tuple[int, int]] = {}  # channel -> (start frame, period)
    out: list[Note] = []

    def audible(channel):
        return bool(enabled >> channel & 1) and vol[channel] > 0

    def playable(channel):
        """Whether the channel's current period can sound at all.

        Capcom's driver zeroes a channel's timer one frame before setting the
        real pitch, so each attack writes the length register twice. The first
        write is the note-off that articulates the gap -- a period under 8
        silences the chip -- and only the second starts a note.
        """
        if channel == NOISE:
            return True
        return pitch_of(period_of(channel), MELODIC[channel][1]) is not None

    def close(channel, frame):
        start, period = open_note.pop(channel)
        if frame <= start:
            return
        if channel == NOISE:
            out.append(Note("noise", start, frame, None, period))
        else:
            name, divider = MELODIC[channel]
            out.append(Note(name, start, frame, pitch_of(period, divider), period))

    def period_of(channel):
        return noise_period if channel == NOISE else (hi[channel] << 8) | lo[channel]

    for frame, writes in enumerate(ticks):
        for register, value in writes:
            channel, function = register // 4, register % 4
            if register == 0x15:
                was = enabled
                enabled = value
                for ch in list(open_note):
                    if was >> ch & 1 and not enabled >> ch & 1:
                        close(ch, frame)
            elif channel in MELODIC or channel == NOISE:
                if function == 0 and channel != 2:
                    vol[channel] = value & 0x0F
                    if channel in open_note and not vol[channel]:
                        close(channel, frame)
                elif function == 2:
                    if channel == NOISE:
                        noise_period = value & 0x0F
                    else:
                        lo[channel] = value
                elif function == 3:
                    if channel != NOISE:
                        hi[channel] = value & 0x07
                    if channel in open_note:
                        close(channel, frame)
                    if audible(channel) and playable(channel):
                        open_note[channel] = (frame, period_of(channel))
                if (
                    function != 3
                    and audible(channel)
                    and playable(channel)
                    and channel not in open_note
                ):
                    open_note[channel] = (frame, period_of(channel))

    for channel in list(open_note):
        close(channel, len(ticks))
    return sorted(out, key=lambda n: (n.start, VOICES.index(n.voice)))


def meter_of(notes, loop_frames: float, low_bpm=90.0, high_bpm=200.0):
    """Infer (sixteenth in frames, sixteenths per bar) for a looped piece.

    Note onsets are spaced in whole sixteenths, so the commonest gap between
    consecutive onsets is the sixteenth itself or a small multiple of it. The
    candidate that explains the most gaps, divides the loop into whole bars and
    implies a musical tempo wins -- and 4/4 is tried first, because it is the
    norm and the alternatives would also "fit" a great deal of 4/4 music.

    Loop length alone cannot settle this: a 1920-frame loop is twenty bars at
    150 BPM, fifteen at 112 or twelve at 90, all exactly. The onsets break the
    tie.
    """
    gaps: dict[int, int] = {}
    for voice in VOICES:
        starts = sorted(n.start for n in notes if n.voice == voice)
        for a, b in zip(starts, starts[1:]):
            if 3 <= b - a <= 48:
                gaps[b - a] = gaps.get(b - a, 0) + 1
    if not gaps:
        return None

    for per_bar in METERS:
        best = None
        for candidate in sorted(gaps, key=gaps.get, reverse=True)[:6]:
            for sixteenth in {candidate, candidate // 2, candidate * 2} - {0}:
                bar = per_bar * sixteenth
                if loop_frames and abs(loop_frames / bar - round(loop_frames / bar)) > 0.02:
                    continue
                if not low_bpm <= 60 * NTSC_FRAME_RATE / (4 * sixteenth) <= high_bpm:
                    continue
                fit = sum(n for gap, n in gaps.items() if gap % sixteenth == 0)
                if best is None or fit > best[0]:
                    best = (fit, sixteenth)
        if best:
            return best[1], per_bar
    return None
