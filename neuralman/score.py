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

GRID = 32  # thirty-second notes to the bar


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


def frames_per_bar(loop_frames: float, low_bpm=90.0, high_bpm=180.0) -> int | None:
    """Infer bar length from a loop, which is a whole number of bars.

    A loop divides evenly into bars and a bar divides evenly into thirty-second
    notes, so the bar is `GRID * n` frames for some integer n. Several n fit;
    the one whose quarter-note tempo is musical wins.
    """
    best = None
    for per_grid in range(1, 33):
        bar = GRID * per_grid
        bars = loop_frames / bar
        if abs(bars - round(bars)) > 0.02 or round(bars) < 1:
            continue
        bpm = 60 * NTSC_FRAME_RATE / (bar / 4)
        if low_bpm <= bpm <= high_bpm and (best is None or bpm < best[1]):
            best = (bar, bpm)
    return best[0] if best else None
