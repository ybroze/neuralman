"""Read NES-MDB's raw VGM logs: what the games' own sound drivers actually did.

A VGM file is a timestamped list of register writes. For the NES that means
command 0xB4 ("write value to APU register") interleaved with wait commands
measured in 44.1 kHz samples. Nothing is inferred and nothing is resampled, so
everything the 24 Hz score formats threw away is still here: the $4015 gating
that separates notes, the $4003 retriggers that attack them, and the ~50 Hz
$4002 writes that are vibrato.

Replaying this log is both more faithful than reconstructing a score from it and
less work, because `nsf.py` already wants exactly a list of register writes per
tick.

Spec: https://vgmrips.net/wiki/VGM_Specification
"""

from __future__ import annotations

from pathlib import Path

from .nsf import NTSC_FRAME_RATE

VGM_RATE = 44100  # VGM measures time in 44.1 kHz samples, whatever the chip clock
NES_APU_WRITE = 0xB4
END_OF_DATA = 0x66

# DMC sample playback reads from cartridge ROM we do not have, so its registers
# are dropped and its enable bit is masked off rather than pointed at garbage.
DMC_REGISTERS = range(0x10, 0x14)
DMC_ENABLE = 0b10000
STATUS_REGISTER = 0x15

# Bytes consumed by each command, so parsing never desynchronizes on a chip we
# do not care about. Commands with their own rules are handled in the loop.
_FIXED_WIDTH = (
    (range(0x30, 0x40), 2),
    (range(0x40, 0x4F), 3),
    (range(0x4F, 0x51), 2),
    (range(0x51, 0x60), 3),
    (range(0xA0, 0xC0), 3),
    (range(0xC0, 0xE0), 4),
    (range(0xE0, 0x100), 5),
)


def _width(command):
    for span, size in _FIXED_WIDTH:
        if command in span:
            return size
    raise ValueError(f"unhandled VGM command {command:#04x}")


def writes(blob: bytes):
    """Yield (sample_time, register, value) for every APU write in the file."""
    if blob[:4] != b"Vgm ":
        raise ValueError("not a VGM file")
    relative = int.from_bytes(blob[0x34:0x38], "little")
    position = 0x34 + relative if relative else 0x40
    now = 0

    while position < len(blob):
        command = blob[position]
        if command == NES_APU_WRITE:
            yield now, blob[position + 1], blob[position + 2]
            position += 3
        elif command == 0x61:  # wait n samples
            now += int.from_bytes(blob[position + 1 : position + 3], "little")
            position += 3
        elif command == 0x62:  # wait one NTSC frame
            now += 735
            position += 1
        elif command == 0x63:  # wait one PAL frame
            now += 882
            position += 1
        elif 0x70 <= command <= 0x7F:  # wait 1..16 samples
            now += (command & 0x0F) + 1
            position += 1
        elif 0x80 <= command <= 0x8F:  # YM2612 sample then wait
            now += command & 0x0F
            position += 1
        elif command == END_OF_DATA:
            return
        elif command == 0x67:  # data block
            position += 7 + int.from_bytes(blob[position + 3 : position + 7], "little")
        elif command == 0x68:  # PCM RAM write
            position += 12
        elif command in (0x90, 0x91, 0x92, 0x93, 0x94, 0x95):
            position += (5, 5, 6, 11, 2, 5)[command - 0x90]
        else:
            position += _width(command)


def duration(blob: bytes) -> float:
    """Length in seconds, from the header's total sample count."""
    return int.from_bytes(blob[0x18:0x1C], "little") / VGM_RATE


def ticks(blob: bytes, rate=NTSC_FRAME_RATE) -> list[list[tuple[int, int]]]:
    """Group the register writes into one bucket per tick at `rate` Hz.

    Writes that the driver issued inside a single frame land in the same tick,
    in their original order, which is all the ordering that matters: the chip
    only sees the final value of each register per frame anyway.
    """
    collected: list[list[tuple[int, int]]] = []
    for sample_time, register, value in writes(blob):
        if register in DMC_REGISTERS:
            continue
        if register == STATUS_REGISTER:
            value &= ~DMC_ENABLE
        index = int(sample_time * rate / VGM_RATE)
        while len(collected) <= index:
            collected.append([])
        collected[index].append((register, value))

    # Pad out to the recorded length so trailing silence is preserved.
    total = int(duration(blob) * rate)
    while len(collected) < total:
        collected.append([])
    return collected


def load(path) -> bytes:
    return Path(path).read_bytes()
