"""Wrap a register-write log in a real NSF file.

This is a sound driver: a stream of (register, value) writes grouped by tick,
and a tiny 6502 play routine that pumps each tick into $4000..$4017. Both the
recorded logs and the model's output are already in that form, so nothing here
interprets the music -- it only replays writes.

The result is a genuine .nsf: it plays in any chiptune player, on a NES, and
through blargg's reference emulator (see `gme.py`). That is the point. A
hand-written DSP is one more thing to be subtly wrong; a register log fed to the
canonical implementation is not.

Reference: https://www.nesdev.org/wiki/NSF
"""

from __future__ import annotations

from pathlib import Path

LOAD_ADDR = 0x8000
PRG_LIMIT = 0x10000 - LOAD_ADDR  # 32 KB, before bankswitching is needed
END_OF_STREAM = 0xFF
NTSC_FRAME_RATE = 60.0  # what NES sound drivers are written against

# $4003/$4007/$400B/$400F: writing one restarts its channel's note, so these
# writes are always effectful, even when the value is unchanged.
LENGTH_REGISTERS = frozenset({0x03, 0x07, 0x0B, 0x0F})


def _driver(play_offset: int, stream_addr: int) -> tuple[bytes, bytes]:
    """Hand-assembled init and play routines.

    init:  point the zero-page cursor at the stream.
    play:  read one tick -- a count byte then that many (register, value)
           pairs -- write each to $4000+register, advance the cursor.

    Zero page $00/$01 hold the cursor; $02 holds the pairs remaining. Nothing
    else is set up: an NSF player clears $4000-$4013 and sets $4015 and $4017
    before calling init, and after that the log's own writes are authoritative.
    """
    init = bytes(
        [
            0xA9, stream_addr & 0xFF,         # lda #<stream
            0x85, 0x00,                       # sta $00
            0xA9, (stream_addr >> 8) & 0xFF,  # lda #>stream
            0x85, 0x01,                       # sta $01
            0x60,                             # rts
        ]
    )

    head = bytes([0xA0, 0x00, 0xB1, 0x00, 0xC9, END_OF_STREAM])  # ldy #0; lda ($00),y; cmp
    enter = bytes([0x85, 0x02, 0xC8])  # sta $02 ; iny
    test = bytes([0xA5, 0x02])  # lda $02
    pair = bytes(
        [
            0xC6, 0x02,        # dec $02
            0xB1, 0x00,        # lda ($00),y   -> register low byte
            0xC8,              # iny
            0xAA,              # tax
            0xB1, 0x00,        # lda ($00),y   -> value
            0xC8,              # iny
            0x9D, 0x00, 0x40,  # sta $4000,x
        ]
    )
    advance = bytes(
        [
            0x98,              # tya            -> bytes consumed
            0x18,              # clc
            0x65, 0x00,        # adc $00
            0x85, 0x00,        # sta $00
            0xA5, 0x01,        # lda $01
            0x69, 0x00,        # adc #0
            0x85, 0x01,        # sta $01
            0x60,              # rts
        ]
    )
    halt = bytes([0xA9, 0x00, 0x8D, 0x15, 0x40, 0x60])  # lda #0; sta $4015; rts

    # Resolve the two branches and the one jump now that the segments are sized.
    play = LOAD_ADDR + play_offset
    nextpair = play + len(head) + 2 + len(enter)
    after_test = nextpair + len(test) + 2
    advance_at = after_test + len(pair) + 3
    halt_at = advance_at + len(advance)

    code = (
        head
        + bytes([0xF0, halt_at - (play + len(head) + 2)])  # beq halt
        + enter
        + test
        + bytes([0xF0, advance_at - after_test])  # beq advance
        + pair
        + bytes([0x4C, nextpair & 0xFF, nextpair >> 8])  # jmp nextpair
        + advance
        + halt
    )
    assert advance_at == play + len(code) - len(advance) - len(halt), "label arithmetic"
    return init, code


def dedupe(ticks):
    """Drop writes that re-send a register's current value.

    A recorded log repeats itself: real drivers rewrite registers every frame
    whether or not anything changed. Removing those is nearly free, and it
    halves the stream, which is what keeps a full-resolution 60 Hz log inside
    32 KB of PRG.

    The length-counter registers are exempt. Writing one reloads its channel's
    length counter, restarts the phase and sets the envelope start flag, so
    re-sending an identical value there restarts the note -- which is how a
    driver articulates a repeated pitch. Dropping those would smear the notes
    together, so they always survive.
    """
    live, out = {}, []
    for writes in ticks:
        kept = []
        for register, value in writes:
            if register in LENGTH_REGISTERS or live.get(register) != value:
                live[register] = value
                kept.append((register, value))
        out.append(kept)
    return out


def pack(ticks) -> bytes:
    """Frame a per-tick write list for the driver.

    Each tick is a count byte followed by that many (register, value) pairs, so
    a tick that changes nothing costs one byte. The stream ends with 0xFF.
    """
    out = bytearray()
    for writes in ticks:
        if len(writes) > 0xFE:
            raise ValueError(f"{len(writes)} writes in one tick exceeds the count byte")
        out.append(len(writes))
        for register, value in writes:
            if not 0x00 <= register <= 0x17:
                raise ValueError(f"register ${0x4000 + register:04X} is outside the APU")
            out += bytes((register, value & 0xFF))
    out.append(END_OF_STREAM)
    return bytes(out)


def _header(init_addr, play_addr, title, artist, frame_rate):
    def text(value):
        return value.encode("ascii", "replace")[:31].ljust(32, b"\0")

    ticks = round(1_000_000 / frame_rate)
    return (
        b"NESM\x1a"
        + bytes([0x01, 1, 1])  # version, one track, starting track
        + LOAD_ADDR.to_bytes(2, "little")
        + init_addr.to_bytes(2, "little")
        + play_addr.to_bytes(2, "little")
        + text(title)
        + text(artist)
        + text("neuralman")
        + ticks.to_bytes(2, "little")  # NTSC tick period, microseconds
        + bytes(8)  # no bankswitching
        + ticks.to_bytes(2, "little")  # PAL, unused
        + bytes([0x00, 0x00])  # NTSC only, no expansion chips
        + bytes(4)  # reserved
    )


def build(ticks, rate=NTSC_FRAME_RATE, title="untitled", artist="neuralman") -> bytes:
    """Assemble a complete NSF from per-tick register writes, played at `rate` Hz.

    Both sources end up here: `vgm.ticks` for a recorded log, and `data.decode`
    for what the model generates.
    """
    stream = pack(ticks)
    # Neither routine's length depends on where the stream sits, so one sizing
    # pass is enough to work out the address the second pass needs.
    sized_init, sized_play = _driver(0, 0)
    play_offset = len(sized_init)
    init, play = _driver(play_offset, LOAD_ADDR + play_offset + len(sized_play))

    prg = init + play + stream
    if len(prg) > PRG_LIMIT:
        raise ValueError(
            f"{len(ticks)} ticks need {len(prg)} bytes of PRG, over the "
            f"{PRG_LIMIT}-byte limit; bankswitching is not implemented"
        )
    header = _header(
        init_addr=LOAD_ADDR,
        play_addr=LOAD_ADDR + play_offset,
        title=title,
        artist=artist,
        frame_rate=rate,
    )
    return header + prg



def write(path, blob: bytes):
    """Write assembled NSF bytes to a file."""
    Path(path).write_bytes(blob)
    return Path(path)
