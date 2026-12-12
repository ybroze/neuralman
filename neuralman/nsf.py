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
BANK_SIZE = 0x1000  # NSF pages PRG in 4 KB banks
STREAM_WINDOW = 0x9000  # the window the register stream is paged through
BANK_SELECT = 0x5FF9  # writing a bank number here maps it at STREAM_WINDOW
FIRST_STREAM_BANK = 1  # bank 0 holds the driver
MAX_STREAM_BANKS = 0xFF  # a bank number is one byte
END_OF_STREAM = 0xFF
BANK_BREAK = 0xFE  # close this bank and page in the next, costing no frame
MAX_WRITES_PER_TICK = BANK_BREAK - 1
NTSC_FRAME_RATE = 60.0  # what NES sound drivers are written against

# $4003/$4007/$400B/$400F: writing one restarts its channel's note, so these
# writes are always effectful, even when the value is unchanged.
LENGTH_REGISTERS = frozenset({0x03, 0x07, 0x0B, 0x0F})


def _driver(play_offset: int) -> tuple[bytes, bytes]:
    """Hand-assembled init and play routines.

    init:  map the first stream bank and point the cursor at the window.
    play:  read one tick -- a count byte then that many (register, value)
           pairs -- write each to $4000+register, advance the cursor.

    A count of BANK_BREAK pages in the next bank and re-reads immediately, so a
    bank boundary costs no frame; END_OF_STREAM silences the chip. Zero page
    $00/$01 hold the cursor, $02 the pairs left in this tick, $03 the bank.
    Nothing else is set up: an NSF player clears $4000-$4013 and sets $4015 and
    $4017 before calling init, and after that the log's writes are
    authoritative.
    """
    init = bytes(
        [
            0xA9, FIRST_STREAM_BANK,                       # lda #first bank
            0x85, 0x03,                                    # sta $03
            0x8D, BANK_SELECT & 0xFF, BANK_SELECT >> 8,    # sta $5FF9
            0xA9, STREAM_WINDOW & 0xFF,                    # lda #<window
            0x85, 0x00,                                    # sta $00
            0xA9, STREAM_WINDOW >> 8,                      # lda #>window
            0x85, 0x01,                                    # sta $01
            0x60,                                          # rts
        ]
    )

    head = bytes([0xA0, 0x00, 0xB1, 0x00, 0xC9, END_OF_STREAM])  # ldy #0; lda ($00),y; cmp
    check = bytes([0xC9, BANK_BREAK])  # cmp #$FE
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
    nextbank = bytes(
        [
            0xE6, 0x03,                                    # inc $03
            0xA5, 0x03,                                    # lda $03
            0x8D, BANK_SELECT & 0xFF, BANK_SELECT >> 8,    # sta $5FF9
            0xA9, STREAM_WINDOW & 0xFF,                    # lda #<window
            0x85, 0x00,                                    # sta $00
            0xA9, STREAM_WINDOW >> 8,                      # lda #>window
            0x85, 0x01,                                    # sta $01
        ]
    )

    # Lay the segments out, then resolve the branches and jumps against it.
    play = LOAD_ADDR + play_offset
    at_halt_branch = play + len(head)
    at_check = at_halt_branch + 2
    at_bank_branch = at_check + len(check)
    at_enter = at_bank_branch + 2
    at_test = at_enter + len(enter)
    at_adv_branch = at_test + len(test)
    at_pair = at_adv_branch + 2
    at_advance = at_pair + len(pair) + 3
    at_halt = at_advance + len(advance)
    at_bank = at_halt + len(halt)

    code = (
        head
        + bytes([0xF0, at_halt - at_check])      # beq halt
        + check
        + bytes([0xF0, at_bank - at_enter])      # beq nextbank
        + enter
        + test
        + bytes([0xF0, at_advance - at_pair])    # beq advance
        + pair
        + bytes([0x4C, at_test & 0xFF, at_test >> 8])  # jmp test
        + advance
        + halt
        + nextbank
        + bytes([0x4C, play & 0xFF, play >> 8])  # jmp play -- re-read in the new bank
    )
    assert play + len(code) == at_bank + len(nextbank) + 3, "label arithmetic"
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

    No record straddles a bank boundary: the driver reads through a 4 KB window
    and cannot see across one. When the next record will not fit, BANK_BREAK
    closes the bank and the rest is padding the cursor never reaches. One byte
    is always left free, so there is room for that break or the terminator.
    """
    out = bytearray()
    for writes in ticks:
        if len(writes) > MAX_WRITES_PER_TICK:
            raise ValueError(f"{len(writes)} writes in one tick exceeds the count byte")
        record = bytearray([len(writes)])
        for register, value in writes:
            if not 0x00 <= register <= 0x17:
                raise ValueError(f"register ${0x4000 + register:04X} is outside the APU")
            record += bytes((register, value & 0xFF))
        room = BANK_SIZE - len(out) % BANK_SIZE
        if len(record) >= room:
            out.append(BANK_BREAK)
            out += bytes(room - 1)
        out += record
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
        # Initial bank mapping: the driver at $8000, the stream's first bank at
        # $9000. Any nonzero entry is what tells a player to bankswitch at all.
        + bytes([0, FIRST_STREAM_BANK, 0, 0, 0, 0, 0, 0])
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
    # The play routine's length does not depend on where it sits, so one sizing
    # pass gives the offset the second pass needs.
    sized_init, _ = _driver(0)
    init, play = _driver(len(sized_init))

    banks = -(-len(stream) // BANK_SIZE)
    if banks > MAX_STREAM_BANKS:
        raise ValueError(
            f"{len(ticks)} ticks need {banks} banks of {BANK_SIZE} bytes, past the "
            f"{MAX_STREAM_BANKS} a one-byte bank number can reach"
        )
    # Bank 0 is the driver alone; the stream starts on the next bank boundary
    # so that paging it in lands the cursor exactly at the window.
    prg = (init + play).ljust(BANK_SIZE, b"\0") + stream
    header = _header(
        init_addr=LOAD_ADDR,
        play_addr=LOAD_ADDR + len(init),
        title=title,
        artist=artist,
        frame_rate=rate,
    )
    return header + prg



def write(path, blob: bytes):
    """Write assembled NSF bytes to a file."""
    Path(path).write_bytes(blob)
    return Path(path)
