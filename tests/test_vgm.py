"""VGM parsing tests.

The parser walks a byte stream of variable-width commands, so the thing that
matters is that it never desynchronizes: one mis-sized command and every
register write after it is garbage, silently. Synthetic files pin the command
widths and the clock; the real corpus checks it against what the games wrote.
"""

import numpy as np
import pytest

from neuralman import nsf, vgm

HEADER_SIZE = 0xC0


def make_vgm(commands: bytes, total_samples=0) -> bytes:
    """A minimal but valid VGM 1.61 file wrapping `commands`."""
    header = bytearray(HEADER_SIZE)
    header[0:4] = b"Vgm "
    header[0x04:0x08] = (HEADER_SIZE + len(commands) - 4).to_bytes(4, "little")
    header[0x08:0x0C] = (0x161).to_bytes(4, "little")
    header[0x18:0x1C] = total_samples.to_bytes(4, "little")
    header[0x34:0x38] = (HEADER_SIZE - 0x34).to_bytes(4, "little")
    header[0x84:0x88] = int(vgm.VGM_RATE).to_bytes(4, "little")
    return bytes(header) + commands


def write(register, value):
    return bytes([vgm.NES_APU_WRITE, register, value])


class TestHeader:
    def test_rejects_data_that_is_not_vgm(self):
        with pytest.raises(ValueError, match="not a VGM"):
            list(vgm.writes(b"NESM\x1a" + bytes(200)))

    def test_duration_comes_from_the_sample_count(self):
        blob = make_vgm(bytes([vgm.END_OF_DATA]), total_samples=vgm.VGM_RATE * 3)
        assert vgm.duration(blob) == pytest.approx(3.0)

    def test_data_offset_is_honoured(self):
        """Writes must be read from where the header points, not a fixed 0x40."""
        blob = make_vgm(write(0x00, 0x9F) + bytes([vgm.END_OF_DATA]))
        assert list(vgm.writes(blob)) == [(0, 0x00, 0x9F)]


class TestCommands:
    def test_apu_writes_carry_register_and_value(self):
        blob = make_vgm(write(0x02, 0xFD) + write(0x0E, 0x07) + bytes([vgm.END_OF_DATA]))
        assert list(vgm.writes(blob)) == [(0, 0x02, 0xFD), (0, 0x0E, 0x07)]

    def test_short_wait_commands_advance_one_to_sixteen_samples(self):
        for command in range(0x70, 0x80):
            blob = make_vgm(bytes([command]) + write(0x00, 1) + bytes([vgm.END_OF_DATA]))
            assert list(vgm.writes(blob))[0][0] == (command & 0x0F) + 1

    def test_explicit_wait_takes_a_16_bit_count(self):
        body = bytes([0x61, 0xE8, 0x03]) + write(0x00, 1) + bytes([vgm.END_OF_DATA])
        assert list(vgm.writes(make_vgm(body)))[0][0] == 1000

    def test_frame_waits_are_ntsc_and_pal(self):
        for command, samples in ((0x62, 735), (0x63, 882)):
            body = bytes([command]) + write(0x00, 1) + bytes([vgm.END_OF_DATA])
            assert list(vgm.writes(make_vgm(body)))[0][0] == samples

    def test_parsing_stops_at_end_of_data(self):
        body = write(0x00, 1) + bytes([vgm.END_OF_DATA]) + write(0x00, 2)
        assert len(list(vgm.writes(make_vgm(body)))) == 1

    def test_other_chips_are_skipped_without_desynchronizing(self):
        """A 3-byte write to another chip must not swallow our next command."""
        body = bytes([0xA5, 0x11, 0x22]) + write(0x04, 0x33) + bytes([vgm.END_OF_DATA])
        assert list(vgm.writes(make_vgm(body))) == [(0, 0x04, 0x33)]

    def test_data_blocks_are_skipped_by_their_declared_length(self):
        payload = bytes(50)
        block = bytes([0x67, 0x66, 0x00]) + len(payload).to_bytes(4, "little") + payload
        body = block + write(0x06, 0x44) + bytes([vgm.END_OF_DATA])
        assert list(vgm.writes(make_vgm(body))) == [(0, 0x06, 0x44)]

    def test_unknown_command_is_an_error_not_a_silent_skid(self):
        with pytest.raises(ValueError, match="unhandled"):
            list(vgm.writes(make_vgm(bytes([0x2A]) + write(0x00, 1))))


class TestTicks:
    def test_writes_land_in_the_tick_they_happened_in(self):
        body = (
            write(0x00, 1)
            + bytes([0x62])  # one NTSC frame
            + write(0x00, 2)
            + bytes([vgm.END_OF_DATA])
        )
        ticks = vgm.ticks(make_vgm(body), rate=60.0)
        assert ticks[0] == [(0x00, 1)]
        assert ticks[1] == [(0x00, 2)]

    def test_writes_inside_one_frame_share_a_tick_in_order(self):
        body = write(0x02, 1) + write(0x03, 2) + write(0x02, 3) + bytes([vgm.END_OF_DATA])
        assert vgm.ticks(make_vgm(body), rate=60.0)[0] == [(0x02, 1), (0x03, 2), (0x02, 3)]

    def test_trailing_silence_is_padded_to_the_recorded_length(self):
        blob = make_vgm(write(0x00, 1) + bytes([vgm.END_OF_DATA]), total_samples=vgm.VGM_RATE)
        assert len(vgm.ticks(blob, rate=60.0)) == 60

    def test_dmc_registers_are_dropped(self):
        """Sample playback would read cartridge ROM we do not have."""
        body = write(0x10, 0x0F) + write(0x12, 0x40) + write(0x00, 1) + bytes([vgm.END_OF_DATA])
        assert vgm.ticks(make_vgm(body), rate=60.0)[0] == [(0x00, 1)]

    def test_dmc_enable_bit_is_masked_off_status_writes(self):
        body = write(0x15, 0x1F) + bytes([vgm.END_OF_DATA])
        assert vgm.ticks(make_vgm(body), rate=60.0)[0] == [(0x15, 0x0F)]

    def test_rate_sets_the_tick_grid(self):
        body = write(0x00, 1) + bytes([0x61, 0xE8, 0x03]) + write(0x00, 2)
        body += bytes([vgm.END_OF_DATA])
        coarse = vgm.ticks(make_vgm(body), rate=30.0)
        fine = vgm.ticks(make_vgm(body), rate=120.0)
        assert len(fine) > len(coarse)


class TestRealCorpus:
    @pytest.fixture
    def wily(self):
        root = vgm.Path("data/vgm/nesmdb_vgm")
        hits = list(root.glob("*/225_MegaMan2_17*.vgm")) if root.exists() else []
        if not hits:
            pytest.skip("NES-MDB VGM not present; run `neuralman fetch vgm`")
        return vgm.load(hits[0])

    def test_parses_the_whole_file(self, wily):
        writes = list(vgm.writes(wily))
        assert len(writes) > 10000
        assert all(0x00 <= register <= 0x17 for _, register, _ in writes)

    def test_holds_the_articulation_the_24hz_score_lost(self, wily):
        """$4015 gating and ~50 Hz timer writes are both present and are exactly
        what resampling to 24 Hz destroyed."""
        counts = {}
        for _, register, _ in vgm.writes(wily):
            counts[register] = counts.get(register, 0) + 1
        seconds = vgm.duration(wily)
        assert counts[0x15] > 100  # channel gating: the note separation
        assert counts[0x02] / seconds > 30  # pulse 1 timer: vibrato
        assert counts[0x03] > 100  # retriggers: the attacks

    def test_deduping_removes_redundant_writes_only(self, wily):
        ticks = vgm.ticks(wily)
        trimmed = nsf.dedupe(ticks)
        assert len(trimmed) == len(ticks)
        assert sum(map(len, trimmed)) < sum(map(len, ticks))
        # Replaying either leaves the chip in the same state.
        def final(groups):
            state = {}
            for writes in groups:
                state.update(dict(writes))
            return state

        assert final(trimmed) == final(ticks)

    def test_round_trips_into_a_playable_nsf(self, wily):
        blob = nsf.build(nsf.dedupe(vgm.ticks(wily)), rate=vgm.NTSC_FRAME_RATE)
        assert len(blob) <= 128 + nsf.BANK_SIZE * (1 + nsf.MAX_STREAM_BANKS)
        if not __import__("neuralman.gme", fromlist=["x"]).available():
            pytest.skip("libgme not installed")
        from neuralman import gme

        assert gme.identify(blob) == "NSF"
        audio = gme.render(blob, 5.0)
        assert np.sqrt(np.mean(audio**2)) > 0.02
