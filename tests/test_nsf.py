"""NSF generation tests.

The driver is a replay engine: ticks of (register, value) go in, a playable
file comes out. The packed stream is checked by decoding it back against a
shadow APU written here, independently of the encoder -- so a wrong register, a
dropped write or a mis-ordered pair fails. The 6502 driver and the sound itself
are checked by handing the file to libgme, which is the reference
implementation.
"""

import numpy as np
import pytest

from neuralman import gme, nsf

A4_PULSE_TIMER = 253  # 1789773 / (16 * 440) - 1
A4_TRIANGLE_TIMER = 126


def pulse(timer, volume=15, duty=2, block=0):
    """Writes that start a pulse note: volume/duty, then the 11-bit timer."""
    base = 0x00 if block == 0 else 0x04
    return [
        (base + 0, (duty << 6) | 0x30 | volume),
        (base + 2, timer & 0xFF),
        (base + 3, (timer >> 8) & 0x07),
    ]


def triangle(timer):
    return [(0x08, 0xFF), (0x0A, timer & 0xFF), (0x0B, (timer >> 8) & 0x07)]


def noise(period, volume=15, mode=0):
    return [(0x0C, 0x30 | volume), (0x0E, (mode << 7) | period), (0x0F, 0xF8)]


def held(writes, ticks):
    """One tick of writes, then silence -- the chip holds its state."""
    return [list(writes)] + [[] for _ in range(ticks - 1)]


def replay(stream):
    """Decode a register stream into the register state after each tick.

    This is the shadow APU: it knows only the stream format, not how the
    encoder built it.
    """
    states, registers, pos = [], {}, 0
    while stream[pos] != nsf.END_OF_STREAM:
        if stream[pos] == nsf.BANK_BREAK:
            pos += nsf.BANK_SIZE - pos % nsf.BANK_SIZE  # on to the next bank
            continue
        count = stream[pos]
        pos += 1
        for _ in range(count):
            registers[stream[pos]] = stream[pos + 1]
            pos += 2
        states.append(dict(registers))
    return states


class TestPack:
    def test_empty_ticks_write_nothing(self):
        states = replay(nsf.pack([[], [], []]))
        assert len(states) == 3
        assert all(state == {} for state in states)

    def test_writes_arrive_at_the_right_registers(self):
        states = replay(nsf.pack([pulse(A4_PULSE_TIMER, volume=9, duty=2)]))
        assert states[0][0x00] == 0xB9  # duty 2, constant volume, volume 9
        assert states[0][0x02] == A4_PULSE_TIMER & 0xFF
        assert states[0][0x03] == A4_PULSE_TIMER >> 8

    def test_the_second_pulse_uses_the_second_register_block(self):
        states = replay(nsf.pack([pulse(A4_PULSE_TIMER, block=1)]))
        assert states[0][0x06] == A4_PULSE_TIMER & 0xFF
        assert 0x02 not in states[0]

    def test_write_order_within_a_tick_is_preserved(self):
        """$4003 after $4002 is not the same as before: it restarts the phase."""
        stream = nsf.pack([[(0x02, 0x11), (0x03, 0x02), (0x02, 0x22)]])
        assert stream[0] == 3  # three pairs
        assert list(stream[1:7]) == [0x02, 0x11, 0x03, 0x02, 0x02, 0x22]

    def test_every_tick_is_represented(self):
        assert len(replay(nsf.pack(held(pulse(A4_PULSE_TIMER), 37)))) == 37

    def test_a_held_note_costs_one_byte_per_tick(self):
        assert len(nsf.pack(held(pulse(A4_PULSE_TIMER), 1000))) < 1100

    def test_registers_outside_the_apu_are_refused(self):
        with pytest.raises(ValueError):
            nsf.pack([[(0x40, 0x00)]])

    def test_an_overfull_tick_is_refused(self):
        with pytest.raises(ValueError):
            nsf.pack([[(0x00, 0x10)] * 300])

    def test_stream_ends_with_the_terminator(self):
        assert nsf.pack([[], []])[-1] == nsf.END_OF_STREAM


class TestBanks:
    """A record the cursor cannot read whole is a record the chip never hears."""

    def test_no_record_straddles_a_bank_boundary(self):
        rng = np.random.default_rng(1)
        ticks = [[(0x02, int(v)), (0x03, 0x08)] for v in rng.integers(0, 256, 6000)]
        stream = nsf.pack(ticks)
        assert stream.count(nsf.BANK_BREAK) >= 3, "this stream should span banks"
        pos = 0
        while stream[pos] != nsf.END_OF_STREAM:
            if stream[pos] == nsf.BANK_BREAK:
                pos += nsf.BANK_SIZE - pos % nsf.BANK_SIZE
                continue
            size = 1 + 2 * stream[pos]
            assert pos % nsf.BANK_SIZE + size <= nsf.BANK_SIZE, f"record at {pos} straddles"
            pos += size

    def test_the_stream_survives_a_round_trip_across_banks(self):
        rng = np.random.default_rng(2)
        ticks = [[(0x02, int(v))] for v in rng.integers(0, 256, 6000)]
        assert [s[0x02] for s in replay(nsf.pack(ticks))] == [w[0][1] for w in ticks]

    def test_sound_continues_past_a_bank_boundary(self):
        """The whole point, checked in the reference emulator rather than argued."""
        ticks = [list(pulse(A4_PULSE_TIMER)) if i % 8 == 0 else [] for i in range(9000)]
        audio = gme.render(nsf.build(ticks), 140.0)
        early = audio[: 10 * gme.SAMPLE_RATE]
        late = audio[130 * gme.SAMPLE_RATE :]
        rms = lambda a: float(np.sqrt((a**2).mean()))
        assert rms(early) > 0.01, "nothing sounded even in the first bank"
        assert rms(late) > 0.5 * rms(early), f"died across banks: {rms(early)} -> {rms(late)}"


class TestDedupe:
    def test_a_resent_value_is_dropped(self):
        ticks = [[(0x00, 0xBF)], [(0x00, 0xBF)], [(0x00, 0xBF)]]
        assert nsf.dedupe(ticks) == [[(0x00, 0xBF)], [], []]

    def test_a_changed_value_survives(self):
        ticks = [[(0x00, 0xBF)], [(0x00, 0xB0)]]
        assert nsf.dedupe(ticks) == ticks

    def test_a_value_returning_after_a_change_survives(self):
        ticks = [[(0x00, 0xBF)], [(0x00, 0xB0)], [(0x00, 0xBF)]]
        assert nsf.dedupe(ticks) == ticks

    def test_retriggers_are_kept(self):
        """$4003 reloads the length counter even when the value is unchanged."""
        ticks = [[(0x03, 0xF8)], [(0x03, 0xF8)]]
        assert nsf.dedupe(ticks)[1] == [(0x03, 0xF8)]

    def test_tick_count_is_unchanged(self):
        ticks = [[(0x00, 0xBF)] for _ in range(20)]
        assert len(nsf.dedupe(ticks)) == 20


class TestFile:
    def test_header_is_a_valid_nsf(self):
        blob = nsf.build(held(pulse(A4_PULSE_TIMER), 24), title="t", artist="a")
        assert blob[:5] == b"NESM\x1a"
        assert blob[5] == 0x01  # version
        assert blob[6] == 1  # one track
        assert blob[7] == 1  # starting track
        assert len(blob) > 128

    def test_title_and_artist_are_embedded(self):
        blob = nsf.build(held(pulse(A4_PULSE_TIMER), 24), title="Wily", artist="Tateishi")
        assert b"Wily" in blob[0x0E:0x2E]
        assert b"Tateishi" in blob[0x2E:0x4E]

    def test_overlong_names_do_not_overflow_their_fields(self):
        blob = nsf.build(held(pulse(A4_PULSE_TIMER), 24), title="x" * 99, artist="y" * 99)
        assert blob[0x2D] == 0  # the title field stays terminated
        assert blob[0x4D] == 0

    def test_play_rate_matches_the_tick_rate(self):
        blob = nsf.build(held(pulse(A4_PULSE_TIMER), 24), rate=60.0)
        period = int.from_bytes(blob[0x6E:0x70], "little")
        assert round(1e6 / period) == 60

    def test_init_and_play_land_inside_the_loaded_code(self):
        blob = nsf.build(held(pulse(A4_PULSE_TIMER), 24))
        init = int.from_bytes(blob[0x0A:0x0C], "little")
        play = int.from_bytes(blob[0x0C:0x0E], "little")
        end = nsf.LOAD_ADDR + len(blob) - 128
        assert nsf.LOAD_ADDR <= init < play < end

    def test_a_song_too_long_for_32k_is_fine_now(self):
        """What bankswitching is for: Silver Surfer needs 46 KB of stream."""
        rng = np.random.default_rng(0)
        ticks = [[(0x02, int(v))] for v in rng.integers(0, 256, 40000)]
        blob = nsf.build(ticks)
        assert len(blob) > 0x10000 - nsf.LOAD_ADDR
        assert gme.identify(blob) == "NSF"

    def test_more_banks_than_a_bank_number_can_reach_are_refused(self, monkeypatch):
        monkeypatch.setattr(nsf, "MAX_STREAM_BANKS", 2)
        with pytest.raises(ValueError, match="bank number"):
            nsf.build([[] for _ in range(4 * nsf.BANK_SIZE)])

    def test_the_header_asks_for_bankswitching(self):
        blob = nsf.build(held(pulse(A4_PULSE_TIMER), 24))
        banks = blob[0x70:0x78]
        assert any(banks), "an all-zero bank map means no bankswitching"
        assert banks[1] == nsf.FIRST_STREAM_BANK, "the stream must page in at $9000"

    def test_writes_to_disk(self, tmp_path):
        path = nsf.write(tmp_path / "a.nsf", nsf.build(held(pulse(A4_PULSE_TIMER), 24)))
        assert path.read_bytes()[:5] == b"NESM\x1a"


@pytest.mark.skipif(not gme.available(), reason="libgme not installed")
class TestThroughGme:
    """The file is handed to blargg's emulator -- the reference implementation."""

    def test_gme_identifies_our_output_as_nsf(self):
        assert gme.identify(nsf.build(held(pulse(A4_PULSE_TIMER), 24))) == "NSF"

    def test_it_exposes_the_five_apu_voices(self):
        with gme.Player(nsf.build(held(pulse(A4_PULSE_TIMER), 24))) as player:
            assert player.voices == ["Square 1", "Square 2", "Triangle", "Noise", "DMC"]

    def test_rendered_length_matches_the_request(self):
        audio = gme.render(nsf.build(held(pulse(A4_PULSE_TIMER), 120)), 2.0)
        assert abs(len(audio) - 2 * gme.SAMPLE_RATE) < gme.SAMPLE_RATE // 10

    def test_an_empty_log_renders_silent(self):
        audio = gme.render(nsf.build([[] for _ in range(60)]), 1.0)
        assert float(np.sqrt(np.mean(audio.astype(np.float64) ** 2))) < 0.01

    @pytest.mark.parametrize(
        "name,writes",
        [
            ("pulse1", pulse(A4_PULSE_TIMER)),
            ("pulse2", pulse(A4_PULSE_TIMER, block=1)),
            ("triangle", triangle(A4_TRIANGLE_TIMER)),
            ("noise", noise(8)),
        ],
    )
    def test_every_voice_actually_sounds(self, name, writes):
        """A silent channel means the enable or gating logic is wrong."""
        blob = nsf.build([list(writes) + [(0x15, 0x0F)]] + [[] for _ in range(90)])
        audio = gme.render(blob, 1.5)
        assert float(np.sqrt(np.mean(audio.astype(np.float64) ** 2))) > 0.02, name

    def test_stems_isolate_one_voice_each(self):
        writes = pulse(A4_PULSE_TIMER) + triangle(A4_TRIANGLE_TIMER) + [(0x15, 0x0F)]
        tracks = gme.stems(nsf.build([writes] + [[] for _ in range(90)]), 1.5)
        rms = {
            voice: float(np.sqrt(np.mean(audio.astype(np.float64) ** 2)))
            for voice, audio in tracks.items()
        }
        assert rms["Square 1"] > 0.02
        assert rms["Triangle"] > 0.02
        # DMC is never written, so it only carries gme's start-up click.
        assert rms["DMC"] < rms["Square 1"] / 5

    def test_bad_data_raises_rather_than_crashing(self):
        with pytest.raises(gme.GmeError):
            gme.render(b"not an nsf at all", 0.1)

    def test_wav_roundtrip(self, tmp_path):
        import wave

        audio = gme.render(nsf.build(held(pulse(A4_PULSE_TIMER), 24)), 1.0)
        path = gme.write_wav(tmp_path / "a.wav", audio)
        with wave.open(str(path)) as handle:
            assert handle.getframerate() == gme.SAMPLE_RATE
            assert handle.getnframes() == len(audio)
