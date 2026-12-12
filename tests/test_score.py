"""Score extraction tests.

The one that matters is `test_a_zeroed_timer_is_a_rest_not_a_note`: Capcom's
driver zeroes a channel's timer one frame before setting the real pitch, so a
naive reading of the length-register writes invents a silent note before every
real one. That artifact inflated every note count in the corpus until it was
caught, so it gets a regression test.
"""

import pytest

from neuralman import score

A4_PULSE_TIMER = 253  # 1789773 / (16 * 440) - 1


def pulse1(timer, volume=15):
    return [(0x00, 0x30 | volume), (0x02, timer & 0xFF), (0x03, (timer >> 8) & 0x07)]


ENABLE = (0x15, 0x0F)


class TestPitch:
    def test_the_a4_timer_gives_a4(self):
        assert round(score.pitch_of(A4_PULSE_TIMER, 16)) == 69

    def test_the_triangle_divider_is_an_octave_lower(self):
        assert score.pitch_of(126, 32) == pytest.approx(score.pitch_of(253, 16), abs=0.05)

    def test_a_period_the_chip_cannot_sound_has_no_pitch(self):
        assert score.pitch_of(7, 16) is None
        assert score.pitch_of(0, 16) is None


class TestNotes:
    def test_one_attack_is_one_note(self):
        ticks = [[ENABLE] + pulse1(A4_PULSE_TIMER)] + [[] for _ in range(9)]
        notes = score.notes_of(ticks)
        assert len(notes) == 1
        assert notes[0].voice == "pulse1"
        assert round(notes[0].pitch) == 69
        assert notes[0].frames == 10, "the note sounds until the log ends"

    def test_a_zeroed_timer_is_a_rest_not_a_note(self):
        """The driver idiom: zero the timer, then set it. One note, not two."""
        ticks = [
            [ENABLE] + pulse1(A4_PULSE_TIMER),
            [(0x02, 0x00), (0x03, 0x00)],      # the note-off that articulates
            pulse1(A4_PULSE_TIMER),            # the real attack
        ] + [[] for _ in range(7)]
        notes = score.notes_of(ticks)
        assert [n.start for n in notes] == [0, 2], f"got {[(n.start, n.pitch) for n in notes]}"
        assert all(n.pitch is not None for n in notes)

    def test_gating_a_channel_off_ends_its_note(self):
        ticks = [[ENABLE] + pulse1(A4_PULSE_TIMER), [], [(0x15, 0x00)], []]
        notes = score.notes_of(ticks)
        assert len(notes) == 1 and notes[0].end == 2

    def test_zero_volume_ends_its_note(self):
        ticks = [[ENABLE] + pulse1(A4_PULSE_TIMER), [], [(0x00, 0x30)], []]
        assert score.notes_of(ticks)[0].end == 2

    def test_a_disabled_channel_makes_no_notes(self):
        assert score.notes_of([pulse1(A4_PULSE_TIMER), [], []]) == []

    def test_voices_come_back_in_time_order(self):
        ticks = [[ENABLE] + pulse1(A4_PULSE_TIMER), [], [(0x08, 0xFF), (0x0A, 126), (0x0B, 0)]]
        notes = score.notes_of(ticks)
        assert [n.voice for n in notes] == ["pulse1", "triangle"]


class TestBars:
    def test_a_loop_resolves_to_a_bar_length(self):
        assert score.frames_per_bar(1536) == 128  # twelve bars

    def test_the_bar_divides_into_thirty_seconds(self):
        assert score.frames_per_bar(1536) % score.GRID == 0

    def test_a_loop_with_no_musical_tempo_resolves_to_nothing(self):
        assert score.frames_per_bar(7) is None

    def test_the_frame_rate_is_the_real_one(self):
        assert score.NTSC_FRAME_RATE == pytest.approx(60.0985, abs=0.001)
