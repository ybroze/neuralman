"""Corpus and tokenizer tests.

The tokenizer must be exactly invertible: the model's output goes straight to
the driver as register writes, so a lossy round trip would put wrong values on
the chip's pins with nothing in between to notice.
"""

import numpy as np
import pytest

from neuralman import data

GAMES = ("225_MegaMan2", "297_SuperMarioBros")
PAIRS = [(0x00, 0xBF), (0x02, 0xFD), (0x03, 0xF8), (0x15, 0x0F), (0x0E, 0x04), (0x0C, 0x3A)]


@pytest.fixture
def vocab():
    return data.Vocab.build(PAIRS, GAMES)


def random_ticks(count, seed=0):
    """Ticks drawn from the vocabulary's pairs, including empty ones."""
    rng = np.random.default_rng(seed)
    ticks = []
    for _ in range(count):
        if rng.random() < 0.3:
            ticks.append([])
            continue
        picks = rng.integers(0, len(PAIRS), rng.integers(1, 4))
        ticks.append([PAIRS[i] for i in picks])
    return ticks


class TestTitleMatching:
    def test_region_and_revision_tags_are_dropped(self):
        assert data.title_key("Mega Man 2 (USA)") == "megaman2"
        assert data.title_key("Mega Man 4 (USA) (Rev-A)") == "megaman4"

    def test_the_two_naming_styles_agree(self):
        """The ROM set writes 'Guardian Legend, The'; NES-MDB 'TheGuardianLegend'."""
        assert data.title_key("Guardian Legend, The (USA)") == data.title_key(
            "TheGuardianLegend"
        )

    def test_punctuation_and_case_are_ignored(self):
        assert data.title_key("Bump 'n' Jump (USA)") == data.title_key("Bumpn_Jump")

    def test_distinct_games_stay_distinct(self):
        keys = {data.title_key(n) for n in ("Mega Man", "Mega Man 2", "Mega Man 3")}
        assert len(keys) == 3

    def test_game_name_is_parsed_from_the_filename(self):
        assert data.game_of("x/225_MegaMan2_17_18DrWilyStage1.vgm") == "225_MegaMan2"


class TestVocab:
    def test_one_token_per_observed_pair(self, vocab):
        assert vocab.size == 3 + data.MAX_WAIT + len(PAIRS) + len(GAMES)

    def test_names_are_unique(self, vocab):
        assert len(set(vocab.names)) == vocab.size

    def test_pad_is_token_zero(self, vocab):
        assert vocab["<pad>"] == 0

    def test_write_tokens_address_register_and_value(self, vocab):
        assert vocab.names[vocab.write_token(0x02, 0xFD)] == "W_02_FD"

    def test_unobserved_pairs_get_no_token(self, vocab):
        with pytest.raises(KeyError):
            vocab.write_token(0x02, 0x01)

    def test_duplicate_pairs_collapse(self):
        assert data.Vocab.build(PAIRS + PAIRS, GAMES).size == data.Vocab.build(
            PAIRS, GAMES
        ).size

    def test_games_are_addressable(self, vocab):
        assert vocab.games == sorted(GAMES)
        assert vocab.names[vocab.game_token("225_MegaMan2")] == "GAME_225_MegaMan2"


class TestRoundTrip:
    @pytest.mark.parametrize("seed", range(5))
    def test_random_logs_survive_encoding_exactly(self, vocab, seed):
        ticks = random_ticks(120, seed)
        assert data.decode(data.encode(ticks, vocab), vocab) == ticks

    def test_write_order_within_a_tick_is_preserved(self, vocab):
        """The chip sees writes in order; $4003 after $4002 is not the same as before."""
        ticks = [[(0x02, 0xFD), (0x03, 0xF8), (0x02, 0xFD)]]
        assert data.decode(data.encode(ticks, vocab), vocab) == ticks

    def test_empty_ticks_are_preserved(self, vocab):
        ticks = [[(0x00, 0xBF)], [], [], [], [(0x15, 0x0F)]]
        assert data.decode(data.encode(ticks, vocab), vocab) == ticks

    def test_trailing_silence_is_preserved(self, vocab):
        ticks = [[(0x00, 0xBF)]] + [[] for _ in range(50)]
        assert len(data.decode(data.encode(ticks, vocab), vocab)) == 51

    def test_long_rests_decompose_into_several_waits(self, vocab):
        ticks = [[(0x00, 0xBF)]] + [[] for _ in range(200)]
        tokens = data.encode(ticks, vocab)
        waits = [t for t in tokens if vocab.names[t].startswith("WT_")]
        assert len(waits) >= 200 // data.MAX_WAIT
        assert len(data.decode(tokens, vocab)) == 201

    def test_all_empty_log_round_trips(self, vocab):
        ticks = [[] for _ in range(40)]
        assert data.decode(data.encode(ticks, vocab), vocab) == ticks

    def test_game_token_leads_the_stream(self, vocab):
        tokens = data.encode(random_ticks(10), vocab, game="225_MegaMan2")
        assert vocab.names[tokens[0]] == "GAME_225_MegaMan2"
        assert vocab.names[tokens[1]] == "<bos>"
        assert vocab.names[tokens[-1]] == "<eos>"

    def test_conditioning_does_not_change_the_music(self, vocab):
        ticks = random_ticks(60)
        plain = data.decode(data.encode(ticks, vocab), vocab)
        tagged = data.decode(data.encode(ticks, vocab, game="225_MegaMan2"), vocab)
        assert plain == tagged


class TestEncodingIsCompact:
    def test_idle_ticks_cost_almost_nothing(self, vocab):
        ticks = [[(0x00, 0xBF)]] + [[] for _ in range(100)]
        assert len(data.encode(ticks, vocab)) < 12

    def test_a_token_per_write_plus_waits(self, vocab):
        ticks = [[(0x02, 0xFD)] for _ in range(50)]
        # 50 writes, 50 waits, bos, eos
        assert len(data.encode(ticks, vocab)) == 102


class TestDecodeIsRobust:
    """Sampling produces token sequences no encoder would ever emit."""

    def test_out_of_range_tokens_are_ignored(self, vocab):
        assert len(data.decode([99999, -1, vocab["WT_4"]], vocab)) == 4

    def test_decoding_stops_at_eos(self, vocab):
        assert len(data.decode([vocab["WT_8"], vocab["<eos>"], vocab["WT_16"]], vocab)) == 8

    def test_writes_without_a_wait_still_form_a_tick(self, vocab):
        assert data.decode([vocab.write_token(0x00, 0xBF)], vocab) == [[(0x00, 0xBF)]]

    def test_decoded_writes_are_valid_registers(self, vocab):
        ticks = data.decode(data.encode(random_ticks(40), vocab), vocab)
        for tick in ticks:
            for register, value in tick:
                assert register in data.APU_REGISTERS
                assert 0 <= value <= 0xFF


class TestRealCorpus:
    """Skipped unless the VGM logs and the ROM set are both present."""

    @pytest.fixture
    def roots(self):
        vgm_root = data.Path("data/vgm/nesmdb_vgm")
        rom_root = data.Path("roms/NES Fullset")
        if not vgm_root.exists():
            pytest.skip("NES-MDB VGM not present; run `neuralman fetch`")
        if not (rom_root / "USA").exists():
            pytest.skip("ROM set not present")
        return vgm_root, rom_root

    def test_usa_filter_selects_a_subset_including_mega_man(self, roots):
        vgm_root, rom_root = roots
        everything = data.song_paths(vgm_root)
        usa = data.song_paths(vgm_root, rom_root)
        assert 0 < len(usa) < len(everything)
        games = {data.game_of(p) for p in usa}
        assert len([g for g in games if "MegaMan" in g]) == 6  # all six NES titles

    def test_usa_subset_is_free_of_expansion_audio(self, roots):
        """A USA cartridge cannot carry it: the NES has no cartridge audio pin."""
        vgm_root, rom_root = roots
        for path in data.song_paths(vgm_root, rom_root)[::97]:
            data.ticks_of(path)  # raises if a register is outside the 2A03

    def test_real_song_round_trips(self, roots):
        vgm_root, rom_root = roots
        path = next(p for p in data.song_paths(vgm_root, rom_root) if "MegaMan2_17" in p.name)
        ticks = data.ticks_of(path)
        vocab = data.Vocab.build(
            pairs=(w for tick in ticks for w in tick), games=[data.game_of(path)]
        )
        tokens = data.encode(ticks, vocab, game=data.game_of(path))
        assert data.decode(tokens, vocab) == ticks
