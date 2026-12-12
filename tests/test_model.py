"""Model and training-loop tests.

The one that matters is `test_model_can_memorize_a_tiny_corpus`: if the loop
cannot drive loss down on data small enough to memorize, the wiring is broken,
and no amount of training on the real corpus will reveal which part.
"""

import numpy as np
import pytest
import torch

from neuralman import data, nsf
from neuralman.model import Config, NesGPT, best_device
from neuralman.train import (
    Batches,
    Schedule,
    _lr_at,
    evaluate,
    sample,
    sample_batch,
    subset_tokens,
)


@pytest.fixture
def tiny():
    return Config(vocab_size=64, block_size=16, layers=2, heads=2, dim=32, dropout=0.0)


PAIRS = [(0x00, 0xBF), (0x02, 0xFD), (0x03, 0xF8), (0x15, 0x0F)]


@pytest.fixture
def vocab():
    return data.Vocab.build(PAIRS, ["225_MegaMan2"])


class TestConfig:
    def test_heads_must_divide_dim(self):
        with pytest.raises(ValueError):
            Config(dim=33, heads=2)

    def test_defaults_are_small_enough_not_to_memorize_the_corpus(self):
        """~10M tokens of training data; keep the model the same order of size."""
        assert NesGPT(Config(vocab_size=750)).parameter_count < 30e6


class TestForward:
    def test_logits_have_one_row_per_position(self, tiny):
        model = NesGPT(tiny)
        idx = torch.randint(0, tiny.vocab_size, (4, tiny.block_size))
        logits, loss = model(idx)
        assert logits.shape == (4, tiny.block_size, tiny.vocab_size)
        assert loss is None

    def test_loss_is_finite_and_near_uniform_at_init(self, tiny):
        model = NesGPT(tiny)
        idx = torch.randint(0, tiny.vocab_size, (8, tiny.block_size))
        _, loss = model(idx, idx)
        assert torch.isfinite(loss)
        assert loss.item() == pytest.approx(np.log(tiny.vocab_size), abs=0.5)

    def test_sequences_longer_than_the_block_are_rejected(self, tiny):
        model = NesGPT(tiny)
        with pytest.raises(ValueError):
            model(torch.zeros((1, tiny.block_size + 1), dtype=torch.long))

    def test_attention_cannot_see_the_future(self, tiny):
        """Changing a later token must not change an earlier position's logits."""
        model = NesGPT(tiny).eval()
        a = torch.randint(0, tiny.vocab_size, (1, tiny.block_size))
        b = a.clone()
        b[0, -1] = (b[0, -1] + 1) % tiny.vocab_size
        with torch.no_grad():
            assert torch.allclose(model(a)[0][:, :-1], model(b)[0][:, :-1], atol=1e-5)

    def test_head_is_tied_to_the_embedding(self, tiny):
        model = NesGPT(tiny)
        assert model.head.weight is model.tokens.weight


class TestGenerate:
    def test_generates_the_requested_number_of_tokens(self, tiny):
        model = NesGPT(tiny)
        out = model.generate(torch.zeros((1, 1), dtype=torch.long), 20)
        assert out.shape == (1, 21)

    def test_context_is_cropped_beyond_the_block_size(self, tiny):
        model = NesGPT(tiny)
        out = model.generate(torch.zeros((1, 1), dtype=torch.long), tiny.block_size * 2)
        assert out.shape == (1, tiny.block_size * 2 + 1)

    def test_stop_token_ends_generation_early(self, tiny):
        """Greedy decoding is deterministic, so make its first token the stop
        token and generation must halt immediately."""
        model = NesGPT(tiny).eval()
        start = torch.zeros((1, 1), dtype=torch.long)
        first = int(model.generate(start, 1, top_k=1)[0, -1])
        assert model.generate(start, 50, top_k=1, stop=first).shape[1] == 2

    def test_greedy_decoding_is_deterministic(self, tiny):
        """top_k=1 leaves one candidate with nonzero probability, so repeated
        runs must agree exactly. Low temperature alone guarantees nothing."""
        model = NesGPT(tiny).eval()
        start = torch.zeros((1, 1), dtype=torch.long)
        assert torch.equal(model.generate(start, 30, top_k=1), model.generate(start, 30, top_k=1))

    def test_a_batch_runs_until_every_row_has_stopped(self):
        """Rows reach the stop token on different steps, so the stop has to be
        remembered per row: generation ends once each row has hit it, and not
        when they happen to hit it together.

        A four-symbol vocabulary makes the stop token likely enough that every
        row finds it quickly, and sampling (not greedy) makes the rows diverge
        in the first place.
        """
        torch.manual_seed(0)
        model = NesGPT(Config(vocab_size=4, block_size=16, layers=1, heads=1, dim=8)).eval()
        out = model.generate(torch.zeros((4, 1), dtype=torch.long), 200, stop=0)
        assert all(0 in row[1:] for row in out.tolist()), "a row never reached the stop"
        assert out.shape[1] < 201, "ran to max_tokens instead of stopping"

    def test_nucleus_sampling_keeps_output_in_vocabulary(self, tiny):
        model = NesGPT(tiny)
        out = model.generate(torch.zeros((1, 1), dtype=torch.long), 40, top_p=0.9)
        assert out.max().item() < tiny.vocab_size
        assert out.min().item() >= 0


class TestBatches:
    def test_targets_are_inputs_shifted_by_one(self):
        tokens = np.arange(200, dtype=np.int64)
        x, y = Batches(tokens, block_size=8, device="cpu", seed=0)(4)
        assert x.shape == y.shape == (4, 8)
        assert torch.equal(x[:, 1:], y[:, :-1])

    def test_refuses_a_stream_shorter_than_the_block(self):
        with pytest.raises(ValueError):
            Batches(np.arange(5), block_size=16, device="cpu")

    def test_sampling_is_reproducible(self):
        tokens = np.arange(500, dtype=np.int64)
        first = Batches(tokens, 8, "cpu", seed=3)(4)[0]
        assert torch.equal(first, Batches(tokens, 8, "cpu", seed=3)(4)[0])


class TestSchedule:
    def test_warmup_rises_from_near_zero(self):
        schedule = Schedule(steps=1000, warmup=100, learning_rate=1e-3)
        assert _lr_at(0, schedule) == pytest.approx(1e-5)
        assert _lr_at(99, schedule) == pytest.approx(1e-3)

    def test_decays_to_the_floor_by_the_last_step(self):
        schedule = Schedule(steps=1000, warmup=100, learning_rate=1e-3, min_lr_fraction=0.1)
        assert _lr_at(999, schedule) == pytest.approx(1e-4, rel=0.02)

    def test_never_exceeds_the_peak(self):
        schedule = Schedule(steps=500, warmup=50, learning_rate=1e-3)
        assert max(_lr_at(s, schedule) for s in range(500)) <= 1e-3 + 1e-12


class TestSubsetTokens:
    @pytest.fixture
    def corpus(self, vocab, tmp_path):
        songs = [
            ("225_MegaMan2_01_x.vgm", 0xFD),
            ("225_MegaMan2_02_y.vgm", 0xFD),
            ("001_Zelda_01_z.vgm", 0xFD),
        ]
        streams, names, offsets = [], [], [0]
        for name, timer in songs:
            ticks = [[(0x00, 0xBF), (0x02, timer)], []] * 10
            tokens = data.encode(ticks, vocab, game="225_MegaMan2")
            streams.append(np.array(tokens, dtype=np.int16))
            names.append(name)
            offsets.append(offsets[-1] + len(tokens))
        return data.Corpus(
            tokens=np.concatenate(streams).astype(np.int64),
            offsets=np.array(offsets),
            names=np.array(names),
            vocab=vocab,
        )

    def test_no_pattern_returns_everything(self, corpus):
        assert len(subset_tokens(corpus, None)) == len(corpus.tokens)

    def test_pattern_selects_matching_songs(self, corpus):
        selected = subset_tokens(corpus, "MegaMan")
        assert len(selected) == len(corpus.song(0)) + len(corpus.song(1))

    def test_matching_is_case_insensitive(self, corpus):
        assert len(corpus.matching("megaman")) == 2

    def test_unmatched_pattern_is_an_error(self, corpus):
        with pytest.raises(ValueError):
            subset_tokens(corpus, "Castlevania")


class TestTrainingActuallyLearns:
    def test_model_can_memorize_a_tiny_corpus(self):
        """Loss on a short repeating stream must collapse. This is the smoke
        test for the whole optimizer / batching / loss wiring."""
        torch.manual_seed(0)
        config = Config(vocab_size=16, block_size=16, layers=2, heads=2, dim=64, dropout=0.0)
        model = NesGPT(config)
        pattern = np.tile(np.arange(8, dtype=np.int64), 200)
        batches = Batches(pattern, config.block_size, "cpu", seed=0)
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)

        start = evaluate(model, batches, 5, 8)
        for _ in range(150):
            _, loss = model(*batches(8))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        assert evaluate(model, batches, 5, 8) < start / 10

    def test_batched_sampling_returns_one_song_per_row(self, vocab):
        """A batch must come back as independent songs, not one shared stream."""
        config = Config(vocab_size=vocab.size, block_size=64, layers=2, heads=2, dim=32)
        model = NesGPT(config).to(best_device())
        songs = sample_batch(model, vocab, 4, game="225_MegaMan2", max_tokens=80, seed=0)
        assert len(songs) == 4
        assert all(0 <= r <= 0x17 for song in songs for tick in song for r, _ in tick)
        assert len({tuple(map(tuple, song)) for song in songs}) > 1, "rows are identical"

    def test_sampled_output_is_renderable_audio(self, vocab):
        """End to end: an untrained model still has to produce a playable file."""
        config = Config(vocab_size=vocab.size, block_size=64, layers=2, heads=2, dim=32)
        model = NesGPT(config).to(best_device())
        ticks = sample(model, vocab, game="225_MegaMan2", max_tokens=200, seed=0)
        assert all(0 <= r <= 0x17 for tick in ticks for r, _ in tick)
        if any(ticks):
            assert len(nsf.build(ticks)) > 128
