"""Training and sampling.

One loop serves both jobs: training the general NES model on all 397 games, and
fine-tuning it on a subset (`--only MegaMan`) starting from those weights. The
difference is two flags, not two code paths.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch

from .data import Corpus, Vocab, decode
from .model import Config, NesGPT, best_device


@dataclass
class Schedule:
    steps: int = 4000
    batch_size: int = 32
    learning_rate: float = 3e-4
    weight_decay: float = 0.1
    warmup: int = 200
    min_lr_fraction: float = 0.1
    eval_every: int = 250
    eval_batches: int = 40
    grad_clip: float = 1.0
    seed: int = 1337


class Batches:
    """Random windows from one flat token stream.

    Songs are concatenated with their game token and <bos>/<eos> intact, so a
    window that straddles a boundary teaches the model how songs start and end.
    """

    def __init__(self, tokens, block_size, device, seed=0):
        if len(tokens) <= block_size + 1:
            raise ValueError(f"need more than {block_size + 1} tokens, got {len(tokens)}")
        self.tokens = torch.from_numpy(np.asarray(tokens, dtype=np.int64))
        self.block_size = block_size
        self.device = device
        self.rng = np.random.default_rng(seed)

    def __call__(self, batch_size):
        starts = self.rng.integers(0, len(self.tokens) - self.block_size - 1, batch_size)
        x = torch.stack([self.tokens[i : i + self.block_size] for i in starts])
        y = torch.stack([self.tokens[i + 1 : i + 1 + self.block_size] for i in starts])
        return x.to(self.device), y.to(self.device)


def _lr_at(step, schedule: Schedule):
    if step < schedule.warmup:
        return schedule.learning_rate * (step + 1) / schedule.warmup
    progress = (step - schedule.warmup) / max(schedule.steps - schedule.warmup, 1)
    floor = schedule.learning_rate * schedule.min_lr_fraction
    return floor + 0.5 * (schedule.learning_rate - floor) * (1 + math.cos(math.pi * progress))


@torch.no_grad()
def evaluate(model, batches: Batches, n_batches, batch_size):
    model.eval()
    losses = [model(*batches(batch_size))[1].item() for _ in range(n_batches)]
    model.train()
    return float(np.mean(losses))


def subset_tokens(corpus: Corpus, pattern: str | None) -> np.ndarray:
    """The whole stream, or just the songs whose names match `pattern`."""
    if not pattern:
        return corpus.tokens
    indices = corpus.matching(pattern)
    if not indices:
        raise ValueError(f"no songs matching {pattern!r}")
    return np.concatenate([corpus.song(i) for i in indices])


def train(
    train_corpus: Corpus,
    valid_corpus: Corpus,
    out_path,
    config: Config | None = None,
    schedule: Schedule | None = None,
    only: str | None = None,
    init_from=None,
    device=None,
    log=print,
):
    schedule = schedule or Schedule()
    device = device or best_device()
    torch.manual_seed(schedule.seed)

    train_tokens = subset_tokens(train_corpus, only)
    # A held-out subset of one game would be tiny, so fine-tuning validates
    # against every tenth matching song instead of the corpus-wide split.
    if only:
        matches = train_corpus.matching(only)
        valid_tokens = np.concatenate([train_corpus.song(i) for i in matches[::10]])
    else:
        valid_tokens = valid_corpus.tokens

    config = config or Config(vocab_size=train_corpus.vocab.size)
    config.vocab_size = train_corpus.vocab.size
    model = NesGPT(config).to(device)
    if init_from:
        model.load_state_dict(torch.load(init_from, map_location=device, weights_only=True)["model"])
        log(f"initialized from {init_from}")

    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    optimizer = torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": schedule.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=schedule.learning_rate,
        betas=(0.9, 0.95),
    )

    train_batches = Batches(train_tokens, config.block_size, device, schedule.seed)
    valid_batches = Batches(valid_tokens, config.block_size, device, schedule.seed + 1)

    log(
        f"{model.parameter_count / 1e6:.1f}M parameters on {device}; "
        f"{len(train_tokens) / 1e6:.2f}M train tokens, {len(valid_tokens) / 1e6:.2f}M valid"
        + (f"; restricted to {only!r}" if only else "")
    )

    best = float("inf")
    started = time.time()
    model.train()
    for step in range(schedule.steps):
        for group in optimizer.param_groups:
            group["lr"] = _lr_at(step, schedule)

        _, loss = model(*train_batches(schedule.batch_size))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), schedule.grad_clip)
        optimizer.step()

        last = step == schedule.steps - 1
        if step % schedule.eval_every == 0 or last:
            val = evaluate(model, valid_batches, schedule.eval_batches, schedule.batch_size)
            marker = ""
            if val < best:
                best, marker = val, "  *"
                torch.save(
                    {
                        "model": model.state_dict(),
                        "config": asdict(config),
                        "vocab": list(train_corpus.vocab.names),
                        "step": step,
                        "val_loss": val,
                        "only": only,
                    },
                    out_path,
                )
            log(
                f"step {step:5d}/{schedule.steps}  train {loss.item():.4f}  "
                f"valid {val:.4f}  lr {_lr_at(step, schedule):.2e}  "
                f"{time.time() - started:5.0f}s{marker}"
            )
    log(f"best valid loss {best:.4f} -> {out_path}")
    return best


def load_model(path, device=None):
    device = device or best_device()
    blob = torch.load(path, map_location=device, weights_only=True)
    model = NesGPT(Config(**blob["config"])).to(device)
    model.load_state_dict(blob["model"])
    model.eval()
    return model, Vocab(tuple(blob["vocab"]))


def sample(model, vocab: Vocab, **kwargs):
    """Generate one song and return it as per-tick register writes."""
    return sample_batch(model, vocab, 1, **kwargs)[0]


def sample_batch(
    model,
    vocab: Vocab,
    count: int,
    game: str | None = None,
    max_tokens=2048,
    temperature=1.0,
    top_p=0.95,
    top_k=None,
    seed=None,
    device=None,
):
    """Generate `count` songs at once, as per-tick register writes.

    There is no KV cache, so every step re-reads the whole context window.
    Doing that once for `count` rows rather than `count` times over is the
    entire reason this exists: the cost of a batch is the cost of its longest
    song, not the sum of all of them.
    """
    device = device or best_device()
    if seed is not None:
        torch.manual_seed(seed)
    prompt = [vocab.game_token(game)] if game else []
    prompt.append(vocab["<bos>"])
    idx = torch.tensor([prompt] * count, dtype=torch.long, device=device)
    out = model.generate(
        idx,
        max_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        stop=vocab["<eos>"],
    )
    return [decode(row[len(prompt) :], vocab) for row in out.tolist()]
