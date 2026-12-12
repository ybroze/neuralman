"""The corpus: APU register writes, tokenized.

The model's language is the chip's own interface. One token per
(register, value) pair that actually occurs, plus wait tokens for the ticks in
between. Nothing is quantized, nothing is reconstructed into notes, and nothing
a game's sound driver did is thrown away -- the $4015 gating that separates
notes and the ~50 Hz timer writes that are vibrato are ordinary tokens here.

The corpus is restricted to USA releases. The NES, unlike the Famicom, has no
cartridge audio pin, so a USA cartridge cannot carry expansion audio: that
restriction is what guarantees every song is plain 2A03 and will fit the driver
in `nsf.py`. The ROM set under `roms/` is the authority on which games those are.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import nsf, vgm

MAX_WAIT = 32  # longer rests decompose into several wait tokens
APU_REGISTERS = range(0x00, 0x18)  # $4000-$4017; anything above is expansion audio

_ARTICLES = ("the", "a", "an")


def title_key(name: str) -> str:
    """Normalize a game title so the two naming styles agree.

    The ROM set writes 'Guardian Legend, The (USA)'; NES-MDB writes
    'TheGuardianLegend'. Dropping region tags, punctuation and a leading or
    trailing article makes both 'guardianlegend'.
    """
    name = re.sub(r"\(.*", "", name)
    name = re.sub(r"[^a-z0-9]", "", name.lower())
    for article in _ARTICLES:
        if name.startswith(article):
            name = name[len(article) :]
        if name.endswith(article):
            name = name[: -len(article)]
    return name


def usa_titles(rom_root) -> set[str]:
    """Normalized titles of every USA release in the ROM set."""
    usa = Path(rom_root) / "USA"
    if not usa.is_dir():
        raise FileNotFoundError(f"no USA directory under {rom_root}")
    return {title_key(path.stem) for path in usa.glob("*.nes")}


def game_of(path) -> str:
    """'225_MegaMan2' from '.../225_MegaMan2_17_18DrWilyStage1.vgm'."""
    return re.sub(r"_\d\d_.*$", "", Path(path).stem)


def song_paths(vgm_root, rom_root=None, split=None) -> list[Path]:
    """Every USA song's VGM path, optionally restricted to one split."""
    vgm_root = Path(vgm_root)
    splits = [split] if split else ["train", "valid", "test"]
    paths = sorted(p for s in splits for p in (vgm_root / s).glob("*.vgm"))
    if rom_root is None:
        return paths
    usa = usa_titles(rom_root)
    return [p for p in paths if title_key(re.sub(r"^\d+_", "", game_of(p))) in usa]


def ticks_of(path, rate=nsf.NTSC_FRAME_RATE):
    """Load one song as per-tick register writes, redundant writes removed."""
    writes = nsf.dedupe(vgm.ticks(vgm.load(path), rate))
    for tick in writes:
        for register, _ in tick:
            if register not in APU_REGISTERS:
                raise ValueError(
                    f"{Path(path).name} writes ${0x4000 + register:04X}: "
                    "expansion audio is not supported"
                )
    return writes


# --- vocabulary --------------------------------------------------------------


@dataclass(frozen=True)
class Vocab:
    names: tuple[str, ...]

    @property
    def size(self) -> int:
        return len(self.names)

    def __getitem__(self, name: str) -> int:
        return self._index[name]

    def get(self, name: str, default=None):
        return self._index.get(name, default)

    def __post_init__(self):
        object.__setattr__(self, "_index", {n: i for i, n in enumerate(self.names)})

    @classmethod
    def build(cls, pairs=(), games=()) -> Vocab:
        """`pairs` are the (register, value) writes observed in the corpus."""
        names = ["<pad>", "<bos>", "<eos>"]
        names += [f"WT_{n}" for n in range(1, MAX_WAIT + 1)]
        names += [f"W_{r:02X}_{v:02X}" for r, v in sorted(set(pairs))]
        names += [f"GAME_{g}" for g in sorted(games)]
        return cls(tuple(names))

    def write_token(self, register: int, value: int) -> int:
        return self._index[f"W_{register:02X}_{value:02X}"]

    def game_token(self, game: str) -> int:
        return self._index[f"GAME_{game}"]

    @property
    def games(self) -> list[str]:
        return [n[len("GAME_") :] for n in self.names if n.startswith("GAME_")]


def _waits(vocab, count):
    while count > 0:
        step = min(count, MAX_WAIT)
        yield vocab[f"WT_{step}"]
        count -= step


def encode(ticks, vocab: Vocab, game: str | None = None) -> list[int]:
    """Turn per-tick register writes into a token stream."""
    tokens = [vocab.game_token(game)] if game else []
    tokens.append(vocab["<bos>"])

    cursor = 0
    for index, writes in enumerate(ticks):
        if not writes:
            continue
        tokens.extend(_waits(vocab, index - cursor))
        for register, value in writes:
            tokens.append(vocab.write_token(register, value))
        cursor = index
    tokens.extend(_waits(vocab, len(ticks) - cursor))
    tokens.append(vocab["<eos>"])
    return tokens


def decode(tokens, vocab: Vocab):
    """Turn a token stream back into per-tick register writes.

    Tolerant of anything a sampler might produce: unknown ids and stray
    conditioning tokens are skipped.
    """
    ticks: list[list[tuple[int, int]]] = []
    current: list[tuple[int, int]] = []
    for token in tokens:
        if not 0 <= token < vocab.size:
            continue
        name = vocab.names[token]
        if name == "<eos>":
            break
        if name.startswith(("<", "GAME_")):
            continue
        if name.startswith("WT_"):
            ticks.append(current)
            ticks.extend([] for _ in range(int(name[3:]) - 1))
            current = []
        else:
            _, register, value = name.split("_")
            current.append((int(register, 16), int(value, 16)))
    if current:
        ticks.append(current)
    return ticks


# --- corpus ------------------------------------------------------------------


SPLITS = ("train", "valid", "test")


def build_corpus(vgm_root, rom_root, out_dir, rate=nsf.NTSC_FRAME_RATE):
    """Tokenize the USA corpus, writing one .npz cache per split.

    The vocabulary spans every split, so it is built from one pass over the
    whole corpus and the songs are only parsed once.
    """
    by_split = {split: song_paths(vgm_root, rom_root, split) for split in SPLITS}
    if not any(by_split.values()):
        raise FileNotFoundError(f"no USA songs under {vgm_root}")

    loaded = {path: ticks_of(path, rate) for paths in by_split.values() for path in paths}
    vocab = Vocab.build(
        pairs=(write for ticks in loaded.values() for tick in ticks for write in tick),
        games={game_of(path) for path in loaded},
    )

    written = {}
    for split, paths in by_split.items():
        streams, names, offsets = [], [], [0]
        for path in paths:
            tokens = encode(loaded[path], vocab, game=game_of(path))
            streams.append(np.array(tokens, dtype=np.int32))
            names.append(path.name)
            offsets.append(offsets[-1] + len(tokens))
        out_path = Path(out_dir) / f"{split}.npz"
        np.savez_compressed(
            out_path,
            tokens=np.concatenate(streams) if streams else np.zeros(0, np.int32),
            offsets=np.array(offsets, dtype=np.int64),
            names=np.array(names),
            vocab=np.array(vocab.names),
            rate=np.array(rate),
        )
        written[split] = out_path
    return written


@dataclass
class Corpus:
    tokens: np.ndarray
    offsets: np.ndarray
    names: np.ndarray
    vocab: Vocab
    rate: float = nsf.NTSC_FRAME_RATE

    @classmethod
    def load(cls, path) -> Corpus:
        blob = np.load(path, allow_pickle=False)
        return cls(
            tokens=blob["tokens"].astype(np.int64),
            offsets=blob["offsets"],
            names=blob["names"],
            vocab=Vocab(tuple(blob["vocab"].tolist())),
            rate=float(blob["rate"]) if "rate" in blob else nsf.NTSC_FRAME_RATE,
        )

    def __len__(self) -> int:
        return len(self.names)

    def song(self, i: int) -> np.ndarray:
        return self.tokens[self.offsets[i] : self.offsets[i + 1]]

    def matching(self, pattern: str) -> list[int]:
        needle = pattern.lower()
        return [i for i, n in enumerate(self.names) if needle in str(n).lower()]
