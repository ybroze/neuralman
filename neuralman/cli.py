"""Command line: fetch, build, render, train, sample."""

from __future__ import annotations

import argparse
import sys
import tarfile
import urllib.request
from pathlib import Path

from . import data, gme, nsf, vgm

# NES-MDB's raw register logs, as published with the ISMIR 2018 paper. Only
# these are used: the score formats are resampled to 24 Hz and lose the note
# gating and the vibrato.
VGM_URL = (
    "https://drive.usercontent.google.com/download"
    "?id=1lx03YN-giEPuNdQiiuKTSfZRu2Dt7Uf8&export=download&confirm=t"
)
DATA_DIR = Path("data")
VGM_ROOT = DATA_DIR / "vgm" / "nesmdb_vgm"
ROM_ROOT = Path("roms/NES Fullset")  # the authority on which releases are USA
OUT_DIR = Path("out")


def cmd_fetch(args):
    """Download and unpack NES-MDB's register logs."""
    DATA_DIR.mkdir(exist_ok=True)
    for name, url in (("vgm", VGM_URL),):
        archive = DATA_DIR / f"{name}.tar.gz"
        if not archive.exists() or args.force:
            print(f"downloading {name} -> {archive}")
            urllib.request.urlretrieve(url, archive)
        target = DATA_DIR / name
        target.mkdir(exist_ok=True)
        with tarfile.open(archive) as tar:
            tar.extractall(target, filter="data")
        archive.unlink()
        print(f"{name}: {len(list(target.rglob('*.vgm')))} songs under {target}")
    return 0


def cmd_build(args):
    """Tokenize the USA corpus into .npz caches, one per split."""
    usa = data.song_paths(VGM_ROOT, ROM_ROOT)
    games = {data.game_of(p) for p in usa}
    print(f"{len(games)} USA games, {len(usa)} songs (of {len(data.song_paths(VGM_ROOT))})")
    for split, out in data.build_corpus(VGM_ROOT, ROM_ROOT, DATA_DIR, rate=args.rate).items():
        corpus = data.Corpus.load(out)
        print(
            f"{split}: {len(corpus)} songs, {len(corpus.tokens) / 1e6:.2f}M tokens, "
            f"vocab {corpus.vocab.size} -> {out}"
        )
    return 0


def emit(blob, seconds, stem, stems=False):
    """Write assembled NSF bytes out, and render them to .wav through libgme."""
    OUT_DIR.mkdir(exist_ok=True)
    nsf.write(OUT_DIR / f"{stem}.nsf", blob)
    gme.write_wav(OUT_DIR / f"{stem}.wav", gme.render(blob, seconds))
    if stems:
        for voice, track in gme.stems(blob, seconds).items():
            gme.write_wav(OUT_DIR / f"{stem}.{voice.lower().replace(' ', '')}.wav", track)
    print(f"{seconds:6.1f}s  {len(blob) / 1024:5.1f} KB  {OUT_DIR / stem}.nsf + .wav")


def cmd_render(args):
    """Replay the games' own register logs: ground truth, nothing inferred.

    This reads the raw VGM rather than the 24 Hz score, because the score
    formats are resampled and lose the $4015 gating that separates notes and
    the ~50 Hz timer writes that are vibrato.
    """
    matches = sorted(VGM_ROOT.glob(f"*/*{args.pattern}*.vgm"))[: args.limit]
    if not matches:
        print(f"no songs matching {args.pattern!r} under {VGM_ROOT}", file=sys.stderr)
        return 1
    for path in matches:
        blob = vgm.load(path)
        stem = path.stem
        ticks = nsf.dedupe(vgm.ticks(blob, args.rate))
        emit(
            nsf.build(ticks, rate=args.rate, title=stem),
            vgm.duration(blob),
            stem,
            args.stems,
        )
    return 0


def cmd_train(args):
    from .model import Config
    from .train import Schedule, train

    train_corpus = data.Corpus.load(DATA_DIR / "train.npz")
    valid_corpus = data.Corpus.load(DATA_DIR / "valid.npz")
    config = Config(
        block_size=args.block_size,
        layers=args.layers,
        heads=args.heads,
        dim=args.dim,
        dropout=args.dropout,
    )
    schedule = Schedule(
        steps=args.steps,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        seed=args.seed,
    )
    train(
        train_corpus,
        valid_corpus,
        out_path=args.out,
        config=config,
        schedule=schedule,
        only=args.only,
        init_from=args.init_from,
    )
    return 0


def cmd_sample(args):
    """Generate songs, `--batch` of them per forward pass."""
    from .train import load_model, sample_batch

    model, vocab = load_model(args.checkpoint)
    name = args.game or "nes"
    for first in range(0, args.count, args.batch):
        songs = sample_batch(
            model,
            vocab,
            min(args.batch, args.count - first),
            game=args.game,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            seed=None if args.seed is None else args.seed + first,
        )
        for n, ticks in enumerate(songs, start=first):
            stem = f"{name}_{n:02d}"
            if not any(ticks):
                print(f"{stem}: generated nothing (try a higher --max-tokens)", file=sys.stderr)
                continue
            try:
                blob = nsf.build(ticks, rate=args.rate, title=stem)
            except ValueError as exc:
                # One unassemblable song must not cost us the other ninety-nine.
                print(f"{stem}: {exc}", file=sys.stderr)
                continue
            emit(blob, len(ticks) / args.rate, stem, args.stems)
    return 0


def cmd_games(args):
    """List the game tags available for conditioning."""
    corpus = data.Corpus.load(DATA_DIR / "train.npz")
    games = [g for g in corpus.vocab.games if args.pattern.lower() in g.lower()]
    for game in games:
        print(f"{game}  ({len(corpus.matching(game))} songs)")
    print(f"{len(games)} games")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(prog="neuralman", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    fetch = sub.add_parser("fetch", help="download NES-MDB register logs")
    fetch.add_argument("--force", action="store_true", help="re-download even if present")
    fetch.set_defaults(func=cmd_fetch)

    build = sub.add_parser("build", help="tokenize the USA corpus")
    build.add_argument("--rate", type=float, default=nsf.NTSC_FRAME_RATE)
    build.set_defaults(func=cmd_build)

    render = sub.add_parser("render", help="replay a game's own register log")
    render.add_argument("pattern", nargs="?", default="MegaMan")
    render.add_argument("--limit", type=int, default=5)
    render.add_argument("--rate", type=float, default=nsf.NTSC_FRAME_RATE)
    render.add_argument("--stems", action="store_true", help="also write one wav per voice")
    render.set_defaults(func=cmd_render)

    games = sub.add_parser("games", help="list conditioning tags")
    games.add_argument("pattern", nargs="?", default="")
    games.set_defaults(func=cmd_games)

    train_cmd = sub.add_parser("train", help="train or fine-tune")
    train_cmd.add_argument("--out", type=Path, default=Path("models/nes.pt"))
    train_cmd.add_argument("--only", help="restrict to songs matching this, e.g. MegaMan")
    train_cmd.add_argument("--init-from", type=Path, help="start from these weights")
    train_cmd.add_argument("--steps", type=int, default=4000)
    train_cmd.add_argument("--batch-size", type=int, default=32)
    train_cmd.add_argument("--learning-rate", type=float, default=3e-4)
    train_cmd.add_argument("--block-size", type=int, default=512)
    train_cmd.add_argument("--layers", type=int, default=6)
    train_cmd.add_argument("--heads", type=int, default=6)
    train_cmd.add_argument("--dim", type=int, default=384)
    train_cmd.add_argument("--dropout", type=float, default=0.15)
    train_cmd.add_argument("--seed", type=int, default=1337)
    train_cmd.set_defaults(func=cmd_train)

    sample_cmd = sub.add_parser("sample", help="generate new songs")
    sample_cmd.add_argument("checkpoint", type=Path)
    sample_cmd.add_argument("--game", help="conditioning tag, e.g. 225_MegaMan2")
    sample_cmd.add_argument("--count", type=int, default=5)
    # Rows share each forward pass, so this trades memory for wall clock.
    sample_cmd.add_argument("--batch", type=int, default=10, help="songs per forward pass")
    sample_cmd.add_argument("--max-tokens", type=int, default=6000)
    sample_cmd.add_argument("--rate", type=float, default=nsf.NTSC_FRAME_RATE)
    sample_cmd.add_argument("--temperature", type=float, default=1.0)
    sample_cmd.add_argument("--top-p", type=float, default=0.95)
    sample_cmd.add_argument("--stems", action="store_true", help="also write one wav per voice")
    sample_cmd.add_argument("--seed", type=int, default=None)
    sample_cmd.set_defaults(func=cmd_sample)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
