"""Render NSF data through game-music-emu, blargg's reference NES emulator.

This is the synthesizer. It is not ours, on purpose: `Nes_Apu` is the
implementation most chiptune players are built on, it has been correct for
twenty years, and it models the things a from-scratch DSP quietly gets wrong --
band-limited waveform edges, the real DAC curve, the output filtering.

ctypes against the installed shared library, so there is no subprocess and the
audio never goes through a file.

    brew install game-music-emu     # macOS
    apt install libgme-dev          # Debian/Ubuntu
"""

from __future__ import annotations

import ctypes
import ctypes.util
import wave
from functools import lru_cache
from pathlib import Path

import numpy as np

SAMPLE_RATE = 44100
CHANNELS = 2  # gme always renders stereo


class GmeNotFound(RuntimeError):
    pass


class GmeError(RuntimeError):
    pass


_SEARCH = (
    "gme",
    "/opt/homebrew/lib/libgme.dylib",
    "/usr/local/lib/libgme.dylib",
    "/usr/lib/x86_64-linux-gnu/libgme.so",
)


@lru_cache(maxsize=1)
def library() -> ctypes.CDLL:
    """Locate and bind libgme once."""
    for candidate in _SEARCH:
        path = ctypes.util.find_library(candidate) if "/" not in candidate else candidate
        if not path or ("/" in candidate and not Path(candidate).exists()):
            continue
        try:
            lib = ctypes.CDLL(path)
        except OSError:
            continue
        _declare(lib)
        return lib
    raise GmeNotFound(
        "libgme not found. Install game-music-emu: "
        "`brew install game-music-emu` or `apt install libgme-dev`."
    )


def _declare(lib):
    lib.gme_open_data.argtypes = [
        ctypes.c_void_p,
        ctypes.c_long,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_int,
    ]
    lib.gme_open_data.restype = ctypes.c_char_p
    lib.gme_start_track.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.gme_start_track.restype = ctypes.c_char_p
    lib.gme_play.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_short)]
    lib.gme_play.restype = ctypes.c_char_p
    lib.gme_delete.argtypes = [ctypes.c_void_p]
    lib.gme_delete.restype = None
    lib.gme_voice_count.argtypes = [ctypes.c_void_p]
    lib.gme_voice_count.restype = ctypes.c_int
    lib.gme_voice_name.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.gme_voice_name.restype = ctypes.c_char_p
    lib.gme_mute_voices.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.gme_mute_voices.restype = None
    lib.gme_enable_accuracy.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.gme_enable_accuracy.restype = None
    lib.gme_identify_header.argtypes = [ctypes.c_void_p]
    lib.gme_identify_header.restype = ctypes.c_char_p


def available() -> bool:
    try:
        library()
        return True
    except GmeNotFound:
        return False


def identify(nsf_data: bytes) -> str:
    """What gme thinks this data is: 'NSF', 'VGM', or '' if unrecognized."""
    buffer = ctypes.create_string_buffer(bytes(nsf_data[:64]), 64)
    return library().gme_identify_header(buffer).decode()


class Player:
    """An open emulator for one piece of music. Use as a context manager."""

    def __init__(self, nsf_data: bytes, sample_rate=SAMPLE_RATE, accurate=True):
        self.lib = library()
        self.sample_rate = sample_rate
        self._emu = ctypes.c_void_p()
        data = bytes(nsf_data)
        error = self.lib.gme_open_data(data, len(data), ctypes.byref(self._emu), sample_rate)
        if error:
            raise GmeError(error.decode())
        if accurate:
            self.lib.gme_enable_accuracy(self._emu, 1)
        error = self.lib.gme_start_track(self._emu, 0)
        if error:
            self.close()
            raise GmeError(error.decode())

    @property
    def voices(self) -> list[str]:
        count = self.lib.gme_voice_count(self._emu)
        return [self.lib.gme_voice_name(self._emu, i).decode() for i in range(count)]

    def mute(self, mask: int):
        """Silence voices by bitmask; bit i mutes `self.voices[i]`."""
        self.lib.gme_mute_voices(self._emu, mask)

    def read(self, seconds: float) -> np.ndarray:
        """Render `seconds` of stereo audio as float32 in [-1, 1]."""
        frames = int(round(seconds * self.sample_rate))
        shorts = frames * CHANNELS
        buffer = (ctypes.c_short * shorts)()
        error = self.lib.gme_play(self._emu, shorts, buffer)
        if error:
            raise GmeError(error.decode())
        return np.frombuffer(buffer, dtype="<i2").astype(np.float32).reshape(-1, CHANNELS) / 32768.0

    def close(self):
        if self._emu:
            self.lib.gme_delete(self._emu)
            self._emu = ctypes.c_void_p()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def render(nsf_data: bytes, seconds: float, sample_rate=SAMPLE_RATE, mono=True, mute=0):
    """Render NSF bytes to audio. Mono by default, since the NES is mono."""
    with Player(nsf_data, sample_rate) as player:
        if mute:
            player.mute(mute)
        audio = player.read(seconds)
    return audio.mean(axis=1) if mono else audio


def stems(nsf_data: bytes, seconds: float, sample_rate=SAMPLE_RATE) -> dict[str, np.ndarray]:
    """One mono track per APU voice, by muting all the others."""
    with Player(nsf_data, sample_rate) as probe:
        names = probe.voices
    everything = (1 << len(names)) - 1
    return {
        name: render(nsf_data, seconds, sample_rate, mute=everything & ~(1 << i))
        for i, name in enumerate(names)
    }


def write_wav(path, audio, sample_rate=SAMPLE_RATE):
    """Write mono or stereo float audio as 16-bit PCM."""
    audio = np.asarray(audio)
    pcm = np.round(np.clip(audio, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(str(Path(path)), "wb") as out:
        out.setnchannels(1 if pcm.ndim == 1 else pcm.shape[1])
        out.setsampwidth(2)
        out.setframerate(sample_rate)
        out.writeframes(pcm.tobytes())
    return path
