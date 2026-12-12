# Sources

Where the material in `research/` came from, and what may be done with it.
Checked December 2026; copyright status is stated for the United States, since
that is where this is hosted.

## `schenker/` — primary texts, OCR'd

Heinrich Schenker (1868–1935), *Neue musikalische Theorien und Phantasien*.
Plain-text OCR layers (`*_djvu.txt`) downloaded from the Internet Archive. The
scans are of first editions; OCR quality is good for the Antiqua volumes and
noticeably worse for the Fraktur one.

| File | Volume | Published | Archive.org identifier |
|---|---|---|---|
| `Harmonielehre-1906.txt` | Bd. I | 1906 | `neuemusikalische01sche` |
| `Kontrapunkt-1-1910.txt` | Bd. II/1, *Cantus firmus und zweistimmiger Satz* | 1910 | `neuemusikalische21sche` |
| `Kontrapunkt-2-1922.txt` | Bd. II/2, *Drei- und mehrstimmiger Satz* | 1922 | `neuemusikalische22sche` |
| `Meisterwerk-1-1925.txt` | *Das Meisterwerk in der Musik*, Jahrbuch I | 1925 | `schenker_dasmeisterwerkindermusik_v_1_1925` |

Each was identified from its own title page — the Kontrapunkt volumes by
`1910 / ZWEISTIMMIGER / ERSTER HALBBAND` against
`1922 / MEHRSTIMMIGER / ZWEITER HALBBAND`.

**Copyright.** All four were published before 1931 and are in the public domain
in the United States. In life+70 countries all of Schenker is public domain
(he died in 1935).

**Not here.** Two duplicate scans were dropped: a second Harmonielehre (the
IMSLP upload, `imslp-schenker-heinrich`) and a second Kontrapunkt I (the
Wellesley College scan, `kontrapunkt21sche`).

Three things could not be obtained:

- ***Der freie Satz*** (1935), Bd. III — where the `Ursatz` and the structural
  levels actually live. **Not public domain in the United States** until 2031
  (95 years from publication). It is public domain in Canada and the EU, and
  IMSLP hosts it under that status. Deliberately not downloaded.
- ***Der Tonwille*** (1921–24) — US public domain by date, but no free scan
  exists. Zero hits on the Internet Archive; behind RIPM, OUP and library
  access.
- ***Das Meisterwerk*** volumes II (1926) and III (1930) — also US public
  domain by date, also not on the Internet Archive.

**What is in which.** `Urlinie` appears 165 times in *Das Meisterwerk* I and
not once in *Harmonielehre* or *Kontrapunkt*. The hierarchical theory arrives
in 1925; the earlier volumes are scale-step harmony and species counterpoint.
So the freely available Schenker is, awkwardly, the Schenker without the
hierarchy.

## `schenkerian-analysis/` — machine-readable analyses

Schenker's own analyses are prose and hand-drawn graphs. These are the
formalised, parseable versions.

### `kirlin-dataset/`

41 common-practice keyboard excerpts (Bach, Handel, Haydn, Mozart, Schubert),
each as a MusicXML score plus a `.analysis` file giving a Schenkerian reading:
Roman numerals per bar, the `urlinie` and `bassbrechung`, and a nested tree
hanging each surface note off a structural parent.

```
c 1d3-1 I    c 2g3-1 II    c 2a3-1 V    c 3d3-1 I
urlinie    1f#5-1  2e5-1  3d5-1
bassbrech  1d3-1   2a3-1  3d3-1
 1f#5-1 ( 1d5-1 )
```

Source: <https://www.cs.rhodes.edu/~kirlinp/dissdata.zip> (extracted here).
**Licence: CC-BY.** Cite Phillip B. Kirlin's dissertation, and
`kirlin-2014-ismir.pdf` for the data set itself.

### Papers

- `kirlin-2014-ismir.pdf` — Kirlin, "A Data Set for Computational Studies of
  Schenkerian Analysis", ISMIR 2014. **CC BY 4.0.**
- `nihahn-2024-arxiv-2408.07184.pdf` — Ni-Hahn et al., "A New Dataset,
  Notation Software, and Representation for Computational Schenkerian
  Analysis", arXiv:2408.07184 (2024). Extends the above past 140 excerpts;
  notes Kirlin's 41 were the only sizeable public set until then.

**A caution recorded with the data.** Both sets are common-practice keyboard
music in major keys. Chiptune is modal, fond of chromatic mediants and
riff-driven, and NES stage themes are loops that never close — so the `Ursatz`,
a theory of closure, is the wrong plan grammar for them. Forty-one excerpts is
an evaluation set, not a training corpus. See `../Musical-Structure.md` for
what the loop-and-phrase grammar actually looks like in this repertoire.

## Pre-existing

- `Hochreiter97_lstm.pdf` — Hochreiter & Schmidhuber, "Long Short-Term Memory".
- `IDSIA-07-02.pdf`
- `prior_art.md`
