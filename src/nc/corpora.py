"""Build the three-language corpus for the multilingual model.

    uv run nc data multi        # needs data/enwik8; downloads the rest (about 310 MB)

Writes nine plain UTF-8 files into data/multi/:

    english.train.txt   english.val.txt   english.test.txt
    hindi.train.txt     hindi.val.txt     hindi.test.txt
    hinglish.train.txt  hinglish.val.txt  hinglish.test.txt

and a manifest.json with the size and SHA-256 of each. Training reads the
train and val files; the benchmark compresses the test files. Nothing else
ever reads a test file.

The build is deterministic: every download is pinned to one revision, and the
text is taken in file order with no shuffling, so the laptop and Kaggle build
byte-identical files. That is what makes "the model never saw the test split"
checkable: compare the manifests.

Sources and licences (checked 2026-12-17 on each dataset's own page):

- English: enwik8, the standard 90/5/5 MB split by position.
- Hindi: Hindi Wikipedia plain text, `wikimedia/wikipedia` config `20231101.hi`
  on Hugging Face, CC BY-SA 3.0 and GFDL. The first 100 MB of articles.
- Hinglish, two sources, both CC BY 4.0:
  - COMI-LINGUA (`LingoIITGN/COMI-LINGUA`, translation task): news and social
    sentences that mix Devanagari with English words, plus the first
    annotator's Roman-script version of each sentence.
  - PHINC (`veezbo/phinc`): 13,738 Roman-script code-mixed tweets.
"""

import csv
import hashlib
import json
import unicodedata
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

from nc.data import ENWIK8_SIZE, fetch

HF = "https://huggingface.co/datasets"
LANGUAGES = ("english", "hindi", "hinglish")
PARTS = ("train", "val", "test")


@dataclass(frozen=True)
class Remote:
    url: str
    path: str  # where it is kept under data/raw/
    size: int


_WIKI = f"{HF}/wikimedia/wikipedia/resolve/b04c8d1ceb2f5cd4588862100d08de323dccfbaa/20231101.hi"
_COMI = f"{HF}/LingoIITGN/COMI-LINGUA/resolve/0214cb358e59e36da60e01d3d59ddd24df897749"
_PHINC = f"{HF}/veezbo/phinc/resolve/a50e9b699599284036f934b3f5ccc42baa6724b7"

HINDI_FILES = (
    Remote(
        f"{_WIKI}/train-00000-of-00002.parquet",
        "hiwiki/train-00000-of-00002.parquet",
        134_883_945,
    ),
    Remote(
        f"{_WIKI}/train-00001-of-00002.parquet",
        "hiwiki/train-00001-of-00002.parquet",
        102_950_659,
    ),
)
COMI_TRAIN = Remote(f"{_COMI}/MT_train.csv", "comi-lingua/MT_train.csv", 60_989_602)
COMI_TEST = Remote(f"{_COMI}/MT_test.csv", "comi-lingua/MT_test.csv", 11_592_610)
PHINC = Remote(
    f"{_PHINC}/hinglish_english_parallel_corpus.csv",
    "phinc/hinglish_english_parallel_corpus.csv",
    2_125_039,
)

HINDI_BYTES = 100_000_000  # stop adding articles once this much text is collected
VAL_FRACTION = 0.05
TEST_FRACTION = 0.05


def one_line(text: str) -> str:
    """Collapse every run of whitespace, line breaks included, to one space."""
    return " ".join(text.split())


def loose_key(text: str) -> str:
    """The text with case, spaces, punctuation and symbols removed.

    Two sentences with the same key are treated as the same sentence when
    keeping test text out of the training files.
    """
    return "".join(ch for ch in text.casefold() if unicodedata.category(ch)[0] not in "PZSC")


def split_units(
    units: list[bytes], val_fraction: float, test_fraction: float
) -> tuple[list[bytes], list[bytes], list[bytes]]:
    """Contiguous split by bytes that never cuts a unit (a line or an article).

    Train comes first, then validation, then test, as in data.split_bytes. A
    unit goes to the part its first byte falls in, so the parts are within one
    unit of the exact fractions.
    """
    total = sum(len(u) for u in units)
    train_end = total * (1 - val_fraction - test_fraction)
    val_end = total * (1 - test_fraction)
    parts: tuple[list[bytes], list[bytes], list[bytes]] = ([], [], [])
    position = 0
    for unit in units:
        parts[0 if position < train_end else 1 if position < val_end else 2].append(unit)
        position += len(unit)
    return parts


def unique(lines: Iterable[str]) -> list[str]:
    """Drop empty lines and exact repeats, keeping the first of each in order."""
    return list(dict.fromkeys(line for line in lines if line))


def _column(path: Path, name: str) -> Iterator[str]:
    csv.field_size_limit(1 << 30)
    with path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            yield one_line(row[name] or "")


def hindi_articles(parquet_paths: Iterable[Path], limit_bytes: int) -> list[bytes]:
    """Whole articles, in file order, until `limit_bytes` of text is collected.

    Each article is its title, a blank line, its text and a blank line. The
    last article is kept whole, so the total runs slightly over the limit.
    """
    import pyarrow.parquet as pq  # only data preparation needs pyarrow

    articles: list[bytes] = []
    total = 0
    for path in parquet_paths:
        table = pq.ParquetFile(path)
        for batch in table.iter_batches(batch_size=2000, columns=["title", "text"]):
            titles = batch.column("title").to_pylist()
            texts = batch.column("text").to_pylist()
            for title, text in zip(titles, texts, strict=True):
                body = (text or "").replace("\r\n", "\n").strip()
                if not body:
                    continue
                article = f"{one_line(title or '')}\n\n{body}\n\n".encode()
                articles.append(article)
                total += len(article)
                if total >= limit_bytes:
                    return articles
    return articles


def hinglish_parts(
    comi_train: Path, comi_test: Path, phinc: Path
) -> tuple[list[bytes], list[bytes], list[bytes]]:
    """Hinglish lines as (train, val, test).

    COMI-LINGUA ships its own train and test files, and that boundary is kept:
    a sentence and its Roman-script version always land on the same side, so
    the test part holds no rewording of a training sentence. Validation is the
    tail of the training sentences. PHINC has no split of its own and is cut
    90/5/5 in file order.

    Within each part the three kinds of line come as three blocks (mixed
    script, Roman script, tweets), not interleaved: a sentence followed
    directly by its own transliteration would be unrealistically easy to code.
    """

    def lines(values: Iterable[str]) -> list[bytes]:
        return [(v + "\n").encode() for v in values]

    def comi(path: Path) -> list[tuple[str, str]]:
        mixed = _column(path, "Sentences")
        roman = _column(path, "Annotator_1_RH_translation")
        seen: dict[str, str] = {}
        for m, r in zip(mixed, roman, strict=True):
            if m and m not in seen:
                seen[m] = r
        return list(seen.items())

    test_pairs = comi(comi_test)
    # Drop every training sentence that matches a test sentence in either
    # script once case, spacing and punctuation are ignored: the source repeats
    # some news sentences with small differences, and their Roman forms can
    # come out identical.
    held_out = {loose_key(text) for pair in test_pairs for text in pair}
    train_pairs = [
        (m, r)
        for m, r in comi(comi_train)
        if loose_key(m) not in held_out and loose_key(r) not in held_out
    ]
    n_val = int(len(train_pairs) * VAL_FRACTION / (1 - TEST_FRACTION))
    val_pairs = train_pairs[len(train_pairs) - n_val :]
    train_pairs = train_pairs[: len(train_pairs) - n_val]

    tweets = lines(unique(_column(phinc, "Sentence")))
    tweet_train, tweet_val, tweet_test = split_units(tweets, VAL_FRACTION, TEST_FRACTION)
    tweet_keys = {loose_key(t.decode()) for t in tweet_test}
    tweet_train = [t for t in tweet_train if loose_key(t.decode()) not in tweet_keys]
    tweet_val = [t for t in tweet_val if loose_key(t.decode()) not in tweet_keys]
    tweet_parts = (tweet_train, tweet_val, tweet_test)

    parts = []
    for pairs, tweet_part in zip((train_pairs, val_pairs, test_pairs), tweet_parts, strict=True):
        mixed_block = lines(m for m, _ in pairs)
        roman_block = lines(unique(r for _, r in pairs))
        parts.append(mixed_block + roman_block + tweet_part)
    return parts[0], parts[1], parts[2]


def english_parts(enwik8: Path) -> tuple[list[bytes], list[bytes], list[bytes]]:
    """The standard enwik8 split by position: 90 MB, 5 MB, 5 MB."""
    data = enwik8.read_bytes()
    if len(data) != ENWIK8_SIZE:
        raise ValueError(f"{enwik8} is not the 100,000,000-byte enwik8 file")
    return [data[:90_000_000]], [data[90_000_000:95_000_000]], [data[95_000_000:]]


def write_parts(
    dest: Path, language: str, parts: tuple[list[bytes], list[bytes], list[bytes]]
) -> dict[str, dict]:
    """Write <language>.<part>.txt for the three parts; return their manifest entries."""
    dest.mkdir(parents=True, exist_ok=True)
    entries = {}
    for part, units in zip(PARTS, parts, strict=True):
        blob = b"".join(units)
        name = f"{language}.{part}.txt"
        (dest / name).write_bytes(blob)
        entries[name] = {"bytes": len(blob), "sha256": hashlib.sha256(blob).hexdigest()}
    return entries


# Size and SHA-256 of every file `build_multi` wrote on 2026-12-17. A build
# that produces anything else stops with an error, so a model can only be
# trained on, and tested against, exactly these splits.
EXPECTED: dict[str, dict] = {
    "english.train.txt": {
        "bytes": 90000000,
        "sha256": "f8978bd9ca51fbea387d5145d310652ab39904bcbc8ab2647932c8c2e0539e64",
    },
    "english.val.txt": {
        "bytes": 5000000,
        "sha256": "16b8b889f05ebeb5684d497d49383e8e55eb3634cee2f9a023dcab68cbf64f17",
    },
    "english.test.txt": {
        "bytes": 5000000,
        "sha256": "86f62c0adeb6c27763f308b8913bec743626421a4d2b4010f1e177a40eef7750",
    },
    "hindi.train.txt": {
        "bytes": 90025207,
        "sha256": "778a85ece46bf99b8d6be4761120dc05407503c479f5498a942896a8904dbeaa",
    },
    "hindi.val.txt": {
        "bytes": 4989148,
        "sha256": "8bd4908568da06499394665dde6b038b3c8b55bbb24685be3e14a28b16c6effa",
    },
    "hindi.test.txt": {
        "bytes": 5000195,
        "sha256": "e66e3725b04fce500139e03ec4bcebe194c28796f5e53353f645e86cd45574b7",
    },
    "hinglish.train.txt": {
        "bytes": 10377021,
        "sha256": "3853d401f3a694917817b7dee749f09930c206ed283b6309dced337c5ea275d6",
    },
    "hinglish.val.txt": {
        "bytes": 625129,
        "sha256": "813dfbc374a938006452ae5b7e115ae72f7c0a3f97056fffb808b45739356c9a",
    },
    "hinglish.test.txt": {
        "bytes": 1924423,
        "sha256": "f7ffd211caaba2aed99d918b96052e2e4cabd5dea18d97593fde9f147c3263ea",
    },
}


def build_multi(data_dir: Path = Path("data"), say=print, check: bool = True) -> dict[str, dict]:
    """Download what is missing, build data/multi/, and check it against EXPECTED."""
    raw = data_dir / "raw"
    dest = data_dir / "multi"
    for remote in (*HINDI_FILES, COMI_TRAIN, COMI_TEST, PHINC):
        if not ((raw / remote.path).exists() and (raw / remote.path).stat().st_size == remote.size):
            say(f"downloading {remote.path} ({remote.size / 1e6:.0f} MB)")
        fetch(remote.url, raw / remote.path, remote.size)

    manifest: dict[str, dict] = {}
    say("english: slicing enwik8")
    manifest |= write_parts(dest, "english", english_parts(data_dir / "enwik8"))
    say("hindi: reading Wikipedia articles")
    articles = hindi_articles([raw / r.path for r in HINDI_FILES], HINDI_BYTES)
    manifest |= write_parts(dest, "hindi", split_units(articles, VAL_FRACTION, TEST_FRACTION))
    say("hinglish: reading COMI-LINGUA and PHINC")
    manifest |= write_parts(
        dest,
        "hinglish",
        hinglish_parts(raw / COMI_TRAIN.path, raw / COMI_TEST.path, raw / PHINC.path),
    )
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    if check and EXPECTED and manifest != EXPECTED:
        wrong = sorted(name for name in manifest if manifest[name] != EXPECTED.get(name))
        raise RuntimeError(
            f"these files differ from the recorded build: {', '.join(wrong)}. "
            "Do not train or benchmark with them."
        )
    return manifest
