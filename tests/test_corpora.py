"""The multilingual corpus builder: splits that never cut or leak a unit."""

import csv
from pathlib import Path

import pytest

from nc.corpora import (
    english_parts,
    hindi_articles,
    hinglish_parts,
    loose_key,
    one_line,
    split_units,
    unique,
    write_parts,
)
from nc.data import ENWIK8_SIZE


def test_one_line_collapses_all_whitespace() -> None:
    assert one_line("  kya  haal\r\nhai\t? ") == "kya haal hai ?"


def test_loose_key_ignores_case_spacing_and_punctuation() -> None:
    assert loose_key("Nai Dilli.  Desh mein!") == loose_key("nai dilli desh mein")
    assert loose_key("देश (India) में।") == loose_key("देश India में")
    assert loose_key("देश में") != loose_key("देश से")


def test_unique_keeps_first_occurrences_in_order() -> None:
    assert unique(["b", "", "a", "b", "c", "a"]) == ["b", "a", "c"]


def test_split_units_is_contiguous_whole_and_near_the_fractions() -> None:
    units = [bytes([65 + i % 26]) * (1 + i % 7) + b"\n" for i in range(2000)]
    train, val, test = split_units(units, 0.05, 0.05)
    assert train + val + test == units  # nothing lost, cut or reordered
    total = sum(map(len, units))
    assert abs(sum(map(len, val)) / total - 0.05) < 0.01
    assert abs(sum(map(len, test)) / total - 0.05) < 0.01


def test_hindi_articles_stop_at_the_limit_and_skip_empty_text(tmp_path: Path) -> None:
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    def write(name: str, rows: list[tuple[str, str]]) -> Path:
        table = pa.table({"title": [t for t, _ in rows], "text": [x for _, x in rows]})
        pq.write_table(table, tmp_path / name)
        return tmp_path / name

    first = write("a.parquet", [("भारत", "एक देश है।\r\nदूसरी पंक्ति"), ("खाली", "  ")])
    second = write("b.parquet", [("दिल्ली", "राजधानी"), ("मुंबई", "शहर")])
    everything = hindi_articles([first, second], 10**9)
    assert [a.decode() for a in everything] == [
        "भारत\n\nएक देश है।\nदूसरी पंक्ति\n\n",
        "दिल्ली\n\nराजधानी\n\n",
        "मुंबई\n\nशहर\n\n",
    ]
    assert hindi_articles([first, second], 1) == everything[:1]
    assert len(hindi_articles([first, second], len(everything[0]) + 1)) == 2


def _comi(path: Path, rows: list[tuple[str, str]]) -> Path:
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Sentences", "Predicted_RH_translation", "Annotator_1_RH_translation"])
        for mixed, roman in rows:
            w.writerow([mixed, "ignored", roman])
    return path


def test_hinglish_parts_keep_a_sentence_and_its_roman_form_on_one_side(tmp_path: Path) -> None:
    train_rows = [(f"वाक्य {i} with English", f"vaakya {i} with English") for i in range(40)]
    test_rows = [(f"परीक्षा {i}\nline two", f"pareeksha {i}") for i in range(6)]
    # A test sentence repeated in the training file must not be trained on.
    leaked = test_rows[0]
    # So must a reworded copy: same Roman form, or differing only in punctuation.
    same_roman = ("अलग वाक्य", "Pareeksha 1.")
    near_copy = ("परीक्षा 2,  line two!", "something else")
    comi_train = _comi(
        tmp_path / "train.csv", [*train_rows, leaked, same_roman, near_copy, train_rows[0]]
    )
    comi_test = _comi(tmp_path / "test.csv", test_rows)
    phinc = tmp_path / "phinc.csv"
    with phinc.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Sentence", "English_Translation"])
        for i in range(100):
            w.writerow([f"tweet number {i} hai yaar", f"this is tweet {i}"])
        w.writerow(["tweet number 0 hai yaar", "duplicate"])
        w.writerow(["Tweet number 0, hai yaar!", "the last tweet lands in test; its twin must go"])

    train, val, test = (b"".join(p).decode() for p in hinglish_parts(comi_train, comi_test, phinc))
    train_lines, val_lines, test_lines = (set(t.splitlines()) for t in (train, val, test))
    assert not (train_lines & test_lines) and not (val_lines & test_lines)
    assert not (train_lines & val_lines)
    for i in range(6):
        assert f"परीक्षा {i} line two" in test_lines and f"pareeksha {i}" in test_lines
    # Every training sentence sits with its own Roman form, in train or in val.
    for mixed, roman in train_rows:
        side = train_lines if mixed in train_lines else val_lines
        assert mixed in side and roman in side
    assert val_lines  # some validation text exists
    assert "अलग वाक्य" not in train + val and "something else" not in train + val
    tweets = [line for line in (train + val + test).splitlines() if line.startswith("tweet")]
    assert "this is tweet 1" not in train  # translations are never included
    assert "Tweet number 0, hai yaar!" in test_lines and "tweet number 0 hai yaar" not in train
    # 102 rows: the exact repeat and the training twin of a test tweet are gone,
    # which leaves tweets 1 to 99 here plus the capitalised twin in test.
    assert len(tweets) == 99
    assert train.endswith("\n") and test.endswith("\n")


def test_english_parts_are_the_standard_split(tmp_path: Path) -> None:
    path = tmp_path / "enwik8"
    path.write_bytes(bytes(range(250)) * (ENWIK8_SIZE // 250))
    train, val, test = english_parts(path)
    assert (len(train[0]), len(val[0]), len(test[0])) == (90_000_000, 5_000_000, 5_000_000)
    assert train[0] + val[0] + test[0] == path.read_bytes()
    path.write_bytes(b"too short")
    with pytest.raises(ValueError, match="enwik8"):
        english_parts(path)


def test_write_parts_records_size_and_hash(tmp_path: Path) -> None:
    entries = write_parts(tmp_path / "multi", "hindi", ([b"ab", b"c"], [b"d"], [b"ef"]))
    assert (tmp_path / "multi" / "hindi.train.txt").read_bytes() == b"abc"
    assert entries["hindi.test.txt"]["bytes"] == 2
    assert len(entries["hindi.val.txt"]["sha256"]) == 64
