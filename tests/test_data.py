import pytest
import torch

from nc.data import get_batch, load_bytes, split_bytes


def test_load_bytes_reads_every_byte(tmp_path) -> None:
    path = tmp_path / "f.bin"
    path.write_bytes(bytes(range(256)) + "नमस्ते".encode())
    data = load_bytes(path)
    assert data.dtype == torch.uint8
    assert bytes(data.tolist()) == path.read_bytes()


def test_split_is_contiguous_disjoint_and_complete() -> None:
    data = torch.arange(200, dtype=torch.uint8)
    s = split_bytes(data, val_fraction=0.05, test_fraction=0.05)
    assert (s.train.numel(), s.val.numel(), s.test.numel()) == (180, 10, 10)
    assert torch.equal(torch.cat([s.train, s.val, s.test]), data)


def test_split_rejects_bad_fractions() -> None:
    data = torch.zeros(10, dtype=torch.uint8)
    with pytest.raises(ValueError):
        split_bytes(data, 0.6, 0.4)
    with pytest.raises(ValueError):
        split_bytes(data, -0.1, 0.1)


def test_batch_targets_are_inputs_shifted_by_one() -> None:
    data = torch.arange(250, dtype=torch.uint8)
    gen = torch.Generator().manual_seed(0)
    x, y = get_batch(data, batch_size=8, context=16, generator=gen)
    assert x.shape == y.shape == (8, 16)
    assert x.dtype == torch.long
    assert torch.equal(x[:, 1:], y[:, :-1])
    # data[i] == i here, so each target is its input plus one.
    assert torch.equal(y, x + 1)


def test_batch_can_reach_the_last_byte_and_never_overruns() -> None:
    data = torch.arange(20, dtype=torch.uint8)
    gen = torch.Generator().manual_seed(0)
    seen_last = False
    for _ in range(200):
        _, y = get_batch(data, batch_size=4, context=16, generator=gen)
        seen_last |= bool((y == 19).any())
    assert seen_last


def test_batch_is_reproducible_from_the_generator_seed() -> None:
    data = torch.randint(0, 256, (1000,), dtype=torch.uint8)
    a = get_batch(data, 4, 32, torch.Generator().manual_seed(7))
    b = get_batch(data, 4, 32, torch.Generator().manual_seed(7))
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])


def test_batch_rejects_data_shorter_than_one_crop() -> None:
    with pytest.raises(ValueError):
        get_batch(torch.zeros(16, dtype=torch.uint8), 1, 16, torch.Generator())


def test_gutenberg_text_keeps_only_the_book() -> None:
    from nc.data import gutenberg_text

    raw = (
        b"The Project Gutenberg eBook of X\r\nlicence text\r\n"
        b"*** START OF THE PROJECT GUTENBERG EBOOK X ***\r\n\r\n\r\n"
        b"Chapter 1\r\n\r\nIt is a truth.\r\n\r\n"
        b"*** END OF THE PROJECT GUTENBERG EBOOK X ***\r\nmore licence\r\n"
    )
    assert gutenberg_text(raw) == b"Chapter 1\n\nIt is a truth.\n"
    with pytest.raises(ValueError, match="markers"):
        gutenberg_text(b"no markers here")
