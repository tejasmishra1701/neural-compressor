"""The frequency table must be exact, gap-free and identical for identical logits."""

import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from nc.cdf import TOTAL, logits_to_cum, logits_to_cum_batch, symbol_bits


def check_table(cum: list[int]) -> None:
    assert len(cum) == 257
    assert cum[0] == 0 and cum[-1] == TOTAL
    # Strictly increasing means every byte has frequency >= 1.
    assert all(b > a for a, b in zip(cum, cum[1:], strict=False))


def test_total_is_exact_and_every_byte_has_room_for_random_logits() -> None:
    torch.manual_seed(0)
    for scale in (0.01, 1.0, 10.0, 100.0):
        for _ in range(50):
            check_table(logits_to_cum(torch.randn(256) * scale))


def test_extreme_logits_still_give_a_valid_table() -> None:
    one_hot = torch.full((256,), -1000.0)
    one_hot[65] = 1000.0
    cum = logits_to_cum(one_hot)
    check_table(cum)
    # The certain byte gets everything except the 1 each that the others keep.
    assert cum[66] - cum[65] == TOTAL - 255

    check_table(logits_to_cum(torch.zeros(256)))
    check_table(logits_to_cum(torch.full((256,), 1e30)))


def test_uniform_logits_give_a_uniform_table() -> None:
    cum = logits_to_cum(torch.zeros(256))
    assert cum == [i * (TOTAL // 256) for i in range(257)]
    assert symbol_bits(cum, 0) == pytest.approx(8.0)


def test_frequencies_track_the_probabilities() -> None:
    torch.manual_seed(1)
    logits = torch.randn(256) * 3
    p = torch.softmax(logits.double(), dim=0)
    cum = logits_to_cum(logits)
    freqs = torch.tensor([b - a for a, b in zip(cum, cum[1:], strict=False)])
    # Rounding moves each probability by at most 1/TOTAL, except the top byte,
    # which also absorbs the shortfall of at most 256/TOTAL.
    assert float((freqs / TOTAL - p).abs().max()) <= 257 / TOTAL
    assert int(freqs.argmax()) == int(p.argmax())


def test_same_logits_always_give_the_same_table() -> None:
    torch.manual_seed(2)
    logits = torch.randn(256)
    first = logits_to_cum(logits)
    assert all(logits_to_cum(logits.clone()) == first for _ in range(10))


def test_ties_for_the_top_byte_are_broken_towards_the_lowest_index() -> None:
    logits = torch.full((256,), -5.0)
    logits[10] = logits[200] = 3.0
    cum = logits_to_cum(logits)
    assert cum[11] - cum[10] >= cum[201] - cum[200]


def test_bad_inputs_are_rejected() -> None:
    with pytest.raises(ValueError):
        logits_to_cum(torch.zeros(255))
    with pytest.raises(ValueError):
        logits_to_cum(torch.zeros(1, 256))
    nan = torch.zeros(256)
    nan[3] = float("nan")
    with pytest.raises(ValueError):
        logits_to_cum(nan)
    inf = torch.zeros(256)
    inf[3] = float("inf")
    with pytest.raises(ValueError):
        logits_to_cum(inf)


@given(
    st.lists(
        st.floats(min_value=-1e6, max_value=1e6, allow_nan=False, width=32),
        min_size=256,
        max_size=256,
    )
)
@settings(max_examples=200, deadline=None)
def test_any_finite_logits_give_a_valid_table(values: list[float]) -> None:
    check_table(logits_to_cum(torch.tensor(values, dtype=torch.float32)))


def test_batch_gives_a_valid_table_per_row_matching_the_single_version() -> None:
    torch.manual_seed(3)
    logits = torch.randn(7, 256) * 4
    logits[2] = 0.0  # a uniform row among the others
    tables = logits_to_cum_batch(logits)
    assert len(tables) == 7
    for row, table in zip(logits, tables, strict=True):
        check_table(table)
        assert table == logits_to_cum(row)


def test_batch_rejects_wrong_shapes() -> None:
    with pytest.raises(ValueError):
        logits_to_cum_batch(torch.zeros(256))
    with pytest.raises(ValueError):
        logits_to_cum_batch(torch.zeros(2, 255))
