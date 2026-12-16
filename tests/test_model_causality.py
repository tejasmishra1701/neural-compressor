"""The model must not see the future, and must start out knowing nothing."""

import math

import pytest
import torch

from nc.model import ByteTransformer, ModelConfig, loss_nats, nats_to_bits

TINY = ModelConfig(n_layers=2, d_model=64, n_heads=2, context=128, dropout=0.0)


def make_model(cfg: ModelConfig = TINY, seed: int = 0) -> ByteTransformer:
    torch.manual_seed(seed)
    return ByteTransformer(cfg).eval()


def test_output_shape() -> None:
    model = make_model()
    idx = torch.randint(0, 256, (3, 50))
    assert model(idx).shape == (3, 50, 256)


def test_changing_a_future_byte_does_not_change_earlier_outputs() -> None:
    model = make_model()
    torch.manual_seed(1)
    idx = torch.randint(0, 256, (2, 128))
    with torch.no_grad():
        base = model(idx)
        for t in (0, 1, 63, 126):
            changed = idx.clone()
            changed[:, t + 1 :] = (changed[:, t + 1 :] + 1) % 256  # alter everything after t
            out = model(changed)
            # Positions up to and including t saw identical inputs: outputs must match.
            assert torch.allclose(out[:, : t + 1], base[:, : t + 1], atol=1e-6), t
            # And the test must have teeth: later positions do change.
            assert not torch.allclose(out[:, t + 1 :], base[:, t + 1 :], atol=1e-6), t


def test_each_output_depends_on_its_own_input_byte() -> None:
    # Guards against an off-by-one mask that hides the current position too.
    model = make_model()
    idx = torch.zeros((1, 16), dtype=torch.long)
    changed = idx.clone()
    changed[0, 7] = 99
    with torch.no_grad():
        assert not torch.allclose(model(idx)[0, 7], model(changed)[0, 7], atol=1e-6)


def test_step_zero_loss_is_about_eight_bits_per_byte() -> None:
    model = make_model()
    torch.manual_seed(2)
    idx = torch.randint(0, 256, (16, 129))
    with torch.no_grad():
        loss = loss_nats(model(idx[:, :-1]), idx[:, 1:]).item()
    assert loss == pytest.approx(math.log(256), abs=0.05)
    assert nats_to_bits(loss) == pytest.approx(8.0, abs=0.08)


def test_input_and_output_weights_are_tied() -> None:
    model = make_model()
    assert model.head.weight is model.tok_emb.weight


def test_tiny_model_is_about_a_tenth_of_a_million_parameters() -> None:
    assert 80_000 <= make_model().num_parameters() <= 150_000


def test_sequence_longer_than_context_is_rejected() -> None:
    model = make_model()
    with pytest.raises(ValueError):
        model(torch.zeros((1, 129), dtype=torch.long))


def test_width_must_divide_by_heads() -> None:
    with pytest.raises(ValueError):
        ModelConfig(d_model=64, n_heads=3)
