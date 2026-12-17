"""The exported ONNX graphs must compute what the PyTorch model computes."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from typer.testing import CliRunner

from nc.cli import app
from nc.codec import model_hash
from nc.export import (
    OnnxStepper,
    StepModule,
    export_full,
    export_step,
    web_cost,
    write_web_model,
)
from nc.model import ByteTransformer, ModelConfig
from nc.stepper import Stepper, window_starts

CONTEXT = 16


def make_model(seed: int = 0) -> ByteTransformer:
    torch.manual_seed(seed)
    return ByteTransformer(ModelConfig(n_layers=3, d_model=48, n_heads=4, context=CONTEXT)).eval()


@pytest.fixture(scope="module")
def model() -> ByteTransformer:
    return make_model()


@pytest.fixture(scope="module")
def web_dir(model: ByteTransformer, tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("web-model")
    write_web_model(model, out)
    return out


def test_step_module_matches_the_stepper(model: ByteTransformer) -> None:
    # Before ONNX enters the picture: the fixed-shape step written for export
    # is the same computation as Stepper.feed.
    cfg = model.cfg
    step = StepModule(model).eval()
    stepper = Stepper(model, batch=1)
    shape = (cfg.n_layers, cfg.n_heads, cfg.context, cfg.d_model // cfg.n_heads)
    # Junk in the unused slots: the mask must hide whatever is stored past `pos`.
    torch.manual_seed(5)
    keys, values = torch.randn(shape), torch.randn(shape)
    tokens = torch.randint(0, 256, (CONTEXT,))
    with torch.inference_mode():
        for n in range(CONTEXT):
            logits, k, v = step(tokens[n : n + 1], torch.tensor([n]), keys, values)
            keys[:, :, n], values[:, :, n] = k, v
            expected = stepper.feed(tokens[n : n + 1])[0]
            assert torch.allclose(logits, expected, atol=1e-5), n


def test_exported_step_matches_full_forward_across_window_refills(
    model: ByteTransformer, web_dir: Path
) -> None:
    length = CONTEXT * 3 + 5
    torch.manual_seed(6)
    data = torch.randint(0, 256, (length,))
    stepper = OnnxStepper(web_dir)
    got = [stepper.feed(int(b)) for b in data]
    starts = window_starts(length, CONTEXT)
    assert max(starts) > 0  # the test really crosses a refill
    with torch.inference_mode():
        for j in range(length):
            expected = model(data[None, starts[j] : j + 1])[0, -1].numpy()
            assert np.allclose(got[j], expected, atol=1e-4), j


def test_exported_step_is_bit_identical_when_repeated(web_dir: Path) -> None:
    # What the browser relies on: encoding and decoding feed the same bytes to
    # the same session and must get the very same logits.
    data = list(range(40, 40 + CONTEXT * 2 + 3))
    one, two = OnnxStepper(web_dir), OnnxStepper(web_dir)
    for b in data:
        logits = one.feed(b)
        assert logits.shape == (256,)
        assert np.array_equal(logits, two.feed(b))


def test_exported_full_graph_matches_the_model(model: ByteTransformer, tmp_path: Path) -> None:
    import onnxruntime as ort

    path = export_full(model, tmp_path / "full.onnx")
    torch.manual_seed(7)
    tokens = torch.randint(0, 256, (1, CONTEXT))
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    (got,) = session.run(None, {"tokens": tokens.numpy()})
    with torch.inference_mode():
        expected = model(tokens).numpy()
    assert np.allclose(got, expected, atol=1e-4)


def test_web_model_folder_describes_the_model(model: ByteTransformer, web_dir: Path) -> None:
    meta = json.loads((web_dir / "model.json").read_text(encoding="utf-8"))
    assert meta == {
        "format": 1,
        "n_layers": 3,
        "n_heads": 4,
        "d_model": 48,
        "head_dim": 12,
        "context": CONTEXT,
        "keep": CONTEXT // 2,
        "parameters": model.num_parameters(),
        "hash": model_hash(model).hex(),
        "onnx_bytes": (web_dir / "model.onnx").stat().st_size,
        "trained": True,
    }
    # One self-contained file: the browser fetches model.onnx and nothing else.
    assert sorted(p.name for p in web_dir.iterdir()) == ["model.json", "model.onnx"]


def test_export_step_refuses_a_context_too_small_to_refill(tmp_path: Path) -> None:
    tiny = ByteTransformer(ModelConfig(n_layers=1, d_model=8, n_heads=1, context=1)).eval()
    with pytest.raises(ValueError, match="context"):
        export_step(tiny, tmp_path / "step.onnx")


def test_cli_export(tmp_path: Path) -> None:
    ckpt = tmp_path / "final.pt"
    m = make_model(seed=3)
    torch.save({"model": m.state_dict(), "model_config": vars(m.cfg)}, ckpt)
    out = tmp_path / "web"
    result = CliRunner().invoke(app, ["export", str(ckpt), str(out)])
    assert result.exit_code == 0, result.output
    assert (out / "model.onnx").exists() and (out / "model.json").exists()
    assert not (out / "full.onnx").exists()


def test_cli_export_of_a_config_writes_an_untrained_model_for_timing(tmp_path: Path) -> None:
    config = tmp_path / "shape.yaml"
    config.write_text(
        "name: shape\nmodel:\n  n_layers: 1\n  d_model: 16\n  n_heads: 2\n  context: 8\n",
        encoding="utf-8",
    )
    out = tmp_path / "probe"
    result = CliRunner().invoke(app, ["export", str(config), str(out), "--full"])
    assert result.exit_code == 0, result.output
    assert "untrained" in result.output
    assert (out / "model.onnx").exists() and (out / "full.onnx").exists()
    assert json.loads((out / "model.json").read_text(encoding="utf-8"))["trained"] is False


@pytest.mark.parametrize("keep", [0, 3, CONTEXT - 1])
def test_keep_sets_how_much_history_survives_a_refill(
    model: ByteTransformer, web_dir: Path, keep: int
) -> None:
    length = CONTEXT * 2 + 4
    torch.manual_seed(8)
    data = torch.randint(0, 256, (length,))
    stepper = OnnxStepper(web_dir, keep=keep)
    start, n = 0, 0
    with torch.inference_mode():
        for j in range(length):
            if n == CONTEXT:  # the policy, written out
                start, n = j - keep, keep
            n += 1
            expected = model(data[None, start : j + 1])[0, -1].numpy()
            assert np.allclose(stepper.feed(int(data[j])), expected, atol=1e-4), j


def test_keep_is_checked_and_written(model: ByteTransformer, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="keep"):
        write_web_model(model, tmp_path / "bad", keep=CONTEXT)
    write_web_model(model, tmp_path / "ok", keep=4)
    assert json.loads((tmp_path / "ok" / "model.json").read_text(encoding="utf-8"))["keep"] == 4
    assert OnnxStepper(tmp_path / "ok").keep == 4


def test_web_cost_payload_is_close_to_the_sum_of_byte_costs(web_dir: Path) -> None:
    data = bytes(range(60, 60 + CONTEXT * 2 + 5))
    size, bits = web_cost(web_dir, data)
    assert len(bits) == len(data)
    assert abs(size - sum(bits) / 8) <= 2
    # An untrained model knows nothing: about 8 bits a byte.
    assert 7.5 < sum(bits) / len(data) < 8.5


def test_cli_web_cost_compares_keep_values(web_dir: Path, tmp_path: Path) -> None:
    text = tmp_path / "t.txt"
    text.write_bytes(bytes(range(40, 100)))
    result = CliRunner().invoke(app, ["web-cost", str(web_dir), str(text), "--keep", "8,2"])
    assert result.exit_code == 0, result.output
    assert "keep 8: 60 ->" in result.output and "keep 2: 60 ->" in result.output
