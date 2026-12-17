import csv
import math
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from nc.model import ByteTransformer, ModelConfig
from nc.train import TrainConfig, load_config, lr_at, param_groups, time_steps, train

TEXT = (
    "A language model is a probability model over the next symbol. "
    "भाषा मॉडल अगले अक्षर की संभावना बताता है। "
    "Matlab jo predict ho sakta hai, woh compress ho sakta hai.\n"
).encode()


def small_config(tmp_path: Path, **overrides) -> TrainConfig:
    data = tmp_path / "data.txt"
    if not data.exists():
        data.write_bytes(TEXT)
    cfg = TrainConfig(
        name="t",
        data_path=str(data),
        val_fraction=0.0,
        test_fraction=0.0,
        model=ModelConfig(n_layers=2, d_model=32, n_heads=2, context=32),
        batch_size=16,
        max_steps=40,
        lr=3e-3,
        eval_interval=20,
        eval_batches=4,
        checkpoint_interval=1000,
        device="cpu",
        threads=1,
        out_dir=str(tmp_path / "runs"),
    )
    return replace(cfg, **overrides)


def test_lr_schedule_warms_up_then_decays_to_a_tenth() -> None:
    cfg = TrainConfig(max_steps=1000, lr=1e-3, warmup_fraction=0.02, min_lr_ratio=0.1)
    assert 0 < lr_at(0, cfg) < lr_at(10, cfg) < lr_at(19, cfg)
    assert lr_at(19, cfg) == pytest.approx(1e-3)
    after = [lr_at(s, cfg) for s in range(20, 1001)]
    assert all(a >= b for a, b in zip(after, after[1:], strict=False))
    assert lr_at(1000, cfg) == pytest.approx(1e-4)


def test_weight_decay_skips_biases_norms_and_embeddings() -> None:
    model = ByteTransformer(ModelConfig())
    decay, no_decay = param_groups(model, 0.1)
    assert decay["weight_decay"] == 0.1 and no_decay["weight_decay"] == 0.0
    names = {id(p): n for n, p in model.named_parameters()}
    decayed = {names[id(p)] for p in decay["params"]}
    skipped = {names[id(p)] for p in no_decay["params"]}
    assert "tok_emb.weight" in skipped and "pos_emb.weight" in skipped
    assert all(".bias" not in n and "norm" not in n for n in decayed)
    assert "blocks.0.attn.qkv.weight" in decayed and "blocks.0.mlp.fc.weight" in decayed
    assert len(decayed) + len(skipped) == len(names)


def test_load_config_reads_yaml_including_bare_exponent_floats(tmp_path) -> None:
    path = tmp_path / "c.yaml"
    path.write_text(
        "name: x\ndata_path: d.txt\nlr: 1e-3\nmax_steps: 7\nmodel:\n  n_layers: 3\n  d_model: 48\n"
    )
    cfg = load_config(path)
    assert cfg.lr == 1e-3 and isinstance(cfg.lr, float)
    assert cfg.max_steps == 7
    assert cfg.model.n_layers == 3 and cfg.model.d_model == 48 and cfg.model.n_heads == 2


def test_load_config_rejects_unknown_keys(tmp_path) -> None:
    path = tmp_path / "c.yaml"
    path.write_text("learning_rate: 0.1\n")
    with pytest.raises(TypeError):
        load_config(path)


def test_first_loss_is_about_ln_256_and_training_overfits_a_small_file(tmp_path) -> None:
    cfg = small_config(tmp_path, max_steps=600, eval_interval=600)
    result = train(cfg, quiet=True)
    assert result.finished and result.step == 600
    assert result.losses[0] == pytest.approx(math.log(256), abs=0.1)
    # The file is ~230 bytes and the model has far more capacity: it should memorise it.
    # It cannot reach exactly 0: the first few bytes of a crop have too little context
    # to tell where in the file they are (measured floor is about 0.1 bits per byte).
    assert result.val_bpb is not None and result.val_bpb < 0.4
    assert result.final_path is not None and result.final_path.exists()


def test_resume_continues_exactly_where_a_stopped_run_left_off(tmp_path) -> None:
    straight = train(small_config(tmp_path, name="straight"), quiet=True)

    cfg = small_config(tmp_path, name="stopped")
    first = train(cfg, stop_after_steps=15, quiet=True)
    assert first.step == 15 and not first.finished and first.final_path is None
    second = train(cfg, resume=True, quiet=True)
    assert second.step == 40 and second.finished

    # Same batches, same weights, same optimizer state: the loss curve is the same curve.
    assert first.losses + second.losses == pytest.approx(straight.losses, rel=1e-5)
    assert second.val_bpb == pytest.approx(straight.val_bpb, rel=1e-5)
    assert second.val_bpb_ema == pytest.approx(straight.val_bpb_ema, rel=1e-5)

    with (cfg.run_dir / "log.csv").open(newline="") as f:
        steps = [int(r["step"]) for r in csv.DictReader(f)]
    assert steps == [20, 40]


def test_resume_false_starts_again_from_step_zero(tmp_path) -> None:
    cfg = small_config(tmp_path)
    train(cfg, stop_after_steps=5, quiet=True)
    again = train(cfg, resume=False, stop_after_steps=5, quiet=True)
    assert again.step == 5
    assert again.losses[0] == pytest.approx(math.log(256), abs=0.1)


def test_resume_refuses_a_checkpoint_from_a_different_model(tmp_path) -> None:
    cfg = small_config(tmp_path)
    train(cfg, stop_after_steps=3, quiet=True)
    other = replace(cfg, model=ModelConfig(n_layers=1, d_model=32, n_heads=2, context=32))
    with pytest.raises(ValueError, match="different model config"):
        train(other, quiet=True)


def test_time_limit_stops_with_a_checkpoint(tmp_path) -> None:
    cfg = small_config(tmp_path)
    result = train(cfg, max_minutes=0.0, quiet=True)
    assert result.step == 1 and not result.finished
    ckpt = torch.load(result.checkpoint_path, weights_only=True)
    assert ckpt["step"] == 1


def test_config_can_inherit_from_a_base_file(tmp_path) -> None:
    (tmp_path / "base.yaml").write_text(
        "name: base\nlr: 1e-3\nmax_steps: 100\n"
        "model:\n  n_layers: 6\n  d_model: 256\n  n_heads: 4\n"
    )
    sub = tmp_path / "sweep"
    sub.mkdir()
    (sub / "child.yaml").write_text(
        "base: ../base.yaml\nname: child\nlr: 3e-3\nmodel:\n  n_layers: 2\n"
    )
    cfg = load_config(sub / "child.yaml")
    assert (cfg.name, cfg.lr, cfg.max_steps) == ("child", 3e-3, 100)
    # Model keys merge one by one: the child changes depth and keeps the base width.
    assert (cfg.model.n_layers, cfg.model.d_model, cfg.model.n_heads) == (2, 256, 4)


def test_shipped_configs_load_and_match_the_guide() -> None:
    root = Path(__file__).parent.parent / "configs"
    small = load_config(root / "small-en.yaml")
    assert (small.model.n_layers, small.model.d_model, small.model.n_heads) == (6, 256, 4)
    assert small.model.context == 512
    assert (small.val_fraction, small.test_fraction) == (0.05, 0.05)
    rates = sorted(load_config(p).lr for p in (root / "sweep").glob("*.yaml"))
    assert rates == [3e-4, 1e-3, 3e-3]
    for path in (root / "sweep").glob("*.yaml"):
        cfg = load_config(path)
        assert cfg.model == small.model and cfg.data_path == small.data_path
        assert cfg.name != small.name  # a sweep must never overwrite the real run
    assert load_config(root / "tiny-debug.yaml").amp is False


def test_time_steps_measures_a_rate_and_leaves_nothing_behind(tmp_path) -> None:
    cfg = small_config(tmp_path)
    rate = time_steps(cfg, steps=10)
    assert rate > 0
    assert not cfg.run_dir.exists()


def test_several_pre_split_files_are_joined_for_training(tmp_path: Path) -> None:
    from nc.train import load_train_val

    a, b, v = tmp_path / "a.txt", tmp_path / "b.txt", tmp_path / "v.txt"
    a.write_bytes(b"A" * 300)
    b.write_bytes(b"B" * 100)
    v.write_bytes(b"V" * 80)
    cfg = TrainConfig(train_paths=[str(a), str(b)], val_paths=[str(v)])
    cfg.model.context = 16
    train_data, val_data = load_train_val(cfg)
    assert bytes(train_data.tolist()) == b"A" * 300 + b"B" * 100
    assert bytes(val_data.tolist()) == b"V" * 80
    # No validation files: evaluation falls back to the training bytes.
    alone = TrainConfig(train_paths=[str(a)])
    alone.model.context = 16
    train_data, val_data = load_train_val(alone)
    assert val_data is train_data


def test_small_multi_differs_from_small_en_only_in_its_data() -> None:
    root = Path(__file__).parent.parent / "configs"
    small, multi = load_config(root / "small-en.yaml"), load_config(root / "small-multi.yaml")
    assert multi.name == "small-multi"
    data_keys = {"name", "train_paths", "val_paths"}
    for key, value in vars(small).items():
        if key not in data_keys:
            assert getattr(multi, key) == value, key
    listed = multi.train_paths + multi.val_paths
    assert len(multi.train_paths) == len(multi.val_paths) == 3
    assert not any("test" in path for path in listed)  # test files are never trained on


def test_web_multi_is_small_multi_with_a_smaller_network() -> None:
    from nc.model import ByteTransformer

    root = Path(__file__).parent.parent / "configs"
    multi, web = load_config(root / "small-multi.yaml"), load_config(root / "web-multi.yaml")
    assert web.name == "web-multi"
    for key, value in vars(multi).items():
        if key not in {"name", "model"}:
            assert getattr(web, key) == value, key
    assert (web.model.n_layers, web.model.d_model) == (4, 192)
    assert (web.model.n_heads, web.model.context) == (multi.model.n_heads, multi.model.context)
    assert ByteTransformer(web.model).num_parameters() == 1_927_296
