from pathlib import Path

import pytest

from helpers import synthetic_text
from nc.codec import Codec, load_model
from nc.model import ModelConfig
from nc.train import TrainConfig, train


@pytest.fixture(scope="session")
def trained_model_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A very small model trained for a few seconds on synthetic text (seed 0).

    Tests compress text from other seeds, which the model has not seen, so sizes
    here reflect real prediction, not memorisation.
    """
    root = tmp_path_factory.mktemp("codec-model")
    data = root / "train.txt"
    data.write_bytes(synthetic_text(20_000, seed=0))
    cfg = TrainConfig(
        name="fixture",
        data_path=str(data),
        val_fraction=0.05,
        test_fraction=0.0,
        model=ModelConfig(n_layers=2, d_model=32, n_heads=2, context=32),
        batch_size=32,
        max_steps=400,
        lr=3e-3,
        eval_interval=400,
        eval_batches=4,
        device="cpu",
        threads=1,
        out_dir=str(root / "runs"),
    )
    result = train(cfg, quiet=True)
    assert result.final_path is not None
    return result.final_path


@pytest.fixture(scope="session")
def codec(trained_model_path: Path) -> Codec:
    # Small chunks and batches so short test inputs exercise every code path.
    return Codec(load_model(trained_model_path), chunk_size=100, batch_size=4)
