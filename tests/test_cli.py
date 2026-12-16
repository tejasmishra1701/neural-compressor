from typer.testing import CliRunner

from nc import __version__
from nc.cli import app

runner = CliRunner()


def test_help_exits_cleanly() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "Usage" in result.output


def test_version_prints_package_version() -> None:
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert __version__ in result.output


def test_order0_reports_round_trip(tmp_path) -> None:
    path = tmp_path / "sample.txt"
    path.write_bytes("hello hello नमस्ते hello\n".encode() * 50)
    result = runner.invoke(app, ["order0", str(path)])
    assert result.exit_code == 0
    assert "round trip      ok" in result.output
