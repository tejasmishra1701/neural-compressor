"""Command-line entry point. Commands are added as each phase lands."""

import typer

from nc import __version__

app = typer.Typer(
    name="nc",
    help="Compress text with a small transformer language model and an arithmetic coder.",
    no_args_is_help=True,
    add_completion=False,
)


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"nc {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: bool = typer.Option(
        False,
        "--version",
        callback=_version_callback,
        is_eager=True,
        help="Show the version and exit.",
    ),
) -> None:
    """Compress text with a small transformer language model and an arithmetic coder."""
