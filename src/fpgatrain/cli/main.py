# SPDX-License-Identifier: Apache-2.0
"""FPGATrain CLI entry point."""

from __future__ import annotations

import typer

from fpgatrain._version import __version__
from fpgatrain.cli.train import run_train_command

app = typer.Typer(
    name="fpgatrain",
    help="Bit-exact, parameterizable low-precision neural-network training on FPGAs.",
    no_args_is_help=True,
)


@app.callback()
def root_callback() -> None:
    """FPGATrain command-line interface."""


@app.command()
def version() -> None:
    """Print the installed fpgatrain version."""
    typer.echo(f"fpgatrain {__version__}")


app.command(name="train")(run_train_command)


def main() -> None:
    """Console script entry point."""
    app()


if __name__ == "__main__":
    main()
