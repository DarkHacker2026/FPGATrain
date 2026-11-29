# SPDX-License-Identifier: Apache-2.0
"""FPGATrain CLI entry point (Phase 0 skeleton)."""

from __future__ import annotations

import typer

from fpgatrain._version import __version__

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


@app.command()
def status() -> None:
    """Print the current toolkit implementation phase."""
    typer.echo(f"fpgatrain {__version__} (Phase 0 foundation)")


def main() -> None:
    """Console script entry point."""
    app()


if __name__ == "__main__":
    main()
