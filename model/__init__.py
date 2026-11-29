# SPDX-License-Identifier: Apache-2.0
"""Thin re-export package pointing to canonical implementations in ``fpgatrain``.

All numerical, fixed-point, and training implementations live exclusively in
``src/fpgatrain/`` (see docs/DECISIONS.md D-005).
"""

from fpgatrain import __version__

__all__ = ["__version__"]
