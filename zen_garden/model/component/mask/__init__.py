"""Masks of the optimization model, grouped by element in subpackages.

This module re-exports the base classes from ``mask.py``. It must not import
the element subpackages, which themselves import the base classes.
"""

from .mask import GenericMask

__all__ = [
    "GenericMask",
]
