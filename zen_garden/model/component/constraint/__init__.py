"""Constraints of the optimization model, grouped by element in subpackages.

This module re-exports the base classes from ``constraint.py``. It must not import
the element subpackages, which themselves import the base classes.
"""

from .constraint import GenericConstraint

__all__ = [
    "GenericConstraint",
]
