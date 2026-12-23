"""Expressions of the optimization model, grouped by element in subpackages.

This module re-exports the base classes from ``expression.py``. It must not import
the element subpackages, which themselves import the base classes.
"""

from .expression import GenericExpression

__all__ = [
    "GenericExpression",
]
