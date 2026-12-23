"""Variables of the optimization model, grouped by element in subpackages.

This module re-exports the base classes from ``variable.py``. It must not import
the element subpackages, which themselves import the base classes.
"""

from .variable import (
    Bound,
    GenericVariable,
    VariableBounds,
    VariableType,
)

__all__ = [
    "Bound",
    "GenericVariable",
    "VariableBounds",
    "VariableType",
]
