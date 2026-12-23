"""Sets of the optimization model, grouped by element in subpackages.

This module re-exports the base classes from ``set.py``. It must not import
the element subpackages, which themselves import the base classes.
"""

from .set import (
    GenericDomainSet,
    GenericRelationSet,
    SetDeclaration,
)

__all__ = [
    "GenericDomainSet",
    "GenericRelationSet",
    "SetDeclaration",
]
