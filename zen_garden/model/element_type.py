"""Element types: the kinds of elements that components and input data belong to.

The energy system, every carrier and every technology is an element with its own
input folder. The type of an element is given by the set it is a member of, e.g.
``SetCarriers`` or ``SetStorageTechnologies``, or by :data:`ENERGY_SYSTEM`.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Final, Literal, TypeAlias

from zen_garden.model.component.set.set import GenericDomainSet

ENERGY_SYSTEM: Final = "energy_system"
"""Type of the energy system, which is no member of a set."""

Owner: TypeAlias = type[GenericDomainSet] | Literal["energy_system"]
"""An element type. It *owns* the components declared for its elements."""


def lineage(element_type: Owner | None) -> Iterable[Owner]:
    """Yield an element type and all types it is a subset of."""
    while element_type is not None:
        yield element_type
        element_type = getattr(element_type, "subset_of", None)


def type_name(element_type: Owner) -> str:
    """Return the name of an element type, which is also its input folder."""
    return element_type if isinstance(element_type, str) else element_type.name
