"""Element types of the model and the base class :class:`Element`.

The element classes import their component lists from
``zen_garden.model.component``. They are loaded on first access so that
importing the base class (``zen_garden.model.element.element``) does not load
every model component.
"""

from importlib import import_module
from typing import TYPE_CHECKING, Any

from zen_garden.model.element.element import Element

if TYPE_CHECKING:
    from zen_garden.model.element.carrier import Carrier
    from zen_garden.model.element.conversion_technology import ConversionTechnology
    from zen_garden.model.element.energy_system import EnergySystem
    from zen_garden.model.element.retrofitting_technology import (
        RetrofittingTechnology,
    )
    from zen_garden.model.element.storage_technology import StorageTechnology
    from zen_garden.model.element.technology import Technology
    from zen_garden.model.element.transport_technology import TransportTechnology

    ELEMENT_TYPE_CLASSES: dict[str, type[Element]]

_ELEMENT_MODULES = {
    "Carrier": "carrier",
    "ConversionTechnology": "conversion_technology",
    "EnergySystem": "energy_system",
    "RetrofittingTechnology": "retrofitting_technology",
    "StorageTechnology": "storage_technology",
    "Technology": "technology",
    "TransportTechnology": "transport_technology",
}

# The order matters because technologies populate ModelSchema.set_carriers,
# which is read before carrier elements are registered.
_ELEMENT_TYPE_ORDER = (
    "Technology",
    "ConversionTechnology",
    "RetrofittingTechnology",
    "StorageTechnology",
    "TransportTechnology",
    "Carrier",
)


def __getattr__(name: str) -> Any:
    if name in _ELEMENT_MODULES:
        module = import_module(f"{__name__}.{_ELEMENT_MODULES[name]}")
        value = getattr(module, name)
    elif name == "ELEMENT_TYPE_CLASSES":
        value = {
            element_type: __getattr__(element_type)
            for element_type in _ELEMENT_TYPE_ORDER
        }
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = value
    return value


__all__ = [
    "Carrier",
    "ConversionTechnology",
    "ELEMENT_TYPE_CLASSES",
    "Element",
    "EnergySystem",
    "RetrofittingTechnology",
    "StorageTechnology",
    "Technology",
    "TransportTechnology",
]
