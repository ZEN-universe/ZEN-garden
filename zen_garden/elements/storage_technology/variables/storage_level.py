from zen_garden.elements.energy_system.sets import (
    SetNodes,
    SetRepresentativeHoursStorage,
    SetYears,
)
from zen_garden.elements.storage_technology.masks import StorageStateMask
from zen_garden.elements.technology.sets import SetStorageTechnologies
from zen_garden.model.component.variable.variable import GenericVariable


class StorageLevel(GenericVariable):
    """Variable for storage level."""

    name = "storage_level"
    symbol = r"S^{\mathrm{level}}"
    indices = (
        SetStorageTechnologies,
        SetNodes,
        SetYears,
        SetRepresentativeHoursStorage,
    )
    doc = "Storage level of storage technology on node in each storage time step."
    unit_category = {"energy_quantity": 1}
    lower = 0.0
    masks = (StorageStateMask,)
    mask_default_value = 0.0
