from zen_garden.model.component.mask.storage_technology import StorageOperationMask
from zen_garden.model.component.set.energy_system import (
    SetNodes,
    SetRepresentativeHours,
    SetYears,
)
from zen_garden.model.component.set.technology import SetStorageTechnologies
from zen_garden.model.component.variable.variable import GenericVariable


class FlowStorageSpillage(GenericVariable):
    """Variable for storage spillage."""

    name = "flow_storage_spillage"
    symbol = r"F^{\mathrm{spill}}"
    indices = (
        SetStorageTechnologies,
        SetNodes,
        SetYears,
        SetRepresentativeHours,
    )
    doc = "Energy spillage for storage technology."
    unit_category = {"energy_quantity": 1, "time": -1}
    lower = 0.0
    masks = (StorageOperationMask,)
    mask_default_value = 0.0
