from zen_garden.elements.storage_technology.masks import StorageStateMask
from zen_garden.elements.storage_technology.variables.capacity_energy import (
    CapacityEnergy,
)
from zen_garden.elements.storage_technology.variables.storage_level import StorageLevel
from zen_garden.model.component_types.constraint import GenericConstraint


class StorageLevelMaxConstraint(GenericConstraint):
    """Limit the storage level to the installed energy capacity."""

    name = "constraint_storage_level_max"
    indices = (
        "set_storage_technologies",
        "set_nodes",
        "set_years",
        "set_representative_hours_storage",
    )
    masks = (StorageStateMask,)
    formulation = r"\sym{storage_level} \le \sym{capacity_energy}"

    @staticmethod
    def define(m):
        return m.var(StorageLevel) <= m.var(CapacityEnergy)
