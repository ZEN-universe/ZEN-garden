from zen_garden.elements.energy_system.sets import (
    SetNodes,
    SetRepresentativeHoursStorage,
    SetYears,
)
from zen_garden.elements.storage_technology.masks import StorageStateMask
from zen_garden.elements.storage_technology.variables.capacity_energy import (
    CapacityEnergy,
)
from zen_garden.elements.storage_technology.variables.storage_level import StorageLevel
from zen_garden.elements.technology.sets import SetStorageTechnologies
from zen_garden.model.component.constraint.constraint import GenericConstraint


class StorageLevelMaxConstraint(GenericConstraint):
    """Limit the storage level to the installed energy capacity."""

    name = "constraint_storage_level_max"
    indices = (
        SetStorageTechnologies,
        SetNodes,
        SetYears,
        SetRepresentativeHoursStorage,
    )
    masks = (StorageStateMask,)
    formulation = r"\sym{storage_level} \le \sym{capacity_energy}"

    @staticmethod
    def define(m):
        return m.var(StorageLevel) <= m.var(CapacityEnergy)
