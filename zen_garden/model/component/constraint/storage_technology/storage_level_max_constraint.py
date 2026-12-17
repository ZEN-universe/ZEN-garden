from zen_garden.model.component.constraint.constraint import GenericConstraint
from zen_garden.model.component.mask.storage_technology import StorageStateMask
from zen_garden.model.component.set.energy_system import (
    SetNodes,
    SetRepresentativeHoursStorage,
    SetYears,
)
from zen_garden.model.component.set.technology import SetStorageTechnologies
from zen_garden.model.component.variable.storage_technology.capacity_energy import (
    CapacityEnergy,
)
from zen_garden.model.component.variable.storage_technology.storage_level import (
    StorageLevel,
)
from zen_garden.model.model_view import ModelViewProtocol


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
    def define(m: ModelViewProtocol):
        return m.var(StorageLevel) <= m.var(CapacityEnergy)
