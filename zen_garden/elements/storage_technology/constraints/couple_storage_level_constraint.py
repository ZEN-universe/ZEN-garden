from zen_garden.elements.energy_system.sets import (
    SetNodes,
    SetRepresentativeHoursStorage,
    SetYears,
)
from zen_garden.elements.storage_technology.expressions.storage_level_change_after_self_discharge import (  # noqa: E501
    StorageLevelChangeAfterSelfDischarge,
)
from zen_garden.elements.storage_technology.expressions.storage_net_energy_inflow import (  # noqa: E501
    StorageNetEnergyInflow,
)
from zen_garden.elements.storage_technology.masks import StorageStateMask
from zen_garden.elements.technology.sets import SetStorageTechnologies
from zen_garden.model.component.constraint.constraint import GenericConstraint


class CoupleStorageLevelConstraint(GenericConstraint):
    """Couple subsequent storage levels through the net energy inflow."""

    name = "constraint_couple_storage_level"
    indices = (
        SetStorageTechnologies,
        SetNodes,
        SetYears,
        SetRepresentativeHoursStorage,
    )
    masks = (StorageStateMask,)
    formulation = (
        r"\sym{storage_level_change_after_self_discharge} = "
        r"\sym{storage_net_energy_inflow}"
    )

    @staticmethod
    def define(m):
        return m.expr(StorageLevelChangeAfterSelfDischarge) == m.expr(
            StorageNetEnergyInflow
        )
