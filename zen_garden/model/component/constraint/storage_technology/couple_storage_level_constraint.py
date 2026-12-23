from zen_garden.model.component.constraint.constraint import GenericConstraint
from zen_garden.model.component.expression.storage_technology.storage_level_change_after_self_discharge import (  # noqa: E501
    StorageLevelChangeAfterSelfDischarge,
)
from zen_garden.model.component.expression.storage_technology.storage_net_energy_inflow import (  # noqa: E501
    StorageNetEnergyInflow,
)
from zen_garden.model.component.mask.storage_technology import StorageStateMask
from zen_garden.model.component.set.energy_system import (
    SetNodes,
    SetRepresentativeHoursStorage,
    SetYears,
)
from zen_garden.model.component.set.technology import SetStorageTechnologies
from zen_garden.model.model_view import ModelViewProtocol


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
    def define(m: ModelViewProtocol):
        return m.expr(StorageLevelChangeAfterSelfDischarge) == m.expr(
            StorageNetEnergyInflow
        )
