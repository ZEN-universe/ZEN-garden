from zen_garden.elements.energy_system.sets import SetNodes, SetYears
from zen_garden.elements.storage_technology.expressions.capacity_additions_from_new_investments_energy import (  # noqa: E501
    CapacityAdditionsFromNewInvestmentsEnergy,
)
from zen_garden.elements.storage_technology.expressions.capacity_additions_from_pre_horizon_investments_energy import (  # noqa: E501
    CapacityAdditionsFromPreHorizonInvestmentsEnergy,
)
from zen_garden.elements.storage_technology.masks import (
    EnergyCapacityAdditionEligibleMask,
)
from zen_garden.elements.storage_technology.variables.capacity_addition_energy import (
    CapacityAdditionEnergy,
)
from zen_garden.elements.technology.sets import SetStorageTechnologies
from zen_garden.model.algebra import align_to, combine
from zen_garden.model.component.constraint.constraint import GenericConstraint


class StorageEnergyConstructionTimeConstraint(GenericConstraint):
    """Link storage energy additions to investments using construction time."""

    name = "constraint_storage_energy_construction_time"
    indices = (SetStorageTechnologies, SetNodes, SetYears)
    masks = (EnergyCapacityAdditionEligibleMask,)
    formulation = (
        r"\sym{capacity_addition_energy} = "
        r"\sym{capacity_additions_from_new_investments_energy} + "
        r"\sym{capacity_additions_from_pre_horizon_investments_energy}"
    )

    @staticmethod
    def define(m):
        lhs = combine(
            m.var(CapacityAdditionEnergy),
            -m.expr(CapacityAdditionsFromNewInvestmentsEnergy),
        )
        rhs = align_to(
            m.expr(CapacityAdditionsFromPreHorizonInvestmentsEnergy), lhs, fill=0.0
        )
        return lhs == rhs
