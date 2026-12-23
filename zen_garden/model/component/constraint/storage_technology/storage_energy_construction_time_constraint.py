from zen_garden.model.component.algebra import align_to, combine
from zen_garden.model.component.constraint.constraint import GenericConstraint
from zen_garden.model.component.expression.storage_technology.capacity_additions_from_new_investments_energy import (  # noqa: E501
    CapacityAdditionsFromNewInvestmentsEnergy,
)
from zen_garden.model.component.expression.storage_technology.capacity_additions_from_pre_horizon_investments_energy import (  # noqa: E501
    CapacityAdditionsFromPreHorizonInvestmentsEnergy,
)
from zen_garden.model.component.mask.storage_technology import (
    EnergyCapacityAdditionEligibleMask,
)
from zen_garden.model.component.set.energy_system import SetNodes, SetYears
from zen_garden.model.component.set.technology import SetStorageTechnologies
from zen_garden.model.component.variable.storage_technology.capacity_addition_energy import (  # noqa: E501
    CapacityAdditionEnergy,
)
from zen_garden.model.model_view import ModelViewProtocol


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
    def define(m: ModelViewProtocol):
        lhs = combine(
            m.var(CapacityAdditionEnergy),
            -m.expr(CapacityAdditionsFromNewInvestmentsEnergy),
        )
        rhs = align_to(
            m.expr(CapacityAdditionsFromPreHorizonInvestmentsEnergy), lhs, fill=0.0
        )
        return lhs == rhs
