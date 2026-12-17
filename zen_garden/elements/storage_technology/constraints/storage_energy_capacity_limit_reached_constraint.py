import numpy as np

from zen_garden.elements.energy_system.sets import SetNodes, SetYears
from zen_garden.elements.storage_technology.expressions.existing_capacity_is_below_limit_energy import (  # noqa: E501
    ExistingCapacityIsBelowLimitEnergy,
)
from zen_garden.elements.storage_technology.masks import (
    EnergyCapacityAdditionEligibleMask,
)
from zen_garden.elements.storage_technology.parameters.capacity_limit_energy import (
    CapacityLimitEnergy,
)
from zen_garden.elements.storage_technology.variables.capacity_addition_energy import (
    CapacityAdditionEnergy,
)
from zen_garden.elements.technology.sets import SetStorageTechnologies
from zen_garden.model.component.constraint.constraint import GenericConstraint


class StorageEnergyCapacityLimitReachedConstraint(GenericConstraint):
    """Prevent energy additions where existing capacity reaches the limit."""

    name = "constraint_storage_energy_capacity_limit_reached"
    indices = (SetStorageTechnologies, SetNodes, SetYears)
    masks = (EnergyCapacityAdditionEligibleMask,)
    formulation = (
        r"\sym{capacity_addition_energy} = 0 \quad "
        r"\text{if } \sym{existing_capacity_is_below_limit_energy} \text{ does not "
        r"hold and } \sym{capacity_limit_energy} < \infty"
        r"\text{, or everywhere if investment is not allowed}"
    )

    @staticmethod
    def define(m):
        additions = m.var(CapacityAdditionEnergy)
        limit = m.param(CapacityLimitEnergy)
        below_limit = m.expr(ExistingCapacityIsBelowLimitEnergy)
        if not m.config.system.allow_investment:
            return additions == 0
        selected = (limit != np.inf) & ~below_limit
        return additions.where(selected) == 0
