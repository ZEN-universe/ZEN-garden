import numpy as np

from zen_garden.model.component.constraint.constraint import GenericConstraint
from zen_garden.model.component.expression.storage_technology.existing_capacity_is_below_limit_energy import (  # noqa: E501
    ExistingCapacityIsBelowLimitEnergy,
)
from zen_garden.model.component.mask.storage_technology import (
    EnergyCapacityAvailableMask,
)
from zen_garden.model.component.parameter.storage_technology.capacity_limit_energy import (  # noqa: E501
    CapacityLimitEnergy,
)
from zen_garden.model.component.set.energy_system import SetNodes, SetYears
from zen_garden.model.component.set.technology import SetStorageTechnologies
from zen_garden.model.component.variable.storage_technology.capacity_energy import (
    CapacityEnergy,
)
from zen_garden.model.model_view import ModelViewProtocol


class StorageEnergyCapacityLimitNotReachedConstraint(GenericConstraint):
    """Limit storage energy capacity where existing capacity leaves headroom."""

    name = "constraint_storage_energy_capacity_limit_not_reached"
    indices = (SetStorageTechnologies, SetNodes, SetYears)
    masks = (EnergyCapacityAvailableMask,)
    formulation = (
        r"\sym{capacity_energy} \le \sym{capacity_limit_energy} \quad "
        r"\text{if } \sym{existing_capacity_is_below_limit_energy} \text{ holds and } "
        r"\sym{capacity_limit_energy} < \infty"
    )

    @staticmethod
    def define(m: ModelViewProtocol):
        limit = m.param(CapacityLimitEnergy)
        selected = (limit != np.inf) & m.expr(ExistingCapacityIsBelowLimitEnergy)
        return m.var(CapacityEnergy).where(selected) <= limit.where(selected, 0.0)
