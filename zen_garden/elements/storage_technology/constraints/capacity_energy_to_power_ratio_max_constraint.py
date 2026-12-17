import numpy as np

from zen_garden.elements.energy_system.sets import SetNodes, SetYears
from zen_garden.elements.storage_technology.expressions.storage_energy_capacity_addition import (  # noqa: E501
    StorageEnergyCapacityAddition,
)
from zen_garden.elements.storage_technology.expressions.storage_power_capacity_addition import (  # noqa: E501
    StoragePowerCapacityAddition,
)
from zen_garden.elements.storage_technology.parameters.energy_to_power_ratio_max import (  # noqa: E501
    EnergyToPowerRatioMax,
)
from zen_garden.elements.technology.masks import CapacityAdditionAnyTypeMask
from zen_garden.elements.technology.sets import SetStorageTechnologies
from zen_garden.model.component.constraint.constraint import GenericConstraint


class CapacityEnergyToPowerRatioMaxConstraint(GenericConstraint):
    """Enforce the maximum energy-to-power ratio of storage additions."""

    name = "constraint_capacity_energy_to_power_ratio_max"
    indices = (SetStorageTechnologies, SetNodes, SetYears)
    masks = (CapacityAdditionAnyTypeMask,)
    formulation = (
        r"\sym{storage_energy_capacity_addition} \le "
        r"\sym{energy_to_power_ratio_max} \, \sym{storage_power_capacity_addition}"
        r" \quad \text{if } \sym{energy_to_power_ratio_max} < \infty"
    )

    @staticmethod
    def define(m):
        ratio = m.param(EnergyToPowerRatioMax)
        mask = ratio != np.inf
        return m.expr(StorageEnergyCapacityAddition).where(mask) <= (
            ratio * m.expr(StoragePowerCapacityAddition)
        ).where(mask)
