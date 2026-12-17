from zen_garden.elements.energy_system.sets import SetNodes, SetYears
from zen_garden.elements.storage_technology.masks import EnergyCapacityAvailableMask
from zen_garden.elements.storage_technology.variables.capacity_addition_energy import (
    CapacityAdditionEnergy,
)
from zen_garden.elements.storage_technology.variables.capacity_energy import (
    CapacityEnergy,
)
from zen_garden.elements.technology.sets import SetStorageTechnologies
from zen_garden.model.component.expression.expression import GenericExpression


class CapacityPreviousEnergy(GenericExpression):
    """Storage energy capacity before current-year additions."""

    name = "capacity_previous_energy"
    symbol = r"E^{\mathrm{prev}}"
    unit_category = {"energy_quantity": 1}
    indices = (SetStorageTechnologies, SetNodes, SetYears)
    masks = (EnergyCapacityAvailableMask,)
    mask_default_value = 0.0
    formulation = r"\sym{capacity_energy} - \sym{capacity_addition_energy}"

    @staticmethod
    def define(m):
        return m.var(CapacityEnergy) - m.var(CapacityAdditionEnergy)
