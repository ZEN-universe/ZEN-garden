from zen_garden.model.component.expression.expression import GenericExpression
from zen_garden.model.component.mask.storage_technology import (
    EnergyCapacityAvailableMask,
)
from zen_garden.model.component.set.energy_system import SetNodes, SetYears
from zen_garden.model.component.set.technology import SetStorageTechnologies
from zen_garden.model.component.variable.storage_technology.capacity_addition_energy import (  # noqa: E501
    CapacityAdditionEnergy,
)
from zen_garden.model.component.variable.storage_technology.capacity_energy import (
    CapacityEnergy,
)
from zen_garden.model.model_view import ModelViewProtocol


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
    def define(m: ModelViewProtocol):
        return m.var(CapacityEnergy) - m.var(CapacityAdditionEnergy)
