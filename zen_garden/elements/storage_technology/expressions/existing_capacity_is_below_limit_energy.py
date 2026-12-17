"""Storage energy-capacity headroom indicator."""

from zen_garden.elements.energy_system.sets import SetNodes, SetYears
from zen_garden.elements.storage_technology.parameters.capacity_limit_energy import (
    CapacityLimitEnergy,
)
from zen_garden.elements.storage_technology.parameters.existing_capacities_energy import (  # noqa: E501
    ExistingCapacitiesEnergy,
)
from zen_garden.elements.technology.sets import SetStorageTechnologies
from zen_garden.model.component.expression.expression import GenericExpression


class ExistingCapacityIsBelowLimitEnergy(GenericExpression):
    """Indicate where existing storage energy capacity is below its limit."""

    name = "existing_capacity_is_below_limit_energy"
    symbol = r"E^{\mathrm{ex,below}}"
    unit_category = {}
    indices = (SetStorageTechnologies, SetNodes, SetYears)
    formulation = (
        r"\mathbb{1}\left[\sym{existing_capacities_energy} < "
        r"\sym{capacity_limit_energy}\right]"
    )

    @staticmethod
    def define(m):
        return m.param(ExistingCapacitiesEnergy) < m.param(CapacityLimitEnergy)
