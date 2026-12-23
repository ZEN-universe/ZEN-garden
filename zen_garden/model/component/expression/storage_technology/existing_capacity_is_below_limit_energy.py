"""Storage energy-capacity headroom indicator."""

from zen_garden.model.component.expression.expression import GenericExpression
from zen_garden.model.component.parameter.storage_technology.capacity_limit_energy import (  # noqa: E501
    CapacityLimitEnergy,
)
from zen_garden.model.component.parameter.storage_technology.existing_capacities_energy import (  # noqa: E501
    ExistingCapacitiesEnergy,
)
from zen_garden.model.component.set.energy_system import SetNodes, SetYears
from zen_garden.model.component.set.technology import SetStorageTechnologies
from zen_garden.model.model_view import ModelViewProtocol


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
    def define(m: ModelViewProtocol):
        return m.param(ExistingCapacitiesEnergy) < m.param(CapacityLimitEnergy)
