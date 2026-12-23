from zen_garden.model.component.mask.storage_technology.energy_capacity_addition_eligible_mask import (  # noqa: E501
    EnergyCapacityAdditionEligibleMask,
)
from zen_garden.model.component.set.energy_system import SetNodes, SetYears
from zen_garden.model.component.set.technology import SetStorageTechnologies
from zen_garden.model.component.variable.variable import GenericVariable


class CapacityAdditionEnergy(GenericVariable):
    """Storage energy capacity completed in a modeled year."""

    name = "capacity_addition_energy"
    symbol = r"\Delta E"
    indices = (SetStorageTechnologies, SetNodes, SetYears)
    doc = "Storage energy capacity completed at node n in year y."
    unit_category = {"energy_quantity": 1}
    lower = 0.0
    masks = (EnergyCapacityAdditionEligibleMask,)
    mask_default_value = 0.0
