from zen_garden.model.component.mask.storage_technology.energy_investment_eligible_mask import (  # noqa: E501
    EnergyInvestmentEligibleMask,
)
from zen_garden.model.component.set.energy_system import SetNodes, SetYears
from zen_garden.model.component.set.technology import SetStorageTechnologies
from zen_garden.model.component.variable.variable import GenericVariable


class CapacityInvestmentEnergy(GenericVariable):
    """Investment in storage energy capacity."""

    name = "capacity_investment_energy"
    symbol = r"\Delta E^{\mathrm{inv}}"
    indices = (SetStorageTechnologies, SetNodes, SetYears)
    doc = "Investment in storage energy capacity at node n in year y."
    unit_category = {"energy_quantity": 1}
    lower = 0.0
    masks = (EnergyInvestmentEligibleMask,)
    mask_default_value = 0.0
