from zen_garden.elements.energy_system.sets import (
    SetLocation,
    SetTechnologies,
    SetYears,
)
from zen_garden.elements.technology.masks import InvestmentEligibleMask
from zen_garden.model.component.variable.variable import GenericVariable


class CapacityInvestment(GenericVariable):
    """Variable for invested technology capacity."""

    name = "capacity_investment"
    symbol = r"\Delta K^{\mathrm{inv}}"
    indices = (SetTechnologies, SetLocation, SetYears)
    doc = "Size of invested technology h at location p and period y."
    unit_category = {"energy_quantity": 1, "time": -1}
    lower = 0.0
    masks = (InvestmentEligibleMask,)
    mask_default_value = 0.0
