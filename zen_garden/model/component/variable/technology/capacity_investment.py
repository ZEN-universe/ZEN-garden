from zen_garden.model.component.mask.technology import InvestmentEligibleMask
from zen_garden.model.component.set.energy_system import (
    SetLocation,
    SetTechnologies,
    SetYears,
)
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
