from zen_garden.model.component.set.energy_system import SetYears
from zen_garden.model.component.variable.variable import GenericVariable


class CarbonEmissionsBudgetOvershoot(GenericVariable):
    """Variable for carbon emissions budget overshoot."""

    name = "carbon_emissions_budget_overshoot"
    symbol = r"M^{\mathrm{bud,over}}"
    indices = (SetYears,)
    doc = "Overshoot carbon emissions of energy system at the end of the time horizon."
    unit_category = {"emissions": 1}
    lower = 0.0
