from zen_garden.model.component.set.energy_system import SetYears
from zen_garden.model.component.variable.variable import GenericVariable


class CarbonEmissionsAnnualOvershoot(GenericVariable):
    """Variable for annual carbon emissions overshoot."""

    name = "carbon_emissions_annual_overshoot"
    symbol = r"M^{\mathrm{ann,over}}"
    indices = (SetYears,)
    doc = "Overshoot of the annual carbon emissions limit of energy system."
    unit_category = {"emissions": 1}
    lower = 0.0
