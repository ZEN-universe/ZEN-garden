from zen_garden.model.component.parameter.parameter import InputParameter
from zen_garden.model.component.set.energy_system import SetYears


class CarbonEmissionsAnnualLimit(InputParameter):
    """Annual carbon emissions limit."""

    name = "carbon_emissions_annual_limit"
    symbol = r"\overline{m}"
    indices = (SetYears,)
    doc = "Parameter which specifies the total limit on carbon emissions."
    unit_category = {"emissions": 1}
    set_time_steps = "set_years"
