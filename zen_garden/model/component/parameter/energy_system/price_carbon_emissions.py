from zen_garden.model.component.parameter.parameter import InputParameter
from zen_garden.model.component.set.energy_system import SetYears


class PriceCarbonEmissions(InputParameter):
    """Yearly carbon price."""

    name = "price_carbon_emissions"
    symbol = r"\pi^{\mathrm{CO_2}}"
    indices = (SetYears,)
    doc = "Parameter which specifies the yearly carbon price."
    unit_category = {"money": 1, "emissions": -1}
    set_time_steps = "set_years"
