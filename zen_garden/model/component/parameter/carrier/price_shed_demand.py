from zen_garden.model.component.parameter.parameter import InputParameter
from zen_garden.model.component.set.energy_system import SetCarriers


class PriceShedDemand(InputParameter):
    """Parameter which specifies the price of shed demand."""

    name = "price_shed_demand"
    symbol = r"\pi^{\mathrm{shed}}"
    indices = (SetCarriers,)
    doc = "Parameter which specifies the price to shed demand."
    unit_category = {"money": 1, "energy_quantity": -1}
