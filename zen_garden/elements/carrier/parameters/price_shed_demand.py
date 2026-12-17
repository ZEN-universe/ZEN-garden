from zen_garden.elements.energy_system.sets import SetCarriers
from zen_garden.model.component.parameter.parameter import InputParameter


class PriceShedDemand(InputParameter):
    """Parameter which specifies the price of shed demand."""

    name = "price_shed_demand"
    symbol = r"\pi^{\mathrm{shed}}"
    indices = (SetCarriers,)
    doc = "Parameter which specifies the price to shed demand."
    unit_category = {"money": 1, "energy_quantity": -1}
