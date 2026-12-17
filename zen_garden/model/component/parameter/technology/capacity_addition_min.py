from zen_garden.elements.energy_system.sets import SetTechnologies
from zen_garden.model.component.parameter.parameter import InputParameter


class CapacityAdditionMin(InputParameter):
    """Parameter which specifies the minimum capacity addition that can be installed."""

    name = "capacity_addition_min"
    symbol = r"\underline{\Delta k}"
    indices = (SetTechnologies,)
    doc = (
        "Parameter which specifies the minimum capacity addition that can be installed."
    )
    unit_category = {"energy_quantity": 1, "time": -1}
