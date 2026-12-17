from zen_garden.elements.energy_system.sets import SetTechnologies
from zen_garden.model.component.parameter.parameter import InputParameter


class Lifetime(InputParameter):
    """Lifetime of a newly built technology."""

    name = "lifetime"
    symbol = r"L"
    indices = (SetTechnologies,)
    doc = "Parameter which specifies the lifetime of a newly built technology."
    unit_category = {}
