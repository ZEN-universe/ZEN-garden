from zen_garden.model.component.parameter.parameter import InputParameter
from zen_garden.model.component.set.energy_system import SetTechnologies


class Lifetime(InputParameter):
    """Lifetime of a newly built technology."""

    name = "lifetime"
    symbol = r"L"
    indices = (SetTechnologies,)
    doc = "Parameter which specifies the lifetime of a newly built technology."
    unit_category = {}
