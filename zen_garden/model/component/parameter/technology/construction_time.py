from zen_garden.model.component.parameter.parameter import InputParameter
from zen_garden.model.component.set.energy_system import SetTechnologies


class ConstructionTime(InputParameter):
    """Construction time of a newly built technology."""

    name = "construction_time"
    symbol = r"L^{\mathrm{con}}"
    indices = (SetTechnologies,)
    doc = "Parameter which specifies the construction time of a newly built technology."
    unit_category = {}
