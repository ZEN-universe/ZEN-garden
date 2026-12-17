from zen_garden.elements.energy_system.sets import SetTechnologies
from zen_garden.model.component.parameter.parameter import InputParameter


class ConstructionTime(InputParameter):
    """Construction time of a newly built technology."""

    name = "construction_time"
    symbol = r"L^{\mathrm{con}}"
    indices = (SetTechnologies,)
    doc = "Parameter which specifies the construction time of a newly built technology."
    unit_category = {}
