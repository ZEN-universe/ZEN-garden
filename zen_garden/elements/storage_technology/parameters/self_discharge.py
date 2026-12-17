from zen_garden.elements.energy_system.sets import SetNodes
from zen_garden.elements.technology.sets import SetStorageTechnologies
from zen_garden.model.component.parameter.parameter import InputParameter


class SelfDischarge(InputParameter):
    """Self-discharge of storage technologies."""

    name = "self_discharge"
    symbol = r"\lambda^{\mathrm{self}}"
    indices = (SetStorageTechnologies, SetNodes)
    doc = "Self-discharge rate of storage technologies."
    unit_category = {}
