from zen_garden.model.component.parameter.parameter import InputParameter
from zen_garden.model.component.set.energy_system import SetNodes
from zen_garden.model.component.set.technology import SetStorageTechnologies


class SelfDischarge(InputParameter):
    """Self-discharge of storage technologies."""

    name = "self_discharge"
    symbol = r"\lambda^{\mathrm{self}}"
    indices = (SetStorageTechnologies, SetNodes)
    doc = "Self-discharge rate of storage technologies."
    unit_category = {}
