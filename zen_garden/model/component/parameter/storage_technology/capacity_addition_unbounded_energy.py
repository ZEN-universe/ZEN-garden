from zen_garden.elements.technology.sets import SetStorageTechnologies
from zen_garden.model.component.parameter.parameter import InputParameter


class CapacityAdditionUnboundedEnergy(InputParameter):
    """Storage energy capacity exempt from diffusion limits."""

    name = "capacity_addition_unbounded_energy"
    symbol = r"e^{\mathrm{add,free}}"
    indices = (SetStorageTechnologies,)
    doc = "Energy-capacity addition available without prior market knowledge."
    unit_category = {"energy_quantity": 1}
