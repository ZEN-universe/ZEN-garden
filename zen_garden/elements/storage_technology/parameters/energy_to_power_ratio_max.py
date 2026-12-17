from zen_garden.elements.technology.sets import SetStorageTechnologies
from zen_garden.model.component.parameter.parameter import InputParameter


class EnergyToPowerRatioMax(InputParameter):
    """Energy-to-power ratio upper bound."""

    name = "energy_to_power_ratio_max"
    symbol = r"r^{\mathrm{EP,max}}"
    indices = (SetStorageTechnologies,)
    doc = "Maximum energy-to-power ratio for storage technologies."
    unit_category = {"time": 1}
