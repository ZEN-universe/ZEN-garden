from zen_garden.model.component.parameter.parameter import InputParameter
from zen_garden.model.component.set.technology import SetStorageTechnologies


class EnergyToPowerRatioMin(InputParameter):
    """Energy-to-power ratio lower bound."""

    name = "energy_to_power_ratio_min"
    symbol = r"r^{\mathrm{EP,min}}"
    indices = (SetStorageTechnologies,)
    doc = "Minimum energy-to-power ratio for storage technologies."
    unit_category = {"time": 1}
