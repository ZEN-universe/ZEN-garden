from zen_garden.model.component.parameter.parameter import InputParameter
from zen_garden.model.component.set.energy_system import SetNodes, SetYears
from zen_garden.model.component.set.technology import SetStorageTechnologies


class EfficiencyDischarge(InputParameter):
    """Efficiency during discharging."""

    name = "efficiency_discharge"
    symbol = r"\eta^{\mathrm{dis}}"
    indices = (SetStorageTechnologies, SetNodes, SetYears)
    doc = "Efficiency during discharging for storage technologies."
    unit_category = {}
