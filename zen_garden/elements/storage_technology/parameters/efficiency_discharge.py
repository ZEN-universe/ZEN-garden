from zen_garden.elements.energy_system.sets import SetNodes, SetYears
from zen_garden.elements.technology.sets import SetStorageTechnologies
from zen_garden.model.component_types.parameter import GenericParameter


class EfficiencyDischarge(GenericParameter):
    """Efficiency during discharging."""

    name = "efficiency_discharge"
    symbol = r"\eta^{\mathrm{dis}}"
    indices = (SetStorageTechnologies, SetNodes, SetYears)
    doc = "Efficiency during discharging for storage technologies."
    unit_category = {}
