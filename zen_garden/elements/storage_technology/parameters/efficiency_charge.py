from zen_garden.elements.energy_system.sets import SetNodes, SetYears
from zen_garden.elements.technology.sets import SetStorageTechnologies
from zen_garden.model.component_types.parameter import GenericParameter


class EfficiencyCharge(GenericParameter):
    """Efficiency during charging."""

    name = "efficiency_charge"
    symbol = r"\eta^{\mathrm{ch}}"
    indices = (SetStorageTechnologies, SetNodes, SetYears)
    doc = "Efficiency during charging for storage technologies."
    unit_category = {}
