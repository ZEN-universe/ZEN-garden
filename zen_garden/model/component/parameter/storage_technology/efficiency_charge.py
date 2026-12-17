from zen_garden.model.component.parameter.parameter import InputParameter
from zen_garden.model.component.set.energy_system import SetNodes, SetYears
from zen_garden.model.component.set.technology import SetStorageTechnologies


class EfficiencyCharge(InputParameter):
    """Efficiency during charging."""

    name = "efficiency_charge"
    symbol = r"\eta^{\mathrm{ch}}"
    indices = (SetStorageTechnologies, SetNodes, SetYears)
    doc = "Efficiency during charging for storage technologies."
    unit_category = {}
