from zen_garden.model.component.parameter.parameter import InputParameter
from zen_garden.model.component.set.energy_system import SetNodes, SetYearsEntireHorizon
from zen_garden.model.component.set.technology import SetStorageTechnologies


class CapacityInvestmentExistingEnergy(InputParameter):
    """Storage energy capacity invested before the modeled horizon."""

    name = "capacity_investment_existing_energy"
    symbol = r"e^{\mathrm{ex,inv}}"
    indices = (
        SetStorageTechnologies,
        SetNodes,
        SetYearsEntireHorizon,
    )
    doc = "Pre-horizon investments in storage energy capacity."
    unit_category = {"energy_quantity": 1}
