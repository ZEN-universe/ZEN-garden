from zen_garden.model.component.parameter.parameter import InputParameter
from zen_garden.model.component.set.energy_system import SetNodes
from zen_garden.model.component.set.technology import (
    SetExistingCapacityIds,
    SetStorageTechnologies,
)


class CapexCapacityExistingEnergy(InputParameter):
    """Outstanding CAPEX of existing storage energy capacity."""

    name = "capex_capacity_existing_energy"
    symbol = r"\kappa^{\mathrm{cap,ex,E}}"
    indices = (
        SetStorageTechnologies,
        SetNodes,
        SetExistingCapacityIds,
    )
    doc = "Outstanding CAPEX of existing storage energy capacity."
    unit_category = {"money": 1}

    @classmethod
    def get_input_data(cls, element):
        """Return no input because technology finalization calculates this value."""
        return None
