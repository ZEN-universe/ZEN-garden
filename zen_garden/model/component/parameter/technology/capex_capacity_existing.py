from zen_garden.model.component.parameter.parameter import InputParameter
from zen_garden.model.component.set.energy_system import SetLocation, SetTechnologies
from zen_garden.model.component.set.technology import SetExistingCapacityIds


class CapexCapacityExisting(InputParameter):
    """Total outstanding capex of an existing technology."""

    name = "capex_capacity_existing"
    symbol = r"\kappa^{\mathrm{cap,ex}}"
    indices = (
        SetTechnologies,
        SetLocation,
        SetExistingCapacityIds,
    )
    doc = (
        "Parameter which specifies the total capex of an existing technology "
        "which still has to be paid."
    )
    unit_category = {"money": 1}

    @classmethod
    def get_input_data(cls, element):
        """Return no direct input because finalization calculates this parameter."""
        return None
