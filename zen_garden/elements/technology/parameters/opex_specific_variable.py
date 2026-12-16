from zen_garden.elements.energy_system.sets import (
    SetLocation,
    SetRepresentativeHours,
    SetTechnologies,
    SetYears,
)
from zen_garden.model.component_types.parameter import GenericParameter


class OpexSpecificVariable(GenericParameter):
    """Variable specific opex."""

    name = "opex_specific_variable"
    symbol = r"\kappa^{\mathrm{op,var}}"
    indices = (
        SetTechnologies,
        SetLocation,
        SetYears,
        SetRepresentativeHours,
    )
    doc = "Parameter which specifies the variable specific opex."
    unit_category = {"money": 1, "energy_quantity": -1}
    time_series = True
