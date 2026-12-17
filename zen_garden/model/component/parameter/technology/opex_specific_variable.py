from zen_garden.model.component.parameter.parameter import InputParameter
from zen_garden.model.component.set.energy_system import (
    SetLocation,
    SetRepresentativeHours,
    SetTechnologies,
    SetYears,
)


class OpexSpecificVariable(InputParameter):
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
