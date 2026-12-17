from zen_garden.elements.energy_system.sets import (
    SetLocation,
    SetRepresentativeHours,
    SetTechnologies,
    SetYears,
)
from zen_garden.model.component.parameter.parameter import InputParameter


class MaxLoad(InputParameter):
    """Maximum load relative to installed capacity."""

    name = "max_load"
    symbol = r"\ell^{\mathrm{max}}"
    indices = (
        SetTechnologies,
        SetLocation,
        SetYears,
        SetRepresentativeHours,
    )
    doc = (
        "Parameter which specifies the maximum load of technology relative to "
        "installed capacity."
    )
    unit_category = {}
    time_series = True
