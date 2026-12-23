from zen_garden.model.component.parameter.parameter import InputParameter
from zen_garden.model.component.set.energy_system import (
    SetLocation,
    SetRepresentativeHours,
    SetTechnologies,
    SetYears,
)


class MinLoad(InputParameter):
    """Minimum load relative to installed capacity."""

    name = "min_load"
    symbol = r"\ell^{\mathrm{min}}"
    indices = (
        SetTechnologies,
        SetLocation,
        SetYears,
        SetRepresentativeHours,
    )
    doc = (
        "Parameter which specifies the minimum load of technology relative to "
        "installed capacity."
    )
    unit_category = {}
    time_series = True
