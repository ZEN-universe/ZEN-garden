from zen_garden.model.component.parameter.parameter import InputParameter
from zen_garden.model.component.set.energy_system import SetNodes, SetYears
from zen_garden.model.component.set.technology import SetConversionTechnologies


class MinFullLoadHoursFraction(InputParameter):
    """Minimum full load hours as a fraction of total hours."""

    name = "min_full_load_hours_fraction"
    symbol = r"\ell^{\mathrm{FLH,min}}"
    indices = (SetConversionTechnologies, SetNodes, SetYears)
    doc = (
        "Minimum number of full load hours, expressed as a fraction of the "
        "unaggregated time steps per year."
    )
    unit_category = {}
