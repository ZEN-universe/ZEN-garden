from zen_garden.model.component.parameter.parameter import InputParameter
from zen_garden.model.component.set.energy_system import SetTechnologies, SetYears


class MaxDiffusionRate(InputParameter):
    """Maximum increase in capacity between investment steps."""

    name = "max_diffusion_rate"
    symbol = r"r^{\mathrm{diff}}"
    indices = (SetTechnologies, SetYears)
    doc = (
        "Parameter which specifies the maximum diffusion rate which is the "
        "maximum increase in capacity between investment steps."
    )
    unit_category = {}
