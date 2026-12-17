from zen_garden.model.component.set.energy_system.set_years_entire_horizon import (
    SetYearsEntireHorizon,
)
from zen_garden.model.component.set.set import GenericDomainSet


class SetYears(GenericDomainSet):
    name = "set_years"
    set_symbol = r"\mathcal{Y}"
    subset_of = SetYearsEntireHorizon
    doc = (
        "Set of yearly timesteps within the current foresight horizon. For "
        "simulations with myopic foresight, this set is a subset "
        ":math:`\\mathcal{Y}^\\mathrm{horizon}`."
    )

    @classmethod
    def get_data(cls, builder):
        return builder.model_schema.set_years
