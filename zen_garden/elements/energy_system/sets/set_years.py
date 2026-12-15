from zen_garden.elements.energy_system.sets.set_years_entire_horizon import (
    SetYearsEntireHorizon,
)
from zen_garden.model.component_types.set import GenericDomainSet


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
    def get_data(cls, model_constructor):
        return model_constructor.model_schema.set_years
