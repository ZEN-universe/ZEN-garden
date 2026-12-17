from zen_garden.model.component_types.set import GenericDomainSet


class SetYearsEntireHorizon(GenericDomainSet):
    name = "set_years_entire_horizon"
    index_symbol = r"y"
    set_symbol = r"\mathcal{Y}^{\mathrm{horizon}}"
    doc = (
        "All yearly timesteps, regardless of whether they are inside or "
        "outside the current foresight horizon."
    )

    @classmethod
    def get_data(cls, builder):
        return builder.model_schema.set_years_entire_horizon
