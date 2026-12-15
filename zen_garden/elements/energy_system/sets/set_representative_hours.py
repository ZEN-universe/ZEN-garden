from zen_garden.model.component_types.set import GenericDomainSet


class SetRepresentativeHours(GenericDomainSet):
    """Operational representative hours shared by every modeled year."""

    name = "set_representative_hours"
    index_symbol = r"r"
    set_symbol = r"\mathcal{R}_{y}"
    doc = "Set of representative operational hours in a modeled year."

    @classmethod
    def get_data(cls, model_constructor):
        representative_hours = model_constructor.time_steps.representative_hours
        assert representative_hours is not None
        return representative_hours
