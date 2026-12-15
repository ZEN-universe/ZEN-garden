from zen_garden.model.component_types.set import GenericDomainSet


class SetHours(GenericDomainSet):
    """Unaggregated within-year input hours."""

    name = "set_hours"
    index_symbol = r"b"
    set_symbol = r"\mathcal{B}"
    doc = "Set of base timesteps (hours)."

    @classmethod
    def get_data(cls, model_constructor):
        return model_constructor.model_schema.set_hours
