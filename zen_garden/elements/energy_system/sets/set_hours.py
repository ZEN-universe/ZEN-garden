from zen_garden.model.component_types.set import GenericDomainSet


class SetHours(GenericDomainSet):
    """Unaggregated within-year input hours."""

    name = "set_hours"
    index_symbol = r"b"
    set_symbol = r"\mathcal{B}"
    doc = "Set of base timesteps (hours)."

    @classmethod
    def get_data(cls, builder):
        return builder.model_schema.set_hours
