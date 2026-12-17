from zen_garden.model.component_types.set import GenericDomainSet


class SetCapacityTypes(GenericDomainSet):
    """Available technology capacity categories."""

    name = "set_capacity_types"
    index_symbol = r"q"
    set_symbol = r"\mathcal{Q}"
    doc = "Set of technology capacity types."

    @classmethod
    def get_data(cls, builder):
        return builder.model_schema.config.system.set_capacity_types
