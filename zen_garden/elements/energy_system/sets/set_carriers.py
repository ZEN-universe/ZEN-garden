from zen_garden.model.component_types.set import GenericDomainSet


class SetCarriers(GenericDomainSet):
    name = "set_carriers"
    index_symbol = r"c"
    set_symbol = r"\mathcal{C}"
    doc = "Set of carriers."

    @classmethod
    def get_data(cls, builder):
        return builder.model_schema.set_carriers
