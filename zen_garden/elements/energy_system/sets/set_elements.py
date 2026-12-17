from zen_garden.model.component_types.set import GenericDomainSet


class SetElements(GenericDomainSet):
    name = "set_elements"
    index_symbol = r"a"
    set_symbol = r"\mathcal{A}"
    doc = "Set of elements."

    @classmethod
    def get_data(cls, builder):
        return list(
            set(builder.model_schema.set_technologies)
            | set(builder.model_schema.set_carriers)
        )
