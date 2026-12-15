from zen_garden.model.component_types.set import GenericDomainSet


class SetElements(GenericDomainSet):
    name = "set_elements"
    index_symbol = r"a"
    set_symbol = r"\mathcal{A}"
    doc = "Set of elements."

    @classmethod
    def get_data(cls, model_constructor):
        return list(
            set(model_constructor.model_schema.set_technologies)
            | set(model_constructor.model_schema.set_carriers)
        )
