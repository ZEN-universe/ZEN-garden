from zen_garden.model.component_types.set import GenericDomainSet


class SetTechnologies(GenericDomainSet):
    name = "set_technologies"
    index_symbol = r"h"
    set_symbol = r"\mathcal{H}"
    doc = "Set of technologies."

    @classmethod
    def get_data(cls, model_constructor):
        return model_constructor.model_schema.set_technologies
