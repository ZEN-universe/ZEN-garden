from zen_garden.model.component.set.set import GenericRelationSet
from zen_garden.model.component.set.technology.set_conversion_technologies import (
    SetConversionTechnologies,
)
from zen_garden.model.component.set.technology.set_retrofitting_technologies import (
    SetRetrofittingTechnologies,
)


class RelationRetrofittingTechnologyBaseTechnology(GenericRelationSet):
    """Base conversion technologies associated with retrofit technologies."""

    name = "relation_retrofitting_technology_base_technology"
    dimensions = (SetRetrofittingTechnologies, SetConversionTechnologies)
    apply_by_default = False

    @classmethod
    def get_combinations(cls, builder):
        return cls.pairs(
            builder.element_registry.get_attribute_of_all_elements(
                builder.element_class_of(cls),
                "retrofit_base_technology",
            )
        )
