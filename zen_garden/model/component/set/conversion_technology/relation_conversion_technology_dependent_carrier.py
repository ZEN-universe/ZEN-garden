from zen_garden.model.component.set.energy_system.set_carriers import SetCarriers
from zen_garden.model.component.set.set import GenericRelationSet
from zen_garden.model.component.set.technology.set_conversion_technologies import (
    SetConversionTechnologies,
)


class RelationConversionTechnologyDependentCarrier(GenericRelationSet):
    """Dependent carriers belonging to each conversion technology."""

    name = "relation_conversion_technology_dependent_carrier"
    dimensions = (SetConversionTechnologies, SetCarriers)
    apply_by_default = False

    @classmethod
    def get_combinations(cls, builder):
        registry = builder.element_registry
        element_class = builder.element_class_of(cls)
        inputs = registry.get_attribute_of_all_elements(element_class, "input_carrier")
        outputs = registry.get_attribute_of_all_elements(
            element_class, "output_carrier"
        )
        references = registry.get_attribute_of_all_elements(
            element_class, "reference_carrier"
        )
        dependent = {}
        for technology in inputs:
            carriers = inputs[technology] + outputs[technology]
            carriers.remove(references[technology][0])
            dependent[technology] = carriers
        return cls.pairs(dependent)
