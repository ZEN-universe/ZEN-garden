from zen_garden.model.component_types.set import GenericDomainSet


class SetExistingCapacityIds(GenericDomainSet):
    """Canonical identifiers for existing technology-capacity vintages."""

    name = "set_existing_capacity_ids"
    index_symbol = r"v"
    set_symbol = r"\mathcal{V}"
    doc = "Set of identifiers used for existing technology capacities."
    input_index = "set_technologies_existing"

    @classmethod
    def get_data(cls, builder):
        capacities = builder.element_registry.get_attribute_of_all_elements(
            builder.element_class_of(cls),
            "set_technologies_existing",
        )
        return list(
            dict.fromkeys(
                identifier
                for identifiers in capacities.values()
                for identifier in identifiers
            )
        )
