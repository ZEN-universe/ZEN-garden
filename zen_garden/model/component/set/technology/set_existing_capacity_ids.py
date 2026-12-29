from zen_garden.model.component.set.set import GenericDomainSet


class SetExistingCapacityIds(GenericDomainSet):
    """Canonical identifiers for existing technology-capacity vintages."""

    name = "set_existing_capacity_ids"
    index_symbol = r"v"
    set_symbol = r"\mathcal{V}"
    doc = "Set of identifiers used for existing technology capacities."
    input_index = "set_technologies_existing"

    @classmethod
    def get_data(cls, builder):
        return list(
            dict.fromkeys(
                identifier
                for identifiers in builder.horizon_state.existing_capacity_ids.values()
                for identifier in identifiers
            )
        )
