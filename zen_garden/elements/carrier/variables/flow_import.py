from zen_garden.model.component_types.variable import GenericVariable


class FlowImport(GenericVariable):
    """Variable for import flow."""

    name = "flow_import"
    symbol = r"F^{\mathrm{imp}}"
    indices = (
        "set_carriers",
        "set_nodes",
        "set_years",
        "set_representative_hours",
    )
    doc = "Node- and time-dependent carrier import from the grid."
    unit_category = {"energy_quantity": 1, "time": -1}
    lower = 0.0
