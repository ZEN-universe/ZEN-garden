from zen_garden.model.component_types.variable import GenericVariable


class FlowExport(GenericVariable):
    """Variable for export flow."""

    name = "flow_export"
    symbol = r"F^{\mathrm{exp}}"
    indices = (
        "set_carriers",
        "set_nodes",
        "set_years",
        "set_representative_hours",
    )
    doc = "Node- and time-dependent carrier export from the grid."
    unit_category = {"energy_quantity": 1, "time": -1}
    lower = 0.0
