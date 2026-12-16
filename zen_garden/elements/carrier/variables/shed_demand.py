from zen_garden.model.component_types.variable import GenericVariable


class ShedDemand(GenericVariable):
    """Variable for shedding carrier demand."""

    name = "shed_demand"
    symbol = r"F^{\mathrm{shed}}"
    indices = (
        "set_carriers",
        "set_nodes",
        "set_years",
        "set_representative_hours",
    )
    doc = "Shed carrier demand."
    unit_category = {"energy_quantity": 1, "time": -1}
    lower = 0.0
