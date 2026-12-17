from zen_garden.model.component.parameter.parameter import InputParameter


class CarbonEmissionsBudget(InputParameter):
    """Carbon emissions budget over the entire horizon."""

    name = "carbon_emissions_budget"
    symbol = r"\overline{m}^{\mathrm{bud}}"
    indices = ()
    doc = (
        "Parameter which specifies the total budget of carbon emissions until "
        "the end of the entire time horizon."
    )
    unit_category = {"emissions": 1}
