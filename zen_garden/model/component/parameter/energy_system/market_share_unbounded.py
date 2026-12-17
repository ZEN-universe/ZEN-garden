from zen_garden.model.component.parameter.parameter import InputParameter


class MarketShareUnbounded(InputParameter):
    """Unbounded market share."""

    name = "market_share_unbounded"
    symbol = r"\chi"
    indices = ()
    doc = "Parameter which specifies the unbounded market share."
    unit_category = {}
