from zen_garden.model.component.parameter.parameter import InputParameter


class KnowledgeDepreciationRate(InputParameter):
    """Knowledge depreciation rate."""

    name = "knowledge_depreciation_rate"
    symbol = r"\delta^{\mathrm{knowledge}}"
    indices = ()
    doc = "Annual rate at which accumulated deployment knowledge depreciates."
    unit_category = {}
