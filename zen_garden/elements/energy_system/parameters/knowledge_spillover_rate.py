from zen_garden.model.component.parameter.parameter import InputParameter


class KnowledgeSpilloverRate(InputParameter):
    """Knowledge spillover rate."""

    name = "knowledge_spillover_rate"
    symbol = r"\omega"
    indices = ()
    doc = "Parameter which specifies the knowledge spillover rate."
    unit_category = {}
