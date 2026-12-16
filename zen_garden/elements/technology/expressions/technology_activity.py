"""Unified operational activity for all technology types."""

from zen_garden.elements.conversion_technology.expressions.conversion_reference_flow import (  # noqa: E501
    ConversionReferenceFlow,
)
from zen_garden.elements.energy_system.sets import (
    SetLocation,
    SetRepresentativeHours,
    SetTechnologies,
    SetYears,
)
from zen_garden.elements.storage_technology.expressions.storage_throughput import (
    StorageThroughput,
)
from zen_garden.elements.technology.sets.set_on_off_technologies import (
    SetOnOffTechnologies,
)
from zen_garden.elements.transport_technology.variables.flow_transport import (
    FlowTransport,
)
from zen_garden.model.algebra import combine
from zen_garden.model.component_types.expression import GenericExpression


class TechnologyActivity(GenericExpression):
    """Operational activity of conversion, storage and transport technologies."""

    name = "technology_activity"
    symbol = r"F^{\mathrm{act}}"
    unit_category = {"energy_quantity": 1, "time": -1}
    indices = (
        SetTechnologies,
        SetLocation,
        SetYears,
        SetRepresentativeHours,
    )
    dependencies = (ConversionReferenceFlow, StorageThroughput)
    formulation = (
        r"\sym[h,p,y,r]{conversion_reference_flow} \text{ if } "
        r"h \in \set{set_conversion_technologies},\quad "
        r"\sym{storage_throughput} \text{ if } h \in \set{set_storage_technologies},"
        r"\quad \sym[h,p,y,r]{flow_transport} \text{ if } "
        r"h \in \set{set_transport_technologies}"
    )

    @classmethod
    def should_construct(cls, model_constructor):
        sets = model_constructor.optimization_model.sets
        return bool(sets[SetOnOffTechnologies])

    @staticmethod
    def define(m):
        conversion = m.expr(ConversionReferenceFlow).rename(
            {
                "set_conversion_technologies": "set_technologies",
                "set_nodes": "set_location",
            }
        )
        transport = m.var(FlowTransport).rename(
            {
                "set_transport_technologies": "set_technologies",
                "set_edges": "set_location",
            }
        )
        activities = [conversion, 1 * transport]
        # 0 if the storage throughput was skipped (no storage technologies).
        storage = m.expr(StorageThroughput, default=0)
        if not isinstance(storage, int):
            activities.append(storage)
        return combine(*activities)
