"""Unified operational activity for all technology types."""

from zen_garden.model.component.algebra import combine
from zen_garden.model.component.expression.conversion_technology.conversion_reference_flow import (  # noqa: E501
    ConversionReferenceFlow,
)
from zen_garden.model.component.expression.expression import GenericExpression
from zen_garden.model.component.expression.storage_technology.storage_throughput import (  # noqa: E501
    StorageThroughput,
)
from zen_garden.model.component.set.energy_system import (
    SetLocation,
    SetRepresentativeHours,
    SetTechnologies,
    SetYears,
)
from zen_garden.model.component.set.technology.set_on_off_technologies import (
    SetOnOffTechnologies,
)
from zen_garden.model.component.variable.transport_technology.flow_transport import (
    FlowTransport,
)
from zen_garden.model.model_view import ModelViewProtocol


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
    formulation = (
        r"\sym[h,p,y,r]{conversion_reference_flow} \text{ if } "
        r"h \in \set{set_conversion_technologies},\quad "
        r"\sym{storage_throughput} \text{ if } h \in \set{set_storage_technologies},"
        r"\quad \sym[h,p,y,r]{flow_transport} \text{ if } "
        r"h \in \set{set_transport_technologies}"
    )

    @classmethod
    def should_construct(cls, m: ModelViewProtocol):
        sets = m.sets
        return bool(sets[SetOnOffTechnologies])

    @staticmethod
    def define(m: ModelViewProtocol):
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
