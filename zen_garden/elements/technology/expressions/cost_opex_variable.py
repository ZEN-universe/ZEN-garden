from zen_garden.elements.conversion_technology.expressions.conversion_reference_flow import (  # noqa: E501
    ConversionReferenceFlow,
)
from zen_garden.elements.energy_system.sets import (
    SetLocation,
    SetRepresentativeHours,
    SetTechnologies,
    SetYears,
)
from zen_garden.elements.energy_system.sets.set_nodes import SetNodes
from zen_garden.elements.storage_technology.expressions.storage_throughput import (
    StorageThroughput,
)
from zen_garden.elements.technology.masks import PowerOperationMask
from zen_garden.elements.technology.parameters.opex_specific_variable import (
    OpexSpecificVariable,
)
from zen_garden.elements.technology.sets.set_conversion_technologies import (
    SetConversionTechnologies,
)
from zen_garden.elements.technology.sets.set_storage_technologies import (
    SetStorageTechnologies,
)
from zen_garden.elements.technology.sets.set_transport_technologies import (
    SetTransportTechnologies,
)
from zen_garden.elements.transport_technology.variables.flow_transport import (
    FlowTransport,
)
from zen_garden.model.algebra import combine
from zen_garden.model.component_types.expression import GenericExpression


class CostOpexVariable(GenericExpression):
    """Hourly variable operating cost of every technology."""

    name = "cost_opex_variable"
    symbol = r"C^{\mathrm{op,var}}"
    unit_category = {"money": 1, "time": -1}
    indices = (
        SetTechnologies,
        SetLocation,
        SetYears,
        SetRepresentativeHours,
    )
    dependencies = (ConversionReferenceFlow, StorageThroughput)
    masks = (PowerOperationMask,)
    mask_default_value = 0.0
    formulation = (
        r"\sym{opex_specific_variable} \, "
        r"\sym[h,p,y,r]{conversion_reference_flow} \text{ if } "
        r"h \in \set{set_conversion_technologies},\quad "
        r"\sym{opex_specific_variable} \, \sym{storage_throughput} "
        r"\text{ if } h \in \set{set_storage_technologies},\quad "
        r"\sym{opex_specific_variable} \, \sym[h,p,y,r]{flow_transport} "
        r"\text{ if } h \in \set{set_transport_technologies}"
    )

    @staticmethod
    def define(m):
        cost = m.param(OpexSpecificVariable)
        # Read every flow, also of technology types without members, so that
        # the reads do not depend on the sets.
        conversion_flow = m.expr(ConversionReferenceFlow, default=0)
        storage_flow = m.expr(StorageThroughput, default=0)
        transport_flow = m.var(FlowTransport)
        pieces = []
        nodes = m.sets[SetNodes]
        conversion = m.sets[SetConversionTechnologies]
        if conversion:
            factor = cost.sel(set_technologies=conversion, set_location=nodes)
            pieces.append(
                factor
                * conversion_flow.rename(
                    set_conversion_technologies="set_technologies",
                    set_nodes="set_location",
                )
            )
        storage = m.sets[SetStorageTechnologies]
        if storage:
            factor = cost.sel(set_technologies=storage, set_location=nodes)
            pieces.append(factor * storage_flow)
        transport = m.sets[SetTransportTechnologies]
        if transport:
            factor = cost.sel(set_technologies=transport)
            pieces.append(
                factor
                * transport_flow.rename(
                    set_transport_technologies="set_technologies",
                    set_edges="set_location",
                )
            )
        return combine(*pieces)
