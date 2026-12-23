from zen_garden.model.component.algebra import combine
from zen_garden.model.component.expression.conversion_technology.conversion_reference_flow import (  # noqa: E501
    ConversionReferenceFlow,
)
from zen_garden.model.component.expression.expression import GenericExpression
from zen_garden.model.component.expression.storage_technology.storage_throughput import (  # noqa: E501
    StorageThroughput,
)
from zen_garden.model.component.mask.technology import PowerOperationMask
from zen_garden.model.component.parameter.technology.carbon_intensity_technology import (  # noqa: E501
    CarbonIntensityTechnology,
)
from zen_garden.model.component.set.energy_system import (
    SetLocation,
    SetRepresentativeHours,
    SetTechnologies,
    SetYears,
)
from zen_garden.model.component.set.energy_system.set_nodes import SetNodes
from zen_garden.model.component.set.technology.set_conversion_technologies import (
    SetConversionTechnologies,
)
from zen_garden.model.component.set.technology.set_storage_technologies import (
    SetStorageTechnologies,
)
from zen_garden.model.component.set.technology.set_transport_technologies import (
    SetTransportTechnologies,
)
from zen_garden.model.component.variable.transport_technology.flow_transport import (
    FlowTransport,
)
from zen_garden.model.model_view import ModelViewProtocol


class CarbonEmissionsTechnology(GenericExpression):
    """Hourly operating emissions of every technology."""

    name = "carbon_emissions_technology"
    symbol = r"M^{\mathrm{tech}}"
    unit_category = {"emissions": 1, "time": -1}
    indices = (
        SetTechnologies,
        SetLocation,
        SetYears,
        SetRepresentativeHours,
    )
    masks = (PowerOperationMask,)
    mask_default_value = 0.0
    formulation = (
        r"\sym{carbon_intensity_technology} \, "
        r"\sym[h,p,y,r]{conversion_reference_flow} \text{ if } "
        r"h \in \set{set_conversion_technologies},\quad "
        r"\sym{carbon_intensity_technology} \, \sym{storage_throughput} "
        r"\text{ if } h \in \set{set_storage_technologies},\quad "
        r"\sym{carbon_intensity_technology} \, \sym[h,p,y,r]{flow_transport} "
        r"\text{ if } h \in \set{set_transport_technologies}"
    )

    @staticmethod
    def define(m: ModelViewProtocol):
        intensity = m.param(CarbonIntensityTechnology)
        # Read every flow, also of technology types without members, so that
        # the reads do not depend on the sets.
        conversion_flow = m.expr(ConversionReferenceFlow, default=0)
        storage_flow = m.expr(StorageThroughput, default=0)
        transport_flow = m.var(FlowTransport)
        pieces = []
        nodes = m.sets[SetNodes]
        conversion = m.sets[SetConversionTechnologies]
        if conversion:
            factor = intensity.sel(set_technologies=conversion, set_location=nodes)
            pieces.append(
                factor
                * conversion_flow.rename(
                    set_conversion_technologies="set_technologies",
                    set_nodes="set_location",
                )
            )
        storage = m.sets[SetStorageTechnologies]
        if storage:
            factor = intensity.sel(set_technologies=storage, set_location=nodes)
            pieces.append(factor * storage_flow)
        transport = m.sets[SetTransportTechnologies]
        if transport:
            factor = intensity.sel(set_technologies=transport)
            pieces.append(
                factor
                * transport_flow.rename(
                    set_transport_technologies="set_technologies",
                    set_edges="set_location",
                )
            )
        return combine(*pieces)
