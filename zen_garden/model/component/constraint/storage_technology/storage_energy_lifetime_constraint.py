from zen_garden.model.component.algebra import align_to, combine
from zen_garden.model.component.constraint.constraint import GenericConstraint
from zen_garden.model.component.expression.storage_technology.surviving_capacity_additions_energy import (  # noqa: E501
    SurvivingCapacityAdditionsEnergy,
)
from zen_garden.model.component.mask.storage_technology import (
    EnergyCapacityAvailableMask,
)
from zen_garden.model.component.parameter.storage_technology.existing_capacities_energy import (  # noqa: E501
    ExistingCapacitiesEnergy,
)
from zen_garden.model.component.set.energy_system import SetNodes, SetYears
from zen_garden.model.component.set.technology import SetStorageTechnologies
from zen_garden.model.component.variable.storage_technology.capacity_energy import (
    CapacityEnergy,
)
from zen_garden.model.model_view import ModelViewProtocol


class StorageEnergyLifetimeConstraint(GenericConstraint):
    """Define storage energy capacity from existing and surviving vintages."""

    name = "constraint_storage_energy_lifetime"
    indices = (SetStorageTechnologies, SetNodes, SetYears)
    masks = (EnergyCapacityAvailableMask,)
    formulation = (
        r"\sym{capacity_energy} = \sym{existing_capacities_energy}"
        r" + \sym{surviving_capacity_additions_energy}"
    )

    @staticmethod
    def define(m: ModelViewProtocol):
        lhs = combine(m.var(CapacityEnergy), -m.expr(SurvivingCapacityAdditionsEnergy))
        return lhs == align_to(m.param(ExistingCapacitiesEnergy), lhs, fill=None)
