"""Load the input data of all elements of a model."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

from zen_garden.input.attribute_data_loader import AttributeDataLoader
from zen_garden.input.element_data_loader import ElementDataLoader
from zen_garden.input.finalize import finalize_input_data
from zen_garden.input.input_data import (
    ENERGY_SYSTEM_ELEMENT,
    ElementId,
    LoadedInputData,
)
from zen_garden.model.component.parameter.parameter import (
    GenericParameter,
    InputParameter,
)
from zen_garden.model.component.set.energy_system.set_carriers import SetCarriers
from zen_garden.model.component.set.technology.set_conversion_technologies import (
    SetConversionTechnologies,
)
from zen_garden.model.component.set.technology.set_retrofitting_technologies import (
    SetRetrofittingTechnologies,
)
from zen_garden.model.component_registry import ELEMENT_SETS
from zen_garden.model.element_type import ENERGY_SYSTEM, lineage, type_name
from zen_garden.utils.workflow_step import workflow_step

if TYPE_CHECKING:
    from zen_garden.input.dataset_path_resolver import DatasetPathResolver
    from zen_garden.input.input_data_checks import InputDataChecks
    from zen_garden.input.network_topology import NetworkTopology
    from zen_garden.input.scenario_dict import ScenarioDict
    from zen_garden.input.unit_converter import UnitConverter
    from zen_garden.model.schema import ModelSchema

logger = logging.getLogger(__name__)


class InputDataLoader:
    """Load the input data of the energy system and all carriers and technologies.

    The model schema says which parameters there are and which element types they
    belong to. One :class:`~zen_garden.input.element_data_loader.ElementDataLoader`
    per element reads its input folder.
    """

    def __init__(
        self,
        network_topology: "NetworkTopology",
        unit_converter: "UnitConverter",
        dataset_path_resolver: "DatasetPathResolver",
        scenario_dict: "ScenarioDict",
        input_data_checks: "InputDataChecks",
    ):
        """Store the services needed to read the input data."""
        self.network_topology = network_topology
        self.unit_converter = unit_converter
        self.dataset_path_resolver = dataset_path_resolver
        self.scenario_dict = scenario_dict
        self.input_data_checks = input_data_checks

    def load(self, model_schema: "ModelSchema") -> LoadedInputData:
        """Return the input data of all elements in the configuration.

        The carriers follow from the technologies, so this also sets the carriers
        of the model schema.
        """
        data = LoadedInputData()
        loaders = self._add_elements(model_schema, data)
        self.scenario_dict.check_if_all_elements_in_model(data)
        self._load_parameters(model_schema, data, loaders)
        finalize_input_data(data, model_schema.config.system)
        return data

    @workflow_step(
        order=5,
        phase="Load data",
        label="Find the elements (energy system, technologies, carriers)",
        loop="scenario",
    )
    def _add_elements(
        self, model_schema: "ModelSchema", data: LoadedInputData
    ) -> dict[ElementId, ElementDataLoader]:
        """Add all elements to the data and return a loader for each of them.

        The technologies are added by type, then by name, and before the carriers,
        because the carriers are those that the technologies use.
        """
        logger.info("\n--- Add elements to model--- \n")
        loaders = {
            ENERGY_SYSTEM_ELEMENT: self._add_element(
                ENERGY_SYSTEM_ELEMENT, model_schema, data
            )
        }
        for element_set in ELEMENT_SETS:
            if element_set is SetCarriers:
                names = set(model_schema.set_carriers)
                self.input_data_checks.check_existing_carrier_data(
                    model_schema.set_carriers
                )
            else:
                names = set(model_schema.config.system[element_set.name])
            # elements of a subtype are added with their own type
            for subset in ELEMENT_SETS:
                if subset.subset_of is element_set:
                    names -= set(model_schema.config.system[subset.name])
            for name in sorted(names):
                element = ElementId(name, element_set)
                loaders[element] = self._add_element(element, model_schema, data)
                if element_set is not SetCarriers:
                    self._add_technology_relations(loaders[element], model_schema)
        return loaders

    def _add_element(
        self, element: ElementId, model_schema: "ModelSchema", data: LoadedInputData
    ) -> ElementDataLoader:
        """Add one element to the data and return its loader."""
        logging.info(f"Initializing {type_name(element.type)} {element.name}...")
        data.add_element(element)
        folder_path = self._folder_of(element)
        return ElementDataLoader(
            element=element,
            input_data=data,
            model_schema=model_schema,
            network_topology=self.network_topology,
            unit_converter=self.unit_converter,
            scenario_dict=self.scenario_dict,
            input_data_checks=self.input_data_checks,
            folder_path=folder_path,
            attribute_data_loader=AttributeDataLoader(folder_path),
        )

    def _folder_of(self, element: ElementId) -> Path:
        """Return the input folder of an element."""
        paths = self.dataset_path_resolver
        if element.type == ENERGY_SYSTEM:
            return Path(paths.folder_of_set(ENERGY_SYSTEM))
        set_name = next(
            type_name(element_type)
            for element_type in lineage(element.type)
            if type_name(element_type) in paths.all_sets()
        )
        return Path(paths.folder_of_element(set_name, element.name))

    def _add_technology_relations(
        self, loader: ElementDataLoader, model_schema: "ModelSchema"
    ) -> None:
        """Load the carriers, base technology and existing capacities."""
        data, name = loader.input_data, loader.element.name
        element_types = set(lineage(loader.element.type))
        reference_carrier = loader.extract_carriers("reference_carrier")
        data.reference_carrier[name] = reference_carrier
        model_schema.set_technology_of_carrier(name, reference_carrier)
        if SetConversionTechnologies in element_types:
            input_carrier = loader.extract_carriers("input_carrier")
            output_carrier = loader.extract_carriers("output_carrier")
            data.input_carrier[name] = input_carrier
            data.output_carrier[name] = output_carrier
            model_schema.set_technology_of_carrier(name, input_carrier + output_carrier)
            self.input_data_checks.check_carrier_configuration(
                input_carrier=input_carrier,
                output_carrier=output_carrier,
                reference_carrier=reference_carrier,
                name=name,
            )
        if SetRetrofittingTechnologies in element_types:
            data.retrofit_base_technology[name] = (
                loader.extract_retrofit_base_technology()
            )
        data.existing_capacity_ids[name] = loader.extract_set_technologies_existing()

    @workflow_step(
        order=6,
        phase="Load data",
        label="Read input data (attributes.yaml / .csv) for every element",
        loop="scenario",
    )
    def _load_parameters(
        self,
        model_schema: "ModelSchema",
        data: LoadedInputData,
        loaders: dict[ElementId, ElementDataLoader],
    ) -> None:
        """Load every input parameter after those it depends on."""
        energy_system_files = loaders[ENERGY_SYSTEM_ELEMENT].attribute_data_loader
        model_schema.parameters_interpolation_off = (
            energy_system_files.read_mapping_file("parameters_interpolation_off")
        )
        for parameter in GenericParameter.construction_order(
            list(model_schema.parameters)
        ):
            if not issubclass(parameter, InputParameter):
                continue
            logging.info(f"Loading parameter {parameter.name}...")
            owner = model_schema.components.owner_of(parameter)
            for element in data.elements_of(owner):
                parameter.load_input_data(loaders[element])
