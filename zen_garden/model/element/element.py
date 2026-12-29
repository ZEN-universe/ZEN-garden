"""Abstract class defining a standard Element."""

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

from zen_garden.input.attribute_data_loader import AttributeDataLoader
from zen_garden.input.element_data_loader import ElementDataLoader
from zen_garden.input.input_data import ElementId
from zen_garden.model.component_registry import element_type_named

if TYPE_CHECKING:
    from zen_garden.input.dataset_path_resolver import DatasetPathResolver
    from zen_garden.input.input_data import LoadedInputData
    from zen_garden.input.input_data_checks import InputDataChecks
    from zen_garden.input.network_topology import NetworkTopology
    from zen_garden.input.scenario_dict import ScenarioDict
    from zen_garden.input.unit_converter import UnitConverter
    from zen_garden.model.schema import ModelSchema


class _MovedToSchema:
    """Explain where the component lists of the element classes have moved.

    Reading the attribute raises an ``AttributeError`` that names the method of
    the model schema that replaces it.
    """

    def __init__(self, method: str):
        self.method = method

    def __set_name__(self, owner: type, name: str) -> None:
        self.name = name

    def __get__(self, instance: Any, owner: type) -> Any:
        raise AttributeError(
            f"{owner.__name__}.{self.name} no longer exists. Element classes do not "
            f"list their components anymore; plugins call "
            f"model_schema.{self.method}(...) instead."
        )


class Element:
    """Class defining a standard Element.

    An element loads the input data of one carrier or technology, or of the
    energy system, into
    :class:`~zen_garden.input.input_data.LoadedInputData`. Which parameters it
    has is declared in the :class:`~zen_garden.model.schema.ModelSchema`.
    """

    # set label
    name: str = "Element"
    label: str = "set_elements"
    own_parameters = _MovedToSchema("add_parameter")
    parameters = _MovedToSchema("add_parameter")
    own_sets = _MovedToSchema("add_set")
    sets = _MovedToSchema("add_set")
    variables = _MovedToSchema("add_variable")
    expressions = _MovedToSchema("add_expression")
    constraints = _MovedToSchema("add_constraint")
    # Attributes that are stored in the loaded input data under another name.
    _relations: ClassVar[dict[str, str]] = {
        "reference_carrier": "reference_carrier",
        "input_carrier": "input_carrier",
        "output_carrier": "output_carrier",
        "retrofit_base_technology": "retrofit_base_technology",
        "set_technologies_existing": "existing_capacity_ids",
    }

    @property
    def config(self):
        """Return the canonical configuration from the model schema."""
        return self.model_schema.config

    @property
    def values(self) -> dict[str, Any]:
        """Return the loaded parameter values of this element."""
        return self.input_data.values[self.id]

    @property
    def units(self) -> dict[str, Any]:
        """Return the units of the parameters of this element."""
        return self.input_data.units[self.id]

    def __getattr__(self, name: str) -> Any:
        """Return a loaded parameter value or relation as an attribute."""
        # these two are set first, so they are only missing before that
        if name not in ("id", "input_data"):
            if name in self._relations:
                relation = getattr(self.input_data, self._relations[name])
                if self.name in relation:
                    return relation[self.name]
            elif name in self.values:
                return self.values[name]
        raise AttributeError(f"{type(self).__name__} has no attribute {name!r}")

    def __init__(
        self,
        element_name: str,
        model_schema: "ModelSchema",
        network_topology: "NetworkTopology",
        unit_converter: "UnitConverter",
        dataset_path_resolver: "DatasetPathResolver",
        scenario_dict: "ScenarioDict",
        input_data_checks: "InputDataChecks",
        loaded_input_data: "LoadedInputData",
    ):
        """Initialization of an element.

        :param element_name: Name of the element
        :param model_schema: Global model schema
        :param unit_converter: UnitConverter object
        :param dataset_path_resolver: DatasetPathResolver object
        :param scenario_dict: ScenarioDict object
        :param input_data_checks: InputDataChecks object
        :param loaded_input_data: container the input data is stored in
        """
        logging.info(f"Initializing {self.label} {element_name}...")
        # set attributes
        self.name = element_name
        element_type = element_type_named(self.label)
        assert element_type is not None
        self.id = ElementId(element_name, element_type)
        self.input_data = loaded_input_data
        self.input_data.add_element(self.id)
        self.model_schema = model_schema
        self.network_topology = network_topology
        self.unit_converter = unit_converter
        self.dataset_path_resolver = dataset_path_resolver
        self.input_data_checks = input_data_checks
        # create ElementDataLoader object
        folder_path = self._get_input_path()
        self.attribute_data_loader = AttributeDataLoader(folder_path)
        self.element_data_loader = ElementDataLoader(
            element=self,
            model_schema=self.model_schema,
            network_topology=self.network_topology,
            unit_converter=self.unit_converter,
            scenario_dict=scenario_dict,
            input_data_checks=self.input_data_checks,
            input_data=self.input_data,
            folder_path=folder_path,
            attribute_data_loader=self.attribute_data_loader,
        )

        self._initialize()

    def _initialize(self):
        """Initialize the element."""
        pass

    def prepare_input_data(self) -> None:
        """Prepare structural information required to load parameters."""

    def finalize_input_data(self) -> None:
        """Apply transformations that require all parameters to be loaded."""

    def _get_input_path(self):
        """Get input path where input data is stored input_path."""
        # get technology type
        class_label = self.label
        # check if class is a subset
        if class_label not in self.dataset_path_resolver.all_sets():
            subsets = self.model_schema.config.analysis.subsets
            # iterate through subsets and check if class belongs to any of the subsets
            for set_name, subsets_list in subsets.items():
                if class_label in subsets_list:
                    class_label = set_name
                    break
        # get input path for current class_label
        return Path(
            self.dataset_path_resolver.folder_of_element(class_label, self.name)
        )
