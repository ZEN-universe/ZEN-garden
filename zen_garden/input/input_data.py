"""Containers for the input data of a model.

The data flows in one direction: the loaders fill :class:`LoadedInputData`, and
the time series aggregation turns it into :class:`PreparedInputData`, from which
the model is built. The values that change between the steps of a rolling horizon
are in :class:`~zen_garden.model.horizon_state.HorizonState`.
"""

from __future__ import annotations

from collections.abc import Collection
from typing import Any, NamedTuple

from zen_garden.model.element_type import ENERGY_SYSTEM, Owner, lineage


class ElementId(NamedTuple):
    """Identify the energy system, a carrier or a technology.

    The type is part of the identity because a carrier and a technology may have
    the same name.
    """

    name: str
    type: Owner


ENERGY_SYSTEM_ELEMENT = ElementId("EnergySystem", ENERGY_SYSTEM)
"""The energy system. Users address it by this name, e.g. in scenarios."""


class _ElementData:
    """The elements of a model with their values, units and carriers.

    Attributes:
        elements: All elements in the order in which they are loaded.
        values: The parameter values by element and parameter name.
        units: The units by element and parameter name.
        reference_carrier: The reference carrier of each technology.
        input_carrier: The input carriers of each conversion technology.
        output_carrier: The output carriers of each conversion technology.
        retrofit_base_technology: The base technology of each retrofitting
            technology.
    """

    def __init__(self) -> None:
        """Create a container without elements."""
        self.elements: list[ElementId] = []
        self.values: dict[ElementId, dict[str, Any]] = {}
        self.units: dict[ElementId, dict[str, Any]] = {}
        self.reference_carrier: dict[str, list[str]] = {}
        self.input_carrier: dict[str, list[str]] = {}
        self.output_carrier: dict[str, list[str]] = {}
        self.retrofit_base_technology: dict[str, list[str]] = {}

    def elements_of(self, element_type: Owner) -> list[ElementId]:
        """Return the elements of a type, including those of its subtypes."""
        return [
            element
            for element in self.elements
            if element_type in lineage(element.type)
        ]

    def find_element(
        self, name: str, element_type: Owner | None = None
    ) -> ElementId | None:
        """Return the first element with this name (and type), or ``None``."""
        elements = (
            self.elements if element_type is None else self.elements_of(element_type)
        )
        return next((element for element in elements if element.name == name), None)

    def get_element(self, name: str, element_type: Owner) -> ElementId:
        """Return the element with this name and type.

        Raises:
            KeyError: If there is no such element.
        """
        element = self.find_element(name, element_type)
        if element is None:
            raise KeyError(f"Element {name!r} is not part of the model")
        return element


class LoadedInputData(_ElementData):
    """The input data of all elements, as read from the dataset.

    ``values`` has no time series. The order of ``elements`` determines the order
    of the time series, which can influence the time series aggregation.

    Attributes:
        time_series: The full-resolution time series of one year by element and
            parameter name, ``None`` for a parameter without data.
        yearly_variation: The yearly variation of time series by element and
            parameter name, only if there is an input file for it.
        year_specific: The time series that replace ``time_series`` in one year,
            by year and (element name, parameter name).
        existing_capacity_ids: The identifiers of the existing capacities of each
            technology.
    """

    def __init__(self) -> None:
        """Create a container without elements."""
        super().__init__()
        self.time_series: dict[ElementId, dict[str, Any]] = {}
        self.yearly_variation: dict[ElementId, dict[str, Any]] = {}
        self.year_specific: dict[int, dict[tuple[str, str], Any]] = {}
        self.existing_capacity_ids: dict[str, Any] = {}

    def add_element(self, element: ElementId) -> None:
        """Add an element without data after the existing elements."""
        self.elements.append(element)
        for data in (self.values, self.time_series, self.yearly_variation, self.units):
            data[element] = {}


class PreparedInputData(_ElementData):
    """The input data the model is built from.

    ``values`` has all parameters, with the time series over the years and
    representative hours, except those in
    :class:`~zen_garden.model.horizon_state.HorizonState`. A parameter without
    data is ``None``. The data is the same for all steps of a rolling horizon.
    """

    @classmethod
    def from_loaded(
        cls, loaded: LoadedInputData, exclude: Collection[str]
    ) -> PreparedInputData:
        """Return the loaded data without time series.

        Args:
            loaded: The loaded data. It is not changed.
            exclude: Names of the parameters to leave out.
        """
        prepared = cls()
        prepared.elements = list(loaded.elements)
        for element in loaded.elements:
            prepared.values[element] = {
                name: value
                for name, value in loaded.values[element].items()
                if name not in exclude
            }
            for name, series in loaded.time_series[element].items():
                if series is None:
                    prepared.values[element][name] = None
        prepared.units = loaded.units
        prepared.reference_carrier = loaded.reference_carrier
        prepared.input_carrier = loaded.input_carrier
        prepared.output_carrier = loaded.output_carrier
        prepared.retrofit_base_technology = loaded.retrofit_base_technology
        return prepared
