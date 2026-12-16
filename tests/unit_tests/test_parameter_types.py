"""Tests for InputParameter and DerivedParameter."""

from types import SimpleNamespace

import pytest

from zen_garden.elements.energy_system.sets import (
    SetLocation,
    SetRepresentativeHours,
    SetTechnologies,
    SetYears,
)
from zen_garden.elements.technology.sets import SetExistingCapacityIds
from zen_garden.model.component_types.parameter import (
    DerivedParameter,
    GenericParameter,
    InputParameter,
)
from zen_garden.model.lazy_build import LazyBuilder


def _body(**attributes):
    return {
        "name": "test_parameter",
        "doc": "Test parameter.",
        "symbol": "p",
        "indices": (),
        "unit_category": {},
        **attributes,
    }


def test_a_parameter_is_either_input_or_derived():
    with pytest.raises(TypeError, match="InputParameter or DerivedParameter"):
        type("_Plain", (GenericParameter,), _body())
    assert issubclass(type("_Input", (InputParameter,), _body()), GenericParameter)


def test_derived_parameters_need_a_static_compute():
    derived = type(
        "_Derived", (DerivedParameter,), _body(compute=staticmethod(lambda m: 2.0))
    )
    assert derived.compute(None) == 2.0
    with pytest.raises(TypeError, match="must define compute"):
        type("_Missing", (DerivedParameter,), _body())
    with pytest.raises(TypeError, match="compute must be a @staticmethod"):
        type(
            "_Class",
            (DerivedParameter,),
            _body(compute=classmethod(lambda cls, m: 2.0)),
        )


def test_derived_parameters_compute_from_the_model_view():
    derived = type(
        "_Derived",
        (DerivedParameter,),
        _body(compute=staticmethod(lambda m: m.config.system.interval)),
    )
    constructor = SimpleNamespace(
        config=SimpleNamespace(system=SimpleNamespace(interval=5)),
        optimization_model=SimpleNamespace(builder=LazyBuilder()),
    )

    data = derived._parameter_data(constructor)

    assert data.values == 5
    assert data.indices == ()


def test_default_values_are_checked_on_input_parameters():
    with pytest.raises(TypeError, match="default_value must be 0, 1, 'inf'"):
        type(
            "_Default",
            (InputParameter,),
            _body(default_value=2, default_unit="other"),
        )
    with pytest.raises(TypeError, match="must be set together"):
        type("_Default", (InputParameter,), _body(default_value=0))


class _Element:
    label = "set_technologies"

    def __init__(self, location_type="set_nodes"):
        self.name = "boiler"
        self.location_type = location_type


def test_input_indices_drop_the_element_set_and_read_locations_by_type():
    parameter = type(
        "_Yearly",
        (InputParameter,),
        _body(indices=(SetTechnologies, SetLocation, SetYears)),
    )

    assert parameter._input_indices(_Element()) == ["set_nodes", "set_years"]
    with pytest.raises(ValueError, match="has no location type"):
        parameter._input_indices(_Element(location_type=None))


def test_time_series_are_read_over_hours():
    parameter = type(
        "_Hourly",
        (InputParameter,),
        _body(
            indices=(SetTechnologies, SetLocation, SetYears, SetRepresentativeHours),
            time_series=True,
        ),
    )

    assert parameter._input_indices(_Element()) == ["set_nodes", "set_hours"]


def test_sets_with_an_input_index_are_read_under_that_name():
    parameter = type(
        "_Existing",
        (InputParameter,),
        _body(indices=(SetTechnologies, SetLocation, SetExistingCapacityIds)),
    )

    assert parameter._input_indices(_Element()) == [
        "set_nodes",
        "set_technologies_existing",
    ]
