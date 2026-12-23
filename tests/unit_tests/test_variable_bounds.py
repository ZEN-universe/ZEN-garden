"""Tests for variable bounds: lower/upper declarations and their broadcasting."""

import numpy as np
import pytest
import xarray as xr

from zen_garden.model.component.variable.variable import GenericVariable
from zen_garden.model.registries.set_registry import SetRegistry
from zen_garden.model.registries.variable import _domain


def _variable(**attributes):
    return type(
        "_Flow",
        (GenericVariable,),
        {
            "name": "flow",
            "symbol": "F",
            "doc": "Flow.",
            "indices": ("set_nodes", "set_years"),
            "unit_category": {},
            **attributes,
        },
    )


def _mask():
    return xr.DataArray(
        [[True, True], [True, False]],
        coords={"set_nodes": ["CH", "DE"], "set_years": [0, 1]},
        dims=("set_nodes", "set_years"),
    )


def test_lower_and_upper_are_the_default_bounds():
    variable = _variable(lower=0.0, upper=5)

    assert variable.get_bounds(None) == (0.0, 5)


@pytest.mark.parametrize(
    "attributes, message",
    [
        ({"bounds": (0, np.inf)}, "declare lower and upper"),
        ({"lower": "0"}, "must be a number or None"),
        ({"lower": True}, "must be a number or None"),
        ({"lower": 2, "upper": 1}, "lower is greater than upper"),
        ({"variable_type": "binary", "lower": 0}, "binary and cannot declare"),
    ],
)
def test_invalid_bound_declarations_are_rejected(attributes, message):
    with pytest.raises(TypeError, match=message):
        _variable(**attributes)


def test_get_bounds_must_stay_within_the_indices():
    capacity = xr.DataArray(
        [1.0], coords={"set_carriers": ["heat"]}, dims="set_carriers"
    )
    variable = _variable(get_bounds=classmethod(lambda cls, m: (0.0, capacity)))

    with pytest.raises(ValueError, match="set_carriers"):
        variable._checked_bounds(None)


def test_unbounded_variables_keep_scalar_infinite_bounds():
    assert SetRegistry._create_variable_bounds((None, None), _mask()) == (
        -np.inf,
        np.inf,
    )


def test_scalar_and_partial_dataarray_bounds_are_broadcast():
    upper = xr.DataArray(
        [3.0, 4.0], coords={"set_nodes": ["DE", "CH"]}, dims="set_nodes"
    )

    lower, upper = SetRegistry._create_variable_bounds((0.0, upper), _mask())

    assert (lower == 0.0).all()
    assert upper.sel(set_nodes="CH").values.tolist() == [4.0, 4.0]
    assert upper.sel(set_nodes="DE", set_years=0).item() == 3.0
    # Positions outside the mask stay unbounded.
    assert upper.sel(set_nodes="DE", set_years=1).item() == np.inf


def test_dataarray_bounds_must_cover_every_index():
    upper = xr.DataArray([3.0], coords={"set_nodes": ["CH"]}, dims="set_nodes")

    with pytest.raises(ValueError, match="no value at"):
        SetRegistry._create_variable_bounds((0.0, upper), _mask())


@pytest.mark.parametrize(
    "lower, upper, domain",
    [
        (None, None, "Reals"),
        (-np.inf, np.inf, "Reals"),
        (0.0, None, "NonNegativeReals"),
        (0, np.inf, "NonNegativeReals"),
        (0.0, 5.0, "BoundedReals"),
        (0.0, xr.DataArray(1.0), "BoundedReals"),
    ],
)
def test_domain_label_follows_the_bounds(lower, upper, domain):
    assert _domain(lower, upper) == domain
