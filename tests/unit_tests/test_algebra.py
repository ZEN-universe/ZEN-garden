"""Tests for ``zen_garden.model.component.algebra``."""

import linopy as lp
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from zen_garden.model.component.algebra import (
    align_to,
    combine,
    coordinates_of,
    normalize_constant,
)


def _index(*members, name="i"):
    return pd.Index(list(members), name=name)


@pytest.fixture
def model():
    return lp.Model()


# combine ---------------------------------------------------------------------


def test_combine_uses_the_union_of_coordinates_and_treats_missing_terms_as_zero(
    model,
):
    x = model.add_variables(coords=[_index("a", "b")], name="x")
    y = model.add_variables(coords=[_index("b", "c")], name="y")

    combined = combine(x, -y)

    assert list(combined.indexes["i"]) == ["a", "b", "c"]
    terms = combined.vars.sel(i="a").values
    assert (terms >= 0).sum() == 1  # only x exists at "a"
    assert (combined.vars.sel(i="b").values >= 0).sum() == 2
    assert set(combined.coeffs.sel(i="b").values) == {1.0, -1.0}


def test_combine_accepts_a_single_variable_and_rejects_no_terms(model):
    x = model.add_variables(coords=[_index("a")], name="x")

    assert isinstance(combine(x), lp.LinearExpression)
    with pytest.raises(ValueError, match="at least one term"):
        combine()


# align_to --------------------------------------------------------------------


def test_align_to_takes_the_coordinates_of_like_and_fills_missing_values(model):
    x = model.add_variables(
        coords=[_index("a", "b"), _index(2020, 2030, name="year")], name="x"
    )
    data = xr.DataArray([1.0, 5.0], coords=[_index("a", "z")])

    aligned = align_to(data, x)

    assert aligned.dims == ("i", "year")
    assert list(aligned.indexes["i"]) == ["a", "b"]
    assert aligned.sel(i="a").values.tolist() == [1.0, 1.0]
    assert aligned.sel(i="b").values.tolist() == [0.0, 0.0]


def test_align_to_without_fill_requires_all_coordinates(model):
    x = model.add_variables(coords=[_index("a", "b")], name="x")
    complete = xr.DataArray([1.0, 2.0, 3.0], coords=[_index("a", "b", "z")])
    incomplete = xr.DataArray([1.0], coords=[_index("a")], name="existing")

    aligned = align_to(complete, 1 * x, fill=None)

    assert aligned.values.tolist() == [1.0, 2.0]
    with pytest.raises(ValueError, match=r"existing lacks coordinates.*i: \['b'\]"):
        align_to(incomplete, 1 * x, fill=None)


def test_align_to_without_fill_keeps_missing_values_of_the_data_itself(model):
    x = model.add_variables(coords=[_index("a", "b")], name="x")
    data = xr.DataArray([1.0, np.nan], coords=[_index("a", "b")])

    aligned = align_to(data, x, fill=None)

    assert np.isnan(aligned.sel(i="b").item())


def test_linopy_turns_a_missing_right_hand_side_into_zero(model):
    """Why align_to(fill=None) is strict: linopy does not drop such rows."""
    x = model.add_variables(coords=[_index("a", "b")], name="x")
    rhs = xr.DataArray([1.0, np.nan], coords=[_index("a", "b")])

    constraint = x == rhs

    assert constraint.rhs.values.tolist() == [1.0, 0.0]


def test_align_to_with_a_boolean_fill_returns_a_mask(model):
    x = model.add_variables(coords=[_index("a", "b")], name="x")
    mask = xr.DataArray([True], coords=[_index("a")])

    aligned = align_to(mask, x, fill=False)

    assert aligned.dtype == bool
    assert aligned.values.tolist() == [True, False]


def test_coordinates_of_rejects_other_types():
    with pytest.raises(TypeError, match="like must be"):
        coordinates_of([1, 2])


# normalize_constant ----------------------------------------------------------


def test_normalize_constant_sums_the_constant_over_terms(model):
    x = model.add_variables(coords=[_index("a", "b")], name="x")
    expression = x + 5
    data = xr.Dataset(
        {
            "coeffs": expression.coeffs,
            "vars": expression.vars,
            "const": xr.full_like(expression.coeffs, 2.5),
        }
    )
    with_term_constant = lp.LinearExpression(data, model)
    assert "_term" in with_term_constant.const.dims

    normalized = normalize_constant(with_term_constant)

    assert normalized.const.dims == ("i",)
    assert normalized.const.values.tolist() == [2.5, 2.5]
    xr.testing.assert_equal(normalized.vars, with_term_constant.vars)


def test_normalize_constant_leaves_other_objects_unchanged(model):
    x = model.add_variables(coords=[_index("a")], name="x")
    expression = 1 * x
    data = xr.DataArray([1.0])

    assert normalize_constant(expression) is expression
    assert normalize_constant(data) is data
