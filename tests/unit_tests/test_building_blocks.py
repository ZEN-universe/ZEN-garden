"""Tests for the declaration mixins in ``component/building_blocks.py``."""

import inspect
from pathlib import Path

import pytest
import xarray as xr

from zen_garden.model.component.building_blocks import (
    MIXINS,
    HasDefine,
    HasFormulation,
    HasIndexRelations,
    HasIndices,
    HasMaskDefault,
    HasMasks,
    HasSetNotation,
    HasSymbol,
    HasUnit,
    _is_framework_file,
)
from zen_garden.model.component.component import GenericComponent
from zen_garden.model.component.constraint.constraint import GenericConstraint
from zen_garden.model.component.expression.expression import GenericExpression
from zen_garden.model.component.index import SetConstructionTimeSteps
from zen_garden.model.component.mask.mask import GenericMask
from zen_garden.model.component.parameter.parameter import GenericParameter
from zen_garden.model.component.set.set import (
    GenericDomainSet,
    GenericRelationSet,
)
from zen_garden.model.component.variable.variable import GenericVariable

GENERIC_CLASSES = (
    GenericParameter,
    GenericVariable,
    GenericExpression,
    GenericConstraint,
    GenericMask,
    GenericDomainSet,
    GenericRelationSet,
)


class _MaskA(GenericMask):
    name = "test_mask_a"
    doc = "Test mask A."
    indices = ("set_a",)

    @classmethod
    def get_mask(cls, m):
        return xr.DataArray([True], dims="set_a")


class _MaskB(GenericMask):
    name = "test_mask_b"
    doc = "Test mask B."
    indices = ("set_a",)

    @classmethod
    def get_mask(cls, m):
        return xr.DataArray([True], dims="set_a")


class _DomainA(GenericDomainSet):
    name = "test_set_a"
    index_symbol = "a"
    set_symbol = r"\mathcal{A}"
    doc = "Test set A."

    @classmethod
    def get_data(cls, builder):
        return ["x"]


class _DomainB(GenericDomainSet):
    name = "test_set_b"
    index_symbol = "b"
    set_symbol = r"\mathcal{B}"
    doc = "Test set B."

    @classmethod
    def get_data(cls, builder):
        return ["y"]


class _RelationAB(GenericRelationSet):
    name = "test_relation_a_b"
    doc = "Test relation."
    dimensions = (_DomainA, _DomainB)

    @classmethod
    def get_combinations(cls, builder):
        return [("x", "y")]


# Pattern rules -------------------------------------------------------------


@pytest.mark.parametrize("mixin", MIXINS)
def test_mixins_do_not_inherit_generic_component(mixin):
    assert not issubclass(mixin, GenericComponent)


@pytest.mark.parametrize("generic", GENERIC_CLASSES)
def test_generic_component_is_the_last_base(generic):
    assert generic.__bases__[-1] is GenericComponent


@pytest.mark.parametrize(
    ("generic", "expected"),
    [
        (GenericParameter, {HasIndices, HasIndexRelations, HasUnit, HasSymbol}),
        (
            GenericVariable,
            {
                HasIndices,
                HasIndexRelations,
                HasMaskDefault,
                HasMasks,
                HasUnit,
                HasSymbol,
            },
        ),
        (
            GenericExpression,
            {
                HasIndices,
                HasIndexRelations,
                HasMaskDefault,
                HasMasks,
                HasUnit,
                HasSymbol,
                HasDefine,
                HasFormulation,
            },
        ),
        (
            GenericConstraint,
            {HasIndices, HasIndexRelations, HasMasks, HasDefine, HasFormulation},
        ),
        (GenericMask, {HasIndices}),
        (GenericDomainSet, {HasSetNotation}),
        (GenericRelationSet, set()),
    ],
)
def test_generic_classes_combine_exactly_the_documented_mixins(generic, expected):
    assert {mixin for mixin in MIXINS if issubclass(generic, mixin)} == expected


def test_component_checks_run_before_mixin_checks():
    with pytest.raises(TypeError, match="name must be a non-empty string"):

        class _NoName(GenericMask):
            doc = "Missing name and indices."

            @classmethod
            def get_mask(cls, m):
                return xr.DataArray(True)


@pytest.mark.parametrize(
    "generic",
    [GenericParameter, GenericVariable, GenericExpression, GenericConstraint],
)
def test_build_must_not_be_overridden(generic):
    with pytest.raises(TypeError, match="must not override build"):
        type(
            "_Override",
            (generic,),
            {"name": "override", "doc": "Override.", "build": classmethod(print)},
        )


def test_abstract_intermediate_classes_skip_field_checks():
    class _AbstractVariable(GenericVariable):
        _abstract_component = True

    class _Concrete(_AbstractVariable):
        name = "concrete"
        doc = "Concrete."
        symbol = "x"
        indices = ()
        unit_category = {}

    assert _Concrete.indices == ()


# HasIndices ----------------------------------------------------------------


def test_has_indices_turns_set_classes_into_names():
    class _Indexed(HasIndices):
        indices = (_DomainA, SetConstructionTimeSteps, _DomainB)

    assert _Indexed.indices == (
        "test_set_a",
        "set_time_steps_construction",
        "test_set_b",
    )


def test_has_indices_accepts_set_names_with_a_deprecation_warning():
    with pytest.warns(DeprecationWarning, match="names the set 'set_a' as a string"):

        class _Indexed(HasIndices):
            indices = ("set_a", _DomainB)

    assert _Indexed.indices == ("set_a", "test_set_b")


@pytest.mark.parametrize(
    ("indices", "message"),
    [
        ([_DomainA], "indices must be a tuple"),
        (_DomainA, "indices must be a tuple"),
        ((_DomainA, ""), "must contain set classes"),
        ((_DomainA, 1), "must contain set classes"),
        ((_DomainA, _MaskA), "must contain set classes"),
        ((_DomainA, _DomainA), "must not contain duplicates"),
        ((_DomainA, "test_set_a"), "must not contain duplicates"),
    ],
)
@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_has_indices_rejects_invalid_declarations(indices, message):
    with pytest.raises(TypeError, match=message):
        type("_Indexed", (HasIndices,), {"indices": indices})


def test_has_indices_is_required_in_the_class_body():
    with pytest.raises(TypeError, match="_Missing must define 'indices'"):

        class _Missing(HasIndices):
            pass


# HasIndexRelations -----------------------------------------------------------


def test_has_index_relations_defaults_to_default_relations_only():
    class _Default(HasIndexRelations):
        pass

    class _Explicit(HasIndexRelations):
        index_relations = (_RelationAB,)

    class _Excluded(HasIndexRelations):
        exclude_relations = (_RelationAB,)

    assert _Default.index_relations == ()
    assert _Default.exclude_relations == ()
    assert _Default.apply_default_relations is True
    assert _Explicit.index_relations == (_RelationAB,)
    assert _Excluded.exclude_relations == (_RelationAB,)


@pytest.mark.parametrize("attribute", ["index_relations", "exclude_relations"])
@pytest.mark.parametrize(
    "relations",
    ["auto", [_RelationAB], (_DomainA,), (_RelationAB, _RelationAB)],
)
def test_has_index_relations_rejects_invalid_declarations(attribute, relations):
    with pytest.raises(TypeError, match=attribute):
        type("_Relations", (HasIndexRelations,), {attribute: relations})


def test_has_index_relations_rejects_adding_and_excluding_the_same_relation():
    with pytest.raises(TypeError, match="both adds and excludes"):

        class _Both(HasIndexRelations):
            index_relations = (_RelationAB,)
            exclude_relations = (_RelationAB,)


def test_concrete_components_must_not_set_apply_default_relations():
    with pytest.raises(TypeError, match="must not set apply_default_relations"):

        class _NoDefaults(HasIndexRelations):
            apply_default_relations = False


def _constraint_class(**attributes):
    body = {
        "name": "constraint_test",
        "doc": "Test constraint.",
        "indices": (),
        "formulation": "0 = 0",
        "define": staticmethod(lambda m: None),
    }
    body.update(attributes)
    return type("_Constraint", (GenericConstraint,), body)


def test_constraints_apply_only_explicit_relations():
    constraint = _constraint_class()
    assert constraint.index_relations == ()
    assert constraint.apply_default_relations is False
    assert _constraint_class(index_relations=(_RelationAB,)).index_relations == (
        _RelationAB,
    )
    with pytest.raises(TypeError, match="index_relations must be a tuple"):
        _constraint_class(index_relations="auto")


def test_constraints_reject_exclude_relations():
    with pytest.raises(TypeError, match="exclude_relations has no effect"):
        _constraint_class(exclude_relations=(_RelationAB,))


# HasMasks and HasMaskDefault -------------------------------------------------


def test_masks_are_inherited_across_two_levels():
    class _Level1(HasMasks):
        masks = (_MaskA,)

    class _Level2(_Level1):
        pass

    class _Level3(_Level2):
        masks = (_MaskB, _MaskA)

    assert _Level2.masks == (_MaskA,)
    assert _Level3.masks == (_MaskA, _MaskB)


@pytest.mark.parametrize(
    ("masks", "message"),
    [
        ([_MaskA], "masks must be a tuple"),
        ((_DomainA,), "must contain GenericMask classes"),
        (("mask",), "must contain GenericMask classes"),
    ],
)
def test_has_masks_rejects_invalid_declarations(masks, message):
    with pytest.raises(TypeError, match=message):
        type("_Masked", (HasMasks,), {"masks": masks})


def test_mask_default_is_required_exactly_with_masks():
    class _WithDefault(HasMaskDefault):
        masks = (_MaskA,)
        mask_default_value = 0.0

    class _Inherited(_WithDefault):
        pass

    assert _Inherited.masks == (_MaskA,)
    with pytest.raises(TypeError, match="must declare mask_default_value"):
        type("_MissingDefault", (HasMaskDefault,), {"masks": (_MaskA,)})
    with pytest.raises(TypeError, match="without any masks"):
        type("_DefaultOnly", (HasMaskDefault,), {"mask_default_value": 0.0})
    with pytest.raises(TypeError, match="supports only 0.0"):
        type(
            "_OtherDefault",
            (HasMaskDefault,),
            {"masks": (_MaskA,), "mask_default_value": 1.0},
        )


def test_expressions_check_masks_like_variables():
    with pytest.raises(TypeError, match="without any masks"):
        type(
            "_Expression",
            (GenericExpression,),
            {
                "name": "expression_default_only",
                "doc": "Default without masks.",
                "indices": (),
                "unit_category": {},
                "mask_default_value": 0.0,
                "symbol": "X",
                "formulation": "0",
                "define": staticmethod(lambda m: None),
            },
        )
    with pytest.raises(TypeError, match="must contain GenericMask classes"):
        type(
            "_Expression",
            (GenericExpression,),
            {
                "name": "expression_bad_mask",
                "doc": "Bad mask.",
                "indices": (),
                "unit_category": {},
                "masks": (_DomainA,),
                "mask_default_value": 0.0,
                "symbol": "X",
                "formulation": "0",
                "define": staticmethod(lambda m: None),
            },
        )


# HasUnit and HasSymbol -------------------------------------------------------


@pytest.mark.parametrize(
    "unit_category", [{"energy": 1.5}, {"energy": True}, {1: 1}, [("energy", 1)]]
)
def test_has_unit_rejects_invalid_declarations(unit_category):
    with pytest.raises(TypeError, match="unit_category must map dimensions"):
        type("_Unit", (HasUnit,), {"unit_category": unit_category})


def test_has_unit_is_required_in_the_class_body():
    class _Unit(HasUnit):
        unit_category = {"energy_quantity": 1, "time": -1}

    assert _Unit.unit_category == {"energy_quantity": 1, "time": -1}
    with pytest.raises(TypeError, match="must define 'unit_category'"):

        class _Missing(HasUnit):
            pass


def test_has_symbol_is_required_in_the_class_body():
    class _Symbol(HasSymbol):
        symbol = "K"

    assert _Symbol.symbol == "K"
    with pytest.raises(TypeError, match="must define 'symbol'"):

        class _Missing(HasSymbol):
            pass

    with pytest.raises(TypeError, match="must define 'symbol'"):

        class _Inherited(_Symbol):
            pass

    with pytest.raises(TypeError, match="symbol must be a non-empty string"):
        type("_Empty", (HasSymbol,), {"symbol": ""})


# HasDefine -------------------------------------------------------------------


def _constraint_body(**hooks):
    return {
        "name": "constraint_hook",
        "doc": "Hook test.",
        "indices": (),
        "formulation": "0 = 0",
        **hooks,
    }


def test_has_define_accepts_a_static_define_also_from_a_base_class():
    with_define = type(
        "_Define",
        (GenericConstraint,),
        _constraint_body(define=staticmethod(lambda m: None)),
    )
    inherited = type(
        "_Inherited",
        (with_define,),
        {"name": "constraint_inherited", "doc": "Inherited.", "indices": ()},
    )

    assert with_define.define(None) is None
    assert inherited.define(None) is None


@pytest.mark.parametrize(
    ("hooks", "message"),
    [
        ({}, "must define define\\(m\\)"),
        ({"define": classmethod(lambda cls, m: None)}, "must be a @staticmethod"),
        ({"define": lambda m: None}, "must be a @staticmethod"),
    ],
)
def test_has_define_rejects_invalid_hooks(hooks, message):
    with pytest.raises(TypeError, match=message):
        type("_Hooks", (GenericConstraint,), _constraint_body(**hooks))


# HasFormulation --------------------------------------------------------------


def test_formulation_is_required_and_must_be_a_non_empty_string():
    class _Formulated(HasFormulation):
        formulation = r"\sym{capacity} \le 1"

    assert _Formulated.formulation == r"\sym{capacity} \le 1"
    with pytest.raises(TypeError, match="must define 'formulation'"):

        class _Missing(HasFormulation):
            pass

    for invalid in ("", "  ", 1):
        with pytest.raises(TypeError, match="formulation must be a non-empty"):
            type("_Invalid", (HasFormulation,), {"formulation": invalid})


# Warning stack level ----------------------------------------------------------


def test_framework_files_are_the_base_modules_only():
    """Warnings skip framework frames but stop at a component's own module."""
    package = Path(inspect.getfile(HasUnit)).parent
    assert _is_framework_file(str(package / "component.py"))
    assert _is_framework_file(str(package / "building_blocks.py"))
    assert _is_framework_file(str(package / "constraint" / "constraint.py"))
    assert not _is_framework_file(str(package / "constraint" / "carrier" / "x.py"))
    assert not _is_framework_file(str(package / "constraint" / "set.py"))
    assert not _is_framework_file(__file__)
