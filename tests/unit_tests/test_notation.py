"""Tests for ``zen_garden.utils.notation`` and the set notation declarations."""

from types import SimpleNamespace

import pytest

from zen_garden.model.component.building_blocks import HasSetNotation
from zen_garden.model.component.constraint.constraint import GenericConstraint
from zen_garden.model.component.index import STRUCTURAL_INDICES
from zen_garden.model.component.variable.technology.capacity import Capacity
from zen_garden.model.component_registry import ComponentRegistry
from zen_garden.utils import notation
from zen_garden.utils.notation import Notation

SETS = {
    "set_technologies": SimpleNamespace(index_symbol="h", set_symbol=r"\mathcal{H}"),
    "set_storage_technologies": SimpleNamespace(
        index_symbol="h", set_symbol=r"\mathcal{H}^{\mathrm{stor}}"
    ),
    "set_nodes": SimpleNamespace(index_symbol="n", set_symbol=r"\mathcal{N}"),
    "set_years": SimpleNamespace(index_symbol="y", set_symbol=r"\mathcal{Y}"),
    "set_hours": SimpleNamespace(
        index_symbol=r"\tilde{r}", set_symbol=r"\widetilde{\mathcal{R}}"
    ),
}


def _component(name, symbol, indices):
    return SimpleNamespace(name=name, symbol=symbol, indices=indices)


CAPACITY = _component("capacity", "K", ("set_technologies", "set_nodes", "set_years"))
LEVEL = _component(
    "storage_level",
    r"S^{\mathrm{level}}",
    ("set_storage_technologies", "set_nodes", "set_years", "set_hours"),
)
RATE = _component("discount_rate", r"r^{\mathrm{disc}}", ())
COMPONENTS = {c.name: c for c in (CAPACITY, LEVEL, RATE)}
NOTATION = Notation(SETS, COMPONENTS)


# Symbols ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("symbol", "expected"),
    [
        (r"F^{\mathrm{imp}}_{c,n,t}", (r"F^{\mathrm{imp}}", "c,n,t")),
        (r"\overline{\Delta k}_{h}", (r"\overline{\Delta k}", "h")),
        ("w_r", ("w", "r")),
        (r"\tau^{\mathrm{stor}}_{\tilde{r}}", (r"\tau^{\mathrm{stor}}", r"\tilde{r}")),
        (r"F^{\mathrm{conv,in}}", (r"F^{\mathrm{conv,in}}", None)),
        (r"\Delta y", (r"\Delta y", None)),
    ],
)
def test_split_subscript(symbol, expected):
    assert notation.split_subscript(symbol) == expected


def test_superscript_words():
    assert notation.superscript_words(r"\kappa^{\mathrm{cap,ex,E}}") == [
        "cap",
        "ex",
        "E",
    ]
    assert notation.superscript_words(r"\overline{k}") == []
    with pytest.raises(ValueError, match="must be written as"):
        notation.superscript_words(r"K^{max}")


def test_full_symbol_generates_subscripts_from_indices():
    assert NOTATION.full_symbol(CAPACITY) == "K_{h,n,y}"
    assert NOTATION.full_symbol(LEVEL) == r"S^{\mathrm{level}}_{h,n,y,\tilde{r}}"
    assert NOTATION.full_symbol(RATE) == r"r^{\mathrm{disc}}"


def test_full_symbol_with_explicit_subscripts():
    assert NOTATION.full_symbol(CAPACITY, ["h", "n", "y-1"]) == "K_{h,n,y-1}"
    with pytest.raises(ValueError, match="has 3 indices"):
        NOTATION.full_symbol(CAPACITY, ["h", "n"])


def test_domain_clause():
    assert NOTATION.domain_clause(("set_nodes", "set_years")) == (
        r"\forall n \in \mathcal{N},\ y \in \mathcal{Y}"
    )
    assert NOTATION.domain_clause(()) == ""


def test_unknown_sets_raise():
    with pytest.raises(KeyError, match="Unknown set 'set_unknown'"):
        NOTATION.index_symbol("set_unknown")


# Placeholders ----------------------------------------------------------------


def test_resolve_replaces_all_placeholders():
    text = (
        r"\sym{storage_level} \le \sym[h,n,y]{capacity}"
        r" + \sym[]{capacity} \sum_{\idx{set_nodes} \in \set{set_storage_technologies}}"
    )
    references = []

    resolved = NOTATION.resolve(text, on_reference=references.append)

    assert resolved == (
        r"S^{\mathrm{level}}_{h,n,y,\tilde{r}} \le K_{h,n,y}"
        r" + K \sum_{n \in \mathcal{H}^{\mathrm{stor}}}"
    )
    assert references == ["storage_level", "capacity", "capacity"]


def test_resolve_splits_explicit_subscripts_at_top_level_commas():
    text = r"\sym[h,n,y,\tilde{r}-1]{storage_level}"

    assert NOTATION.resolve(text) == (r"S^{\mathrm{level}}_{h,n,y,\tilde{r}-1}")


def test_resolve_rejects_unknown_names_and_wrong_subscript_counts():
    with pytest.raises(KeyError, match="Unknown component 'missing'"):
        NOTATION.resolve(r"\sym{missing}")
    with pytest.raises(ValueError, match="has 3 indices"):
        NOTATION.resolve(r"\sym[h]{capacity}")


def test_resolve_leaves_other_latex_alone():
    text = r"\setminus \symbol \sum_{v} x"
    assert NOTATION.resolve(text) == text


def test_referenced_components_are_unique_and_ordered():
    text = r"\sym{capacity} - \sym[]{storage_level} + \sym[h,n,y]{capacity}"
    assert notation.referenced_components(text) == ["capacity", "storage_level"]


class _LevelMax(GenericConstraint):
    name = "constraint_level_max"
    doc = "Test constraint."
    indices = ("set_storage_technologies", "set_nodes", "set_years", "set_hours")
    formulation = r"\sym{storage_level} \le \sym[h,n,y]{capacity}"

    @staticmethod
    def define(m):
        return None


def test_render_formulation_of_a_constraint_appends_the_domain():
    rendered = NOTATION.render_formulation(_LevelMax)

    assert rendered == (
        r"S^{\mathrm{level}}_{h,n,y,\tilde{r}} \le K_{h,n,y} \quad \forall "
        r"h \in \mathcal{H}^{\mathrm{stor}},\ n \in \mathcal{N},\ "
        r"y \in \mathcal{Y},\ \tilde{r} \in \widetilde{\mathcal{R}}"
    )


def test_render_formulation_of_an_expression_defines_its_symbol():
    expression = SimpleNamespace(
        name="total",
        symbol=r"C^{\mathrm{tot}}",
        indices=("set_years",),
        formulation=r"\sum_{\idx{set_nodes}} \sym[h,n,y]{capacity}",
    )

    rendered = NOTATION.render_formulation(expression)

    assert rendered == (
        r"C^{\mathrm{tot}}_{y} := \sum_{n} K_{h,n,y} \quad \forall y \in \mathcal{Y}"
    )


# Model lookups ---------------------------------------------------------------


def test_for_model_includes_domain_sets_and_structural_indices():
    sets = Notation.for_model().sets

    assert sets["set_nodes"].index_symbol == "n"
    assert sets["set_capacity_types"].index_symbol == "q"
    for index in STRUCTURAL_INDICES:
        assert sets[index.name] is index


def test_for_model_resolves_real_symbols():
    assert Notation.for_model().resolve(r"\sym{capacity}") == "K_{h,p,y}"


def test_for_model_collects_only_the_given_components():
    registry = ComponentRegistry()
    registry.add("variables", Capacity)

    notation_ = Notation.for_model(registry)

    assert set(notation_.sets) == {index.name for index in STRUCTURAL_INDICES}
    assert notation_.components == {"capacity": Capacity}


# HasSetNotation --------------------------------------------------------------


class _Parent(HasSetNotation):
    index_symbol = "h"
    set_symbol = r"\mathcal{H}"


def test_set_notation_derives_the_combined_symbol():
    assert _Parent.symbol == r"h \in \mathcal{H}"


def test_subsets_inherit_the_index_letter_unless_they_declare_one():
    class _Inherited(HasSetNotation):
        subset_of = _Parent
        set_symbol = r"\mathcal{H}^{\mathrm{stor}}"

    class _Own(HasSetNotation):
        subset_of = _Parent
        index_symbol = "g"
        set_symbol = r"\mathcal{G}"

    assert _Inherited.index_symbol == "h"
    assert _Inherited.symbol == r"h \in \mathcal{H}^{\mathrm{stor}}"
    assert _Own.index_symbol == "g"


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ({"symbol": r"h \in \mathcal{H}"}, "instead of symbol"),
        ({"set_symbol": r"\mathcal{H}"}, "must define 'index_symbol'"),
        ({"index_symbol": "h"}, "set_symbol must be a non-empty string"),
        ({"index_symbol": " ", "set_symbol": "X"}, "index_symbol must be"),
        (
            {"subset_of": object, "set_symbol": "X"},
            "subset_of must be a set class with an index_symbol",
        ),
    ],
)
def test_set_notation_rejects_invalid_declarations(body, message):
    with pytest.raises(TypeError, match=message):
        type("_Invalid", (HasSetNotation,), body)
