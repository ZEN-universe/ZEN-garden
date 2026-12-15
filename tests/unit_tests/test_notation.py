"""Tests for ``zen_garden.model.notation`` and the set notation declarations."""

from types import SimpleNamespace

import pytest

from zen_garden.model import notation
from zen_garden.model.component_types.building_blocks import HasSetNotation
from zen_garden.model.component_types.constraint import GenericConstraint
from zen_garden.model.component_types.index import STRUCTURAL_INDICES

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
    assert notation.full_symbol(CAPACITY, sets=SETS) == "K_{h,n,y}"
    assert (
        notation.full_symbol(LEVEL, sets=SETS)
        == r"S^{\mathrm{level}}_{h,n,y,\tilde{r}}"
    )
    assert notation.full_symbol(RATE, sets=SETS) == r"r^{\mathrm{disc}}"


def test_full_symbol_with_explicit_subscripts():
    assert notation.full_symbol(CAPACITY, ["h", "n", "y-1"], SETS) == "K_{h,n,y-1}"
    with pytest.raises(ValueError, match="has 3 indices"):
        notation.full_symbol(CAPACITY, ["h", "n"], SETS)


def test_domain_clause():
    assert notation.domain_clause(("set_nodes", "set_years"), SETS) == (
        r"\forall n \in \mathcal{N},\ y \in \mathcal{Y}"
    )
    assert notation.domain_clause((), SETS) == ""


def test_unknown_sets_raise():
    with pytest.raises(KeyError, match="Unknown set 'set_unknown'"):
        notation.index_symbol("set_unknown", SETS)


# Placeholders ----------------------------------------------------------------


def test_resolve_replaces_all_placeholders():
    text = (
        r"\sym{storage_level} \le \sym[h,n,y]{capacity}"
        r" + \sym[]{capacity} \sum_{\idx{set_nodes} \in \set{set_storage_technologies}}"
    )
    references = []

    resolved = notation.resolve(text, COMPONENTS, SETS, on_reference=references.append)

    assert resolved == (
        r"S^{\mathrm{level}}_{h,n,y,\tilde{r}} \le K_{h,n,y}"
        r" + K \sum_{n \in \mathcal{H}^{\mathrm{stor}}}"
    )
    assert references == ["storage_level", "capacity", "capacity"]


def test_resolve_splits_explicit_subscripts_at_top_level_commas():
    text = r"\sym[h,n,y,\tilde{r}-1]{storage_level}"

    assert notation.resolve(text, COMPONENTS, SETS) == (
        r"S^{\mathrm{level}}_{h,n,y,\tilde{r}-1}"
    )


def test_resolve_rejects_unknown_names_and_wrong_subscript_counts():
    with pytest.raises(KeyError, match="Unknown component 'missing'"):
        notation.resolve(r"\sym{missing}", COMPONENTS, SETS)
    with pytest.raises(ValueError, match="has 3 indices"):
        notation.resolve(r"\sym[h]{capacity}", COMPONENTS, SETS)


def test_resolve_leaves_other_latex_alone():
    text = r"\setminus \symbol \sum_{v} x"
    assert notation.resolve(text, COMPONENTS, SETS) == text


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
    rendered = notation.render_formulation(_LevelMax, COMPONENTS, SETS)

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

    rendered = notation.render_formulation(expression, COMPONENTS, SETS)

    assert rendered == (
        r"C^{\mathrm{tot}}_{y} := \sum_{n} K_{h,n,y} \quad \forall y \in \mathcal{Y}"
    )


# Model lookups ---------------------------------------------------------------


def test_model_sets_include_domain_sets_and_structural_indices():
    sets = notation.model_sets()

    assert sets["set_nodes"].index_symbol == "n"
    assert sets["set_capacity_types"].index_symbol == "q"
    for index in STRUCTURAL_INDICES:
        assert sets[index.name] is index


def test_model_components_resolve_real_symbols():
    assert notation.resolve(r"\sym{capacity}") == "K_{h,p,y}"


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
