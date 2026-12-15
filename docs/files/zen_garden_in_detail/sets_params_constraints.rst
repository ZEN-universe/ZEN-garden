.. _notation.notation:

####################################
Notation
####################################

This page defines the mathematical notation used throughout ZEN-garden. The
tables are generated from the declarative model component classes, which are
the source of truth for component names, symbols, dimensions, descriptions,
and unit categories. Entries are listed alphabetically by their mathematical
symbols.

.. raw:: html

   <style>
   #notation table.docutils {
       font-size: 0.82rem;
   }
   </style>

**Naming conventions.** Code names use ``snake_case`` and set names begin with
``set_``. Mathematical sets use calligraphic uppercase letters, parameters use
lowercase letters, and variables and expressions use uppercase letters.
Superscripts describe roles or types and use a fixed list of abbreviations
(``zen_garden.model.notation.ABBREVIATIONS``). Subscripts are generated from the
indices of each component: every set declares its index letter, e.g.
:math:`n \in \mathcal{N}`, and subsets share the letter of their parent set,
e.g. :math:`h \in \mathcal{H}^{\mathrm{stor}}`.

.. _notation.sets:

Sets
====

.. model-component-table:: sets

.. _notation.parameters:

Parameters
==========

.. model-component-table:: parameters

.. _notation.variables:

Variables
=========

.. model-component-table:: variables

.. _notation.expressions:

Expressions
===========

Expressions are named linear combinations of variables and parameters that
constraints and the objective reuse. An expression without a symbol is shown
with a dash.

.. model-component-table:: expressions
