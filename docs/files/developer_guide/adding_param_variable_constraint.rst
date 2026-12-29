.. _adding_elements.structure:

###################################################
Adding Sets, Parameters, Variables, and Constraints
###################################################

An optimization problem consists of sets, parameters, variables, and constraints.
Variables are the values that are optimized, i.e., decided by the optimizer.
Parameters are the fixed input values that are used in the optimization process, such as demands or specific costs.
Constraints are the rules that the solution must adhere to,
such as energy balances, capacity limits, or resource availability.
Sets are the indices that define the scope of the problem, such as locations or time periods.
Most variables, parameters, and constraints are indexed by sets, meaning they are defined for each index in the set.
Expressions are named linear combinations of variables and parameters that
constraints and the objective reuse.

Each component type is added the same way: as its own small, declarative class
in its own file, added to the list of its kind and element type. Component
files are grouped first by kind and then by element type, in
``zen_garden/model/component/<kind>/<element>/`` (e.g.
``component/constraint/carrier/``), where the folder's ``__init__.py`` holds the
list. A plugin adds its components to the model schema instead (see
:ref:`adding_elements.plugins`).

The :py:class:`ModelSchema <zen_garden.model.schema.ModelSchema>` collects all
lists, and a single :py:class:`ModelBuilder <zen_garden.model.builder.ModelBuilder>`
builds whatever the schema holds; you never subclass it. Each component's
``build`` receives the builder. Set hooks (``get_data``, ``get_combinations``)
read the model schema, the network topology and the input data from it;
formulation hooks (``define``, ``compute``, ``get_mask``, ``get_bounds``,
``should_construct``) receive the model view ``m`` (see
:ref:`adding_elements.model_view`).

All component classes share ``name`` and ``doc``. ``doc`` is one sentence; if
a class does not set it, the class docstring is used. The public ``build``
method is final: model code provides the focused
hook of each component type (``get_data``, ``get_input_data``, ``compute``,
``get_bounds``, ``get_mask``, ``define``) instead of overriding registration
logic.

Components do not list what they read. Sets, parameters, masks, variables,
expressions and constraints are built in that order, and within parameters,
masks and expressions a component that another one reads through the model
view (``m.param``, ``m.mask``, ``m.expr``) is built on that first read. The
order of the component lists therefore does not matter, and a cycle (two
expressions that read each other) fails with an error naming it, e.g.
``Cyclic expression reads: a -> b -> a``. Only sets and input parameters may
declare ``dependencies`` (see below), because they are built or loaded without
the model view.

The declarations are validated when a class is defined (a wrong declaration
fails at import time with a message naming the class), and
``tests/unit_tests/test_component_contracts.py`` checks all registered
components together: unique names and symbols, one-line ``doc``, known index
sets, masks that fit the indices, and formulations that resolve.

This section provides a guide on how to add these elements to ZEN-garden.
Generally, a component is added to the element type where it logically belongs.
For example, if you wanted to add a constraint to set a minimum import flow of a carrier,
you would add it to the carrier constraints.

.. tip::

    This guide assumes you have a good understanding of Python and the ZEN-garden framework.
    ZEN-garden already has plenty of functionalities, so check out the :ref:`mathematical_formulation.mathematical_formulation` and
    :ref:`notation.notation` for more information on how to use the existing functionalities.

.. _adding_elements.adding_sets:

Adding Sets
-----------

ZEN-garden has three kinds of index declarations:

- A **domain set** (:py:class:`GenericDomainSet
  <zen_garden.model.component.set.set.GenericDomainSet>`) has independent
  members, e.g. the nodes or the technologies. A domain set can be a subset of
  another one (``subset_of``), e.g. the storage technologies of the
  technologies.
- A **relation set** (:py:class:`GenericRelationSet
  <zen_garden.model.component.set.set.GenericRelationSet>`) stores valid
  combinations of members of several domain sets, e.g. which technology exists
  at which location. Relations make indexed components sparse.
- A **structural index** (:py:class:`GenericIndex
  <zen_garden.model.component.index.GenericIndex>`) names a dimension
  that is not a set of the input data, e.g. the construction time steps.

A domain set declares:

- ``name``: the name of the set, which should be unique and start with ``set_``.
- ``index_symbol`` and ``set_symbol``: the LaTeX of its index letter and of the
  set, e.g. ``h`` and ``\mathcal{H}``. The notation tables show
  :math:`h \in \mathcal{H}`, and the subscripts of all components indexed by
  the set are generated from ``index_symbol``. A subset uses the letter of its
  parent set.
- ``doc``: one sentence describing the set.
- ``subset_of``: an optional parent domain whose relations can be reused.
- ``get_data(cls, builder)``: a classmethod that returns the members of the set
  as a one-dimensional iterable. ``builder`` gives ``model_schema``,
  ``network_topology``, ``input_data``, ``horizon_state``, ``time_steps``, the
  set registry ``optimization_model.sets`` and ``owner_of(cls)``, the element type that the
  set belongs to.

A relation set declares ``name``, ``doc``, ``dimensions``, and
``get_combinations()``. The ``dimensions`` are domain-set classes.
``apply_by_default`` controls whether the relation restricts the indices of
components by default (see :ref:`adding_elements.restricting`).

The class is added to the set list of the element type, e.g.
:py:data:`CONVERSION_TECHNOLOGY_SETS <zen_garden.model.component.set.conversion_technology.CONVERSION_TECHNOLOGY_SETS>`
in ``zen_garden/model/component/set/conversion_technology/__init__.py``.

The same list contains both declaration types. Construction
partitions it into domains and relations, so declaration order does not control
execution. For example:

.. code-block:: python

    # zen_garden/model/component/set/energy_system/set_technologies.py
    class SetTechnologies(GenericDomainSet):
        name = "set_technologies"
        index_symbol = r"h"
        set_symbol = r"\mathcal{H}"
        doc = "Set of technologies."

        @classmethod
        def get_data(cls, builder):
            return builder.model_schema.set_technologies

.. code-block:: python

    # zen_garden/model/component/set/technology/relation_technology_reference_carrier.py
    class RelationTechnologyReferenceCarrier(GenericRelationSet):
        name = "relation_technology_reference_carrier"
        doc = "Reference carrier used by each technology."
        dimensions = (SetTechnologies, SetCarriers)
        apply_by_default = False

        @classmethod
        def get_combinations(cls, builder):
            return cls.pairs(builder.input_data.reference_carrier)

The registry stores independent labels as domains and cross-domain membership
as named relations. Use ``m.sets.project_relation`` for semantic selections and
``m.relation`` for aligned expression construction. For example, directed
network topology uses separate ``relation_edge_start_node`` and
``relation_edge_end_node`` relations rather than a dictionary-backed
``set_nodes_on_edges`` model domain. Relations used only for lookup declare
``apply_by_default=False`` so they do not restrict unrelated component indices.

Numerical or horizon-dependent eligibility, such as active investment vintages,
is not a structural relation. Represent it as a derived mapping or a mask
instead.

.. _adding_elements.adding_parameters:

Adding Parameters
-----------------

A parameter is a class that inherits from one of two classes:

- :py:class:`InputParameter <zen_garden.model.component.parameter.parameter.InputParameter>`
  for a parameter read from the input data (the common case), or
- :py:class:`DerivedParameter <zen_garden.model.component.parameter.parameter.DerivedParameter>`
  for a parameter computed during model construction from the configuration
  or from other parameters (see :ref:`adding_elements.derived_parameters`).

Both share the base class
:py:class:`GenericParameter <zen_garden.model.component.parameter.parameter.GenericParameter>`
and declare:

- ``name``: the name of the parameter, matched against the parameter names used
  in the ``attributes.yaml``/``.csv`` input files (see :ref:`input_structure.attribute_files`).
- ``symbol``: the base symbol, e.g. ``d`` or ``\kappa^{\mathrm{cap}}``, without
  subscripts (see :ref:`adding_elements.notation`).
- ``indices``: the set classes that the parameter is indexed by in the
  optimization model, e.g. ``(SetCarriers, SetNodes)``. The classes are
  imported from the set package of their element, such as
  ``zen_garden.model.component.set.energy_system``; the structural indices (e.g.
  ``SetConstructionTimeSteps``) come from
  ``zen_garden.model.component.index``. When the class is created,
  ``indices`` becomes the tuple of set names. Set names given as strings
  still work but raise a ``DeprecationWarning``.
- ``doc``: one sentence describing the parameter.
- ``unit_category``: a dictionary with the unit-dimensionality categories of the
  parameter and their power (``+1`` or ``-1``), used for unit conversion and
  validation (see :ref:`t_units.t_units`). For example ``{"energy_quantity": 1}``
  means the parameter is in energy-quantity units (e.g., MWh, m^3, kg). What is
  predefined is how the unit dimensionalities build the parameter unit, not the
  concrete unit itself, which comes from the input data.
- ``dependencies`` (input parameters only): an optional tuple of other
  ``InputParameter`` classes whose values ``get_input_data`` reads from
  ``loader.values``, so that they are loaded first (e.g. ``DepreciationTime`` defaults to
  the ``Lifetime``).
- ``default_value`` and ``default_unit`` (input parameters only): optional
  metadata used together when an input may be omitted. ``default_unit`` names
  a parameter whose unit is reused.
- ``time_series`` (input parameters only): set to ``True`` if the parameter is
  hourly resolved, so it is routed through time series aggregation instead of
  being read as a plain value.

For an hourly parameter that is read directly from the input data, this is the
entire class:

.. code-block:: python

    # zen_garden/model/component/parameter/carrier/demand.py
    from zen_garden.model.component.set.energy_system import (
        SetCarriers,
        SetNodes,
        SetRepresentativeHours,
        SetYears,
    )
    from zen_garden.model.component.parameter.parameter import InputParameter


    class Demand(InputParameter):
        """Parameter which specifies the carrier demand."""

        name = "demand"
        symbol = r"d"
        indices = (
            SetCarriers,
            SetNodes,
            SetYears,
            SetRepresentativeHours,
        )
        doc = "Parameter which specifies the carrier demand."
        unit_category = {"energy_quantity": 1, "time": -1}
        time_series = True

Hourly input files remain indexed by ``set_hours``. For a ``time_series``
parameter, preprocessing converts that input index into the separate
``set_years`` and ``set_representative_hours`` model indices declared above.
The other input indices are the model indices without the element's own set,
with ``set_location`` read as the element's location type (``set_nodes`` or
``set_edges``) and a set that declares an ``input_index`` read under that name
(e.g. ``SetExistingCapacityIds`` as ``set_technologies_existing``).
``input_indices`` overrides this.

The class is added to the parameter list of the element type, e.g.
:py:data:`CARRIER_PARAMETERS <zen_garden.model.component.parameter.carrier.CARRIER_PARAMETERS>`
in ``zen_garden/model/component/parameter/carrier/__init__.py``. The list decides
from which input folders the parameter is read: a carrier parameter from the
folder of every carrier, a technology parameter from the folder of every
conversion, storage and transport technology, and an energy-system parameter
from ``energy_system``. The first index of a carrier or technology parameter is
the set of these elements.

Every scalar or array used as a mathematical coefficient must have a registered
``GenericParameter`` specification. Build switches remain configuration, while
index sets, predecessor relationships, and other index mappings remain
structural metadata.

The final base-class ``build`` method registers the parameter. Most input
parameters need no methods: the defaults read the named input and collect its
stored values. Override ``get_input_data(loader) -> ParameterInputData | None``
to control preprocessing: return the raw values and units of one element
(``ParameterInputData`` contains exactly ``values`` and ``units``), or ``None``
if the values are stored otherwise, e.g. by the time-series aggregation.
``loader`` is the
:py:class:`ElementDataLoader <zen_garden.input.element_data_loader.ElementDataLoader>`
of the element: ``loader.extract_input_data(...)`` reads an input file,
``loader.attribute_dict`` is the attributes file, ``loader.values["lifetime"]``
is a parameter in ``dependencies``, and ``loader.units``, ``loader.config``,
``loader.location_type`` and ``loader.element.name`` give the units, the
configuration, the type of location and the name of the element.

.. _adding_elements.derived_parameters:

Derived parameters
^^^^^^^^^^^^^^^^^^

A parameter computed from the configuration or from other parameters inherits
from ``DerivedParameter`` and defines ``compute(m)``, a ``@staticmethod`` that
receives the model view ``m`` (see :ref:`adding_elements.model_view`) and
returns an ``xarray.DataArray`` over ``indices`` (or a number for a scalar
parameter). ``m.param`` builds a parameter it reads first if needed. A derived
parameter has no input data.

.. code-block:: python

    # zen_garden/model/component/parameter/technology/existing_capex.py
    class ExistingCapex(DerivedParameter):
        """Outstanding capex of existing capacity still available at each year."""

        name = "existing_capex"
        symbol = r"k^{\mathrm{existing,capex}}"
        indices = (SetTechnologies, SetLocation, SetYears)
        doc = "Overnight capital cost associated with existing capacity."
        unit_category = {"money": 1}

        @staticmethod
        def compute(m):
            return compute_existing_quantity(m, CapexCapacityExisting)

Handling new and renamed parameters
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

If you change the name of an existing parameter, document that in
:py:data:`PARAMETER_CHANGE_LOG <zen_garden.input.element_data_loader.PARAMETER_CHANGE_LOG>`.
This allows existing datasets to continue using the old name.

The keys of ``PARAMETER_CHANGE_LOG`` are always the new, current parameter name.
Add the new name as the key and the old name as the value. The code will then
search for the old name in the input data and use the new name in the optimization.

.. code-block:: python

    PARAMETER_CHANGE_LOG = {
        "updated_name": "outdated_name",
        # other parameters...
    }

For a new parameter that is missing from existing datasets, define
``default_value`` (only ``0``, ``1``, or ``"inf"`` are allowed) and
``default_unit`` on its :py:class:`InputParameter
<zen_garden.model.component.parameter.parameter.InputParameter>` subclass.
``default_unit`` names an existing parameter whose input unit should be reused.

.. code-block:: python

    class NewParameter(InputParameter):
        # other parameter metadata...
        default_value = 0
        default_unit = "existing_parameter_name_with_same_unit"

In every major release, the log file is cleared, so users must update their input data
accordingly.

.. _adding_elements.adding_variables:

Adding Variables
----------------

A variable is a class that inherits from
:py:class:`GenericVariable <zen_garden.model.component.variable.variable.GenericVariable>`
and declares:

- ``name``: the name of the variable.
- ``symbol``: the base symbol without subscripts, e.g. ``F^{\mathrm{imp}}``.
- ``indices``: the sets that the variable is indexed by.
- ``doc``: one sentence describing the variable.
- ``unit_category``: a dictionary that defines the unit of the variable, in the
  same form as for parameters (see :ref:`adding_elements.adding_parameters`).
  This lets ZEN-garden infer the unit of the variable from the unit categories
  of the parameters.
- ``variable_type``: ``"continuous"`` (the default), ``"binary"``, or
  ``"integer"``.
- ``lower`` and ``upper``: optional constant bounds; ``None`` (the default)
  means unbounded, e.g. ``lower = 0.0`` for a non-negative variable.
- ``get_bounds(cls, m)``: an optional classmethod for bounds that depend on
  model data. It returns ``(lower, upper)``, each ``None``, a number, or an
  ``xarray.DataArray`` over some or all of the indices (broadcast over the
  others). For example, a flow bounded by the capacity returns
  ``capacity.lower, capacity.upper`` with
  ``capacity = m.var(Capacity, restrict=True)``. Write it vectorized; there
  is no per-index callback.
- ``masks`` and ``mask_default_value``: an optional tuple of
  :py:class:`GenericMask <zen_garden.model.component.mask.mask.GenericMask>`
  subclasses (see :ref:`adding_elements.restricting`) and the value that
  masked-out entries take when the variable is used in an expression.

.. code-block:: python

    # zen_garden/model/component/variable/carrier/flow_import.py
    class FlowImport(GenericVariable):
        """Variable for import flow."""

        name = "flow_import"
        symbol = r"F^{\mathrm{imp}}"
        indices = (
            SetCarriers,
            SetNodes,
            SetYears,
            SetRepresentativeHours,
        )
        doc = "Node- and time-dependent carrier import from the grid."
        unit_category = {"energy_quantity": 1, "time": -1}
        lower = 0.0

The class is added to the variable list of the element type, e.g.
:py:data:`CARRIER_VARIABLES <zen_garden.model.component.variable.carrier.CARRIER_VARIABLES>`
in ``zen_garden/model/component/variable/carrier/__init__.py``.

The base class's ``build`` classmethod resolves ``indices`` into canonical
domain combinations and a structural mask through the model's set registry (for
a single set, use a one-item tuple such as ``indices = (SetYears,)``), then
registers the variable in the variable registry
(``optimization_model.variables.add_variable()``).

.. tip::

    Binary and integer variables use ``variable_type = "binary"`` or
    ``variable_type = "integer"``, respectively.
    Compare for example the ``TechnologyInstallation`` variable in
    ``zen_garden/model/component/variable/technology/technology_installation.py``.

The notation page uses ``.. model-component-table::`` with ``sets``,
``parameters``, ``variables`` or ``expressions`` as its argument. The directive
reads the registered component classes directly, so updating ``symbol``,
``doc``, ``indices``, or ``unit_category`` updates the published table
automatically.

.. _adding_elements.adding_constraints:

Adding Constraints
------------------

A constraint is a class that inherits from
:py:class:`GenericConstraint <zen_garden.model.component.constraint.constraint.GenericConstraint>`.
It declares a unique ``name`` (starting with ``constraint_``), its ``indices``,
optional ``masks``, its mathematical ``formulation``, and a ``define(m)`` hook
that returns the constraint. The class is added to the constraint
list of the element type, e.g. :py:data:`CARRIER_CONSTRAINTS
<zen_garden.model.component.constraint.carrier.CARRIER_CONSTRAINTS>` in
``zen_garden/model/component/constraint/carrier/__init__.py``.

.. code-block:: python

    # zen_garden/model/component/constraint/storage_technology/storage_level_max_constraint.py
    class StorageLevelMaxConstraint(GenericConstraint):
        """Limit the storage level to the installed energy capacity."""

        name = "constraint_storage_level_max"
        indices = (
            SetStorageTechnologies,
            SetNodes,
            SetYears,
            SetRepresentativeHoursStorage,
        )
        masks = (StorageStateMask,)
        formulation = r"\sym{storage_level} \le \sym{capacity_energy}"

        @staticmethod
        def define(m):
            return m.var(StorageLevel) <= m.var(CapacityEnergy)

``define`` is a ``staticmethod`` that receives the model view ``m``
(:py:class:`ModelView <zen_garden.model.model_view.ModelView>`) and returns the
comparison of a left-hand and a right-hand side (``<=``, ``>=`` or ``==``). The
final ``build`` method then

1. skips the constraint if one of its index sets is empty or
   ``should_construct`` returns ``False``,
2. checks that the components read in ``define`` are exactly those referenced
   in ``formulation`` (see :ref:`adding_elements.formulation`),
3. applies the masks and drops rows with an infinite right-hand side,
4. checks that the dimensions of the result match ``indices`` exactly, and
5. registers the constraint.

How to write the algebra itself (selecting, aligning, summing, combining) is
described in the constraint guide :ref:`linopy.linopy`.

``should_construct(cls, m)`` is an optional classmethod for a
side-effect-free applicability check that depends on the configuration or the
data, e.g. "only if a carbon budget is given". It receives the model view
``m`` too (``m.param(X)``, ``m.config``, …); its reads are not compared with
the formulation. An empty index set does not need
it: it already skips the constraint. Conditions that select different
mathematical branches belong in ``define``, not in a mask.

.. _adding_elements.model_view:

The model view ``m``
^^^^^^^^^^^^^^^^^^^^

``m`` gives read access to everything a formulation needs, with clear error
messages when a component is not available:

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Call
     - Returns
   * - ``m.var(X)``
     - The variable ``X`` (a class or its name).
   * - ``m.param(X)``
     - The values of parameter ``X`` as an ``xarray.DataArray``.
   * - ``m.expr(X)``
     - The expression ``X``. ``m.expr(X, default=0)`` returns ``0`` if ``X``
       was skipped (empty index set or ``should_construct``); without
       ``default``, a skipped expression raises.
   * - ``m.var(X, restrict=True)``
     - ``X`` restricted to the caller's indices: a dimension of ``X`` for which
       the caller has a subset (e.g. ``set_technologies`` and
       ``set_storage_technologies``) is selected to the subset and renamed. It
       raises if two of the caller's indices are subsets of the same dimension.
       Also for ``m.param`` and ``m.expr``.
   * - ``m.mask(X)``, ``m.relation(R)``
     - A built mask; the Boolean mask of a relation set.
   * - ``m.sets[SetX]``
     - The members of a set; ``m.sets`` is the set registry.
   * - ``m.config``, ``m.time_steps``
     - The configuration and the time-step mappings.
   * - ``m.input_data``
     - The input data, for the rare hook that needs more than the components;
       not recorded as a read.
   * - ``m.template(X)``
     - Zeros on the coordinates of variable ``X``, for broadcasting only.

Shared helper functions, such as ``diffusion_rate(m)`` in
``zen_garden/model/component/helper/technology/diffusion.py``, take ``m`` as well, so the
components they read are recorded for the formulation check. Because
``should_construct`` also receives ``m``, the same helpers serve both hooks.

.. _adding_elements.formulation:

The formulation
^^^^^^^^^^^^^^^

``formulation`` is the mathematical formulation in LaTeX (a raw string). It is
the source of truth of the documentation: the ``component_formulation``
directive renders it on the :ref:`mathematical_formulation.mathematical_formulation`
page, and nothing else needs to be written by hand. Components are referenced
by name with placeholders, which are resolved from the component declarations:

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Placeholder
     - Renders as
   * - ``\sym{capacity}``
     - The symbol of ``capacity`` with subscripts generated from its indices,
       e.g. :math:`K_{h,p,y}`.
   * - ``\sym[h,n,y-1]{capacity}``
     - The symbol with explicit subscripts, e.g. for a previous year or when
       the caller uses a subset index.
   * - ``\sym[]{capacity}``
     - The symbol without subscripts.
   * - ``\idx{set_nodes}``, ``\set{set_nodes}``
     - The index letter :math:`n` and the set :math:`\mathcal{N}`.

A constraint renders as ``<formulation> \quad \forall <domain>`` and an
expression as ``<symbol> := <formulation> \quad \forall <domain>``. The domain
is generated from ``indices``; do not write it. Write the natural mathematical
form, e.g. :math:`F \le \ell K`, even if the code builds ``ℓK - F >= 0``.

When the component is built, ``build`` compares the components read through
``m`` (``m.var``, ``m.param``, ``m.expr``, also inside helpers) with the
``\sym{...}`` references of the formulation. Both sets must be equal, otherwise
``build`` raises a ``ValueError`` that lists the differences. So the
documented formulation cannot drift away from the code. A read that is only
needed for a shape uses ``m.template(X)``. If a term is optional, read it with
``m.expr(X, default=0)``: the read is recorded even when ``X`` was skipped.

Check the rendering with:

.. code-block:: python

    from zen_garden.utils.notation import Notation
    print(Notation.for_model().render_formulation(StorageLevelMaxConstraint))

.. _adding_elements.notation:

Notation conventions
^^^^^^^^^^^^^^^^^^^^

- Parameters use lower-case letters, variables and expressions upper-case
  letters. Typical base letters: :math:`F` hourly flows, :math:`K` and
  :math:`E` power and energy capacity, :math:`\Delta K` capacity additions,
  :math:`M` emissions, :math:`C` costs, :math:`I` overnight investment cost,
  :math:`z` binary variables.
- ``symbol`` is the base symbol only. Subscripts are generated from
  ``indices``; a symbol of an indexed component must not contain subscripts.
- Superscripts are ``\mathrm{word,word}`` with words from
  ``zen_garden.utils.notation.ABBREVIATIONS``. Add a new word there with its
  meaning.
- Full symbols (base symbol and superscript) are unique across all components.
- Every set declares its index letter; subsets share the letter of the parent
  set. Letters are unique across set families, and a component never uses the
  same letter twice.

The contract test checks all of these rules.

.. _adding_elements.restricting:

Restricting where a component exists
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A component is indexed by the full product of its index sets unless something
makes it sparse. Choose the mechanism by what decides the sparsity:

.. list-table::
   :header-rows: 1
   :widths: 25 40 35

   * - Mechanism
     - Use when
     - Example
   * - Subset index
     - The component exists for a subset of a domain (a subset declared with
       ``subset_of``).
     - ``indices = (SetStorageTechnologies, ...)``
   * - Relation set (default)
     - A structural combination of domain members is valid or not; it applies
       to every variable and parameter on these dimensions unless
       ``apply_by_default = False``.
     - ``RelationTechnologyLocation``: technologies only at their locations.
   * - ``index_relations`` / ``exclude_relations``
     - A component needs a relation that is not applied by default, or must
       not use a default relation. Constraints apply no default relations;
       their ``index_relations`` add some explicitly.
     - ``index_relations = (RelationTechnologyReferenceCarrier,)``
   * - Mask (``masks``)
     - The sparsity depends on parameter data or the configuration, e.g. a
       technology without capacity cannot operate.
     - ``masks = (PowerOperationMask,)``
   * - ``should_construct``
     - The whole component is switched on or off by the configuration or data.
     - Only build the budget constraint if a budget is given.
   * - ``.where(...)`` in ``define``
     - A condition selects between branches of one equation, not where the
       component exists.
     - Set the right-hand side to zero where a price is infinite.

Masks are reusable :py:class:`GenericMask
<zen_garden.model.component.mask.mask.GenericMask>` classes:

.. code-block:: python

    class PowerOperationMask(GenericMask):
        name = "power_operation"
        indices = (
            SetTechnologies,
            SetLocation,
            SetYears,
            SetRepresentativeHours,
        )

        @classmethod
        def get_mask(cls, m):
            capacity = m.mask(CapacityAvailableMask)
            representative_hours = list(m.sets[SetRepresentativeHours])
            return capacity.expand_dims(
                {"set_representative_hours": representative_hours}, axis=-1
            )

Masks are built after all parameters and before variables; ``m.mask(X)``
builds mask ``X`` first if needed. A tuple of masks is combined with logical
AND; implement intentional
OR logic inside a named composite mask. Masks may depend on sets, parameters,
configuration, time mappings, and other masks, but not on variables or
constraints. Masks use the canonical ``set_technologies`` and ``set_location``
dimensions; the ``MaskRegistry`` projects them onto technology subsets and
nodes or edges, and broadcasts them across additional dimensions such as
carriers. Every mask lives in its own module in the ``masks`` package of the
element that owns it; specialized elements may use masks of their parent
element, but not the other way round.

.. _adding_elements.adding_expressions:

Reusable Expressions
--------------------

Algebra reused by constraints or objectives, and logically independent parts of
a complicated equation, should be a named :py:class:`GenericExpression
<zen_garden.model.component.expression.expression.GenericExpression>` in the owning
element's ``expressions`` package. An expression is declared like a
constraint, with a ``symbol`` and a ``unit_category`` in addition:

.. code-block:: python

    # zen_garden/model/component/expression/transport_technology/flow_transport_loss.py
    class FlowTransportLoss(GenericExpression):
        """Hourly carrier flow lost along a transport edge."""

        name = "flow_transport_loss"
        symbol = r"F^{\mathrm{loss}}"
        unit_category = {"energy_quantity": 1, "time": -1}
        indices = (
            SetTransportTechnologies,
            SetEdges,
            SetYears,
            SetRepresentativeHours,
        )
        masks = (PowerOperationMask, FiniteTransportRouteMask)
        mask_default_value = 0.0
        formulation = r"\sym{transport_loss_factor} \, \sym{flow_transport}"

        @staticmethod
        def define(m):
            return m.param(TransportLossFactor) * m.var(FlowTransport)

It renders as

.. math::

    F^{\mathrm{loss}}_{h,e,y,r} := \lambda^{\mathrm{trans}}_{h,e} \,
    F^{\mathrm{trans}}_{h,e,y,r} \quad \forall h \in \mathcal{H}^{\mathrm{trans}},\
    e \in \mathcal{E},\ y \in \mathcal{Y},\ r \in \mathcal{R}_{y}

List the class in the owning element's ``*_EXPRESSIONS`` registry, in any
position: ``m.expr(X)`` builds expression ``X`` on first read, also across
element packages. Construction rejects duplicate names and expressions that
read each other in a cycle. ``indices`` lists the returned dimensions
and omits Linopy's internal ``_term`` dimension; the final ``build`` method
verifies this declaration. An expression whose index set is empty is skipped
and other components read it with ``m.expr(X, default=0)``.

A module contains one component class, and a constraint class returns one
relation. Related equations use separate modules and share expressions or
helper functions that take ``m``. Selecting different formulations through a
helper argument is not reuse; write two components instead.

.. _adding_elements.plugins:

Adding components in a plugin
-----------------------------

A plugin does not change the lists in ``zen_garden/model/component/``. It adds
its components to the ``ModelSchema`` that it receives with the event
``after_model_schema_creation``:

.. code-block:: python

    from zen_garden import ConfigBase, Event, EventPublisher, ModelSchema


    class Config(ConfigBase):
        include_constraint: bool = True


    @EventPublisher.register(Event.after_model_schema_creation)
    def add_components(model_schema: ModelSchema) -> None:
        config = model_schema.config.plugins["my_plugin"]
        if config["include_constraint"]:
            model_schema.add_parameter(NewParameter)
            model_schema.add_variable(NewVariable)
            model_schema.add_constraint(NewConstraint)

``add_set`` and ``add_expression`` work the same way. The components are only
added to this model: other runs in the same Python process are not affected.

Every component belongs to an element type, its *owner*. For a parameter, the
owner decides from which input folders it is read. By default, the owner follows
from the first index:

- ``(SetTechnologies, SetYears)``: the technologies. The parameter is read from
  the folder of every conversion, storage and transport technology.
- ``(SetStorageTechnologies, SetNodes)``: the storage technologies only.
- ``(SetNodes,)`` or ``()``: the energy system. The parameter is read from the
  ``energy_system`` folder.
- ``(SetNodes, SetTechnologies)``: an error for an input parameter. Declare
  ``SetTechnologies`` first if the values are in the technology folders.

For all other components, the owner only matters for retrofitting: components of
``SetRetrofittingTechnologies`` are skipped if no retrofitting technology is
configured. If the first index does not give the right owner, pass it
explicitly:

.. code-block:: python

    model_schema.add_expression(
        RetrofitExpression, owner=SetRetrofittingTechnologies
    )
    model_schema.add_parameter(
        NodeTechnologyParameter, owner="energy_system"
    )

.. note::

    Up to ZEN-garden v3, plugins appended their components to the lists
    ``own_parameters``, ``parameters``, ``variables`` and ``constraints`` of an
    element class such as ``Technology``. The element classes in
    ``zen_garden/model/element/`` no longer exist. The type of an element is now
    given by its set, e.g. ``SetTechnologies``, and its data is in
    ``m.input_data``. ``get_input_data`` of a parameter receives the loader of an
    element instead of the element.
