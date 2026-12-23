.. _linopy.linopy:

#############################
Writing constraints in Linopy
#############################

ZEN-garden uses the `Linopy <https://linopy.readthedocs.io/en/latest/>`_ package
to build the optimization problem. In comparison to other packages, such as
`Pyomo <https://www.pyomo.org/>`_, Linopy reduces model construction time by
using vectorized constraint formulations. While this significantly speeds up the
model construction, the vectorization of complex constraints is not always
intuitive and straightforward.

.. note::

    In Linopy, vectorization is fast and individual data lookups (``for-loops``,
    ``.loc``, etc.) are incredibly slow. This should be avoided at all cost.

This guide shows how to write the ``define(m)`` hook of a constraint or an
expression. The declaration of the class (``name``, ``indices``, ``masks``,
``formulation``) is described in :ref:`adding_elements.adding_constraints`.
Linopy uses `xarray <https://docs.xarray.dev/en/stable/>`_, so many of the
presented concepts involve the manipulation of ``xarray`` objects. ZEN-garden
hides the most common of them behind the model view ``m`` and the helpers in
``zen_garden.model.component.algebra``.


General structure of constraints
--------------------------------

Our constraints are always set up in the same way:

1. Each constraint is its own class in its own module, e.g.
   ``NodalEnergyBalanceConstraint`` in
   ``zen_garden/model/component/constraint/carrier/nodal_energy_balance_constraint.py``.
   The class inherits from
   :py:class:`GenericConstraint <zen_garden.model.component.constraint.constraint.GenericConstraint>`
   and is listed in the element's constraint list, e.g. ``CARRIER_CONSTRAINTS``
   (see :ref:`adding_elements.adding_constraints`).
2. The class name is descriptive and ends in ``Constraint``. Its docstring is
   one sentence saying what the constraint does.
3. ``formulation`` holds the mathematical formulation in LaTeX with
   placeholders such as ``\sym{capacity}``; the documentation is rendered from
   it (see :ref:`adding_elements.formulation`).
4. ``define(m)`` reads variables, parameters and expressions through ``m``
   and returns ``lhs <= rhs`` (or ``>=``, ``==``). The components it reads must
   be exactly those referenced in ``formulation``; ``build`` checks this.
5. Reused or independently meaningful algebra belongs in a named
   ``GenericExpression``. Keep a term local when it is short and specific to one
   constraint.

.. code-block:: python

    class CapacityFactorTransportConstraint(GenericConstraint):
        """Limit the transport flow to the installed capacity times the maximum load."""

        name = "constraint_capacity_factor_transport"
        indices = (
            SetTransportTechnologies,
            SetEdges,
            SetYears,
            SetRepresentativeHours,
        )
        masks = (PowerOperationMask, FiniteTransportRouteMask)
        formulation = (
            r"\sym{flow_transport} \le \sym[h,e,y,r]{max_load} \, \sym[h,e,y]{capacity}"
        )

        @staticmethod
        def define(m):
            available = m.param(MaxLoad, restrict=True) * m.var(Capacity, restrict=True)
            return available - m.var(FlowTransport) >= 0

The rendered formulation is

.. math::

    F^{\mathrm{trans}}_{h,e,y,r} \le \ell^{\mathrm{max}}_{h,e,y,r} \, K_{h,e,y}
    \quad \forall h \in \mathcal{H}^{\mathrm{trans}},\ e \in \mathcal{E},\
    y \in \mathcal{Y},\ r \in \mathcal{R}_{y}


Constraints with same dimensionality
------------------------------------

The easiest constraints to write are those that have the same dimensionality on
both sides of the equation. For example, let's say we want to limit the
``shed_demand`` by the ``demand``. Let's look at the dimensionality:

.. code-block::

    m.var(ShedDemand):

    Variable (set_carriers: 2, set_nodes: 2, set_years: 1,
              set_representative_hours: 2)
    ---------------------------------------------------------------------
    [heat, CH, 0, 0]: shed_demand[heat, CH, 0, 0] ∈ [0, inf]
    [heat, CH, 0, 1]: shed_demand[heat, CH, 0, 1] ∈ [0, inf]
    ...

    m.param(Demand):

    <xarray.DataArray (set_carriers: 2, set_nodes: 2, set_years: 1,
                      set_representative_hours: 2)> Size: 64B
    array([[[[ 10.,  10.]],
            [[100., 100.]]],
           [[[  0.,   0.]],
            [[  0.,   0.]]]])
    Coordinates:
      * set_carriers              (set_carriers) <U11 88B 'heat' 'natural_gas'
      * set_nodes                 (set_nodes) <U2 16B 'CH' 'DE'
      * set_years                 (set_years) int64 8B 0
      * set_representative_hours  (set_representative_hours) int64 16B 0 1

We can see that the ``shed_demand`` and the ``demand`` have the same
dimensionality, as they are defined for 2 carriers ('heat' and 'natural_gas')
in 2 nodes ('CH' and 'DE'), one year, and 2 representative hours (0 and 1).

We can now write the constraint as follows:

.. code-block:: python

    formulation = r"\sym{shed_demand} \le \sym{demand}"

    @staticmethod
    def define(m):
        return m.var(ShedDemand) <= m.param(Demand)

Masking
-------
If we look at the actual constraint that limits ``shed_demand``
(:py:class:`LimitShedDemandConstraint <zen_garden.model.component.constraint.carrier.limit_shed_demand_constraint.LimitShedDemandConstraint>`),
we see that we actually want to add another condition, which is that
``shed_demand = 0`` if the ``price_shed_demand`` is ``np.inf``. We can achieve
this by masking the ``demand`` parameter for the corresponding carriers:

.. code-block:: python

    @staticmethod
    def define(m):
        sheddable = m.param(PriceShedDemand) != np.inf
        return m.var(ShedDemand) <= m.param(Demand).where(sheddable, 0.0)

This sets the right-hand side, and thereby ``shed_demand``, to 0 if the
``price_shed_demand`` is ``np.inf``. The formulation states the case
distinction with ``\text{...}``.

Analogously, we can mask variables or entire expressions. Let's say
(hypothetically - this is not a real constraint) that we only want to formulate
the constraint for those ``carriers`` that have a ``price_shed_demand != 0``:

.. code-block:: python

    price = m.param(PriceShedDemand)
    lhs = m.var(ShedDemand).where(price != 0)
    rhs = m.param(Demand).where(price != np.inf, 0.0)
    return lhs <= rhs

Masks are boolean arrays and therefore substitute ``if-statements``. A
condition that decides *where the constraint exists* at all, independent of
the branch of the equation, is better declared as a reusable mask in
``masks`` (see :ref:`adding_elements.restricting`).


Broadcasting
------------

An important concept in ``xarray`` is broadcasting.
Briefly said, broadcasting is the process of making arrays with different shapes
compatible for arithmetic operations. Much broadcasting is done implicitly: in
the example above, the ``price_shed_demand`` has only one dimension,
``set_carriers``, while the ``shed_demand`` has four dimensions:

.. code-block::

    m.param(PriceShedDemand):

    <xarray.DataArray (set_carriers: 2)> Size: 16B
    array([inf, inf])
    Coordinates:
      * set_carriers  (set_carriers) <U11 88B 'heat' 'natural_gas'

Therefore, the mask also has only one dimension. When we use the ``where``
method, the mask is automatically broadcast to the shape of the
``shed_demand``.

The explicit year and representative-hour dimensions make annual sums direct.
We multiply the hourly carrier cost by the year-specific weight of each
representative hour; ``xarray`` and Linopy align the shared ``set_years`` and
``set_representative_hours`` dimensions automatically:

.. code-block:: python

    weighted_cost = m.expr(CostCarrier) * m.param(WeightRepresentativeHours)

.. code-block::

    m.param(WeightRepresentativeHours):

    <xarray.DataArray (set_years: 1, set_representative_hours: 2)> Size: 16B
    array([[1., 1.]])
    Coordinates:
      * set_years     (set_years) int64 8B 0
      * set_representative_hours  (set_representative_hours) int32 8B 0 1

The resulting ``weighted_cost`` has the dimensions ``set_carriers``,
``set_nodes``, ``set_years``, and ``set_representative_hours``.


Summing over dimensions
-----------------------

We can now sum over the representative hours, nodes, and carriers while
retaining the explicit year dimension:

.. code-block:: python

    annual_cost = weighted_cost.sum(
        ["set_carriers", "set_nodes", "set_representative_hours"]
    )

The result has the shape ``(set_years: 1)``. In the formulation, write the sum
with the index letters, e.g.
``\sum_{\idx{set_carriers}, \idx{set_nodes}, \idx{set_representative_hours}}``.
Broadcasting and summing over dimensions is a powerful tool to manipulate the
dimensionality of variables and parameters. In many situations it can
substitute ``for-loops``.


Subsets: ``restrict=True``
--------------------------

Broadcasting works on the names of the dimensions. The variable ``capacity`` is
defined for all ``set_technologies`` and ``set_location``, whereas
``storage_level`` is only defined for ``set_storage_technologies`` and
``set_nodes``. A constraint over storage technologies at nodes needs the
capacity on these subsets, with the subset dimension names:

.. code-block:: python

    capacity = m.var(Capacity, restrict=True)

``restrict=True`` does this for every dimension of the component: a dimension
the caller also has is selected to the caller's members; a dimension for which
exactly one of the caller's indices is a subset (``set_technologies`` and
``set_storage_technologies``) is selected to the subset members and renamed to
the subset. It raises if two of the caller's indices are subsets of the same
dimension; then select and rename explicitly:

.. code-block:: python

    capacity = m.var(Capacity).sel(
        set_technologies=m.sets[SetStorageTechnologies],
        set_location=m.sets[SetNodes],
    ).rename(set_technologies="set_storage_technologies", set_location="set_nodes")

The ``.sel({<dimension>: <values>})`` is a fast method to select the values of a
dimension. In the formulation, give the subscripts explicitly when the caller
uses a subset index, e.g. ``\sym[h,n,y]{capacity}``.


Combining terms on different coordinates
----------------------------------------

Adding two linear expressions with ``+`` requires that they have the same
coordinates. When the terms live on different coordinates and a missing term
counts as zero, use :py:func:`combine <zen_garden.model.component.algebra.combine>`
(here illustrated by the ``nodal_net_supply`` expression):

.. code-block:: python

    return combine(
        m.expr(NodalConversionProduction),
        -m.expr(NodalConversionConsumption),
        m.expr(NodalTransportInflow, default=0),
        -m.expr(NodalTransportOutflow, default=0),
        ...
    )

The result is defined on the union of the coordinates (outer join).


Aligning parameters
-------------------

A parameter can have more or fewer coordinates than the expression it is
compared with. :py:func:`align_to <zen_garden.model.component.algebra.align_to>` brings
it onto the coordinates of the expression:

.. code-block:: python

    lhs = combine(m.var(Capacity), -m.expr(SurvivingCapacityAdditions))
    return lhs == align_to(m.param(ExistingCapacities), lhs, fill=None)

``fill`` is the value for coordinates of the expression that the parameter does
not have. ``fill=None`` raises instead, which is the safe choice when every row
must have a right-hand side: Linopy turns a missing (NaN) right-hand side into
0 and does not drop the row.


Map and expand
--------------
``map_and_expand`` in ``zen_garden.model.component.algebra`` selects and
replaces a time dimension in one operation. Storage-state expressions use it to
select the operational hour corresponding to each year-specific storage hour:

.. code-block:: python

    mapping = m.time_steps.storage_to_operation
    years = list(m.sets[SetYears])
    times_power2energy = mapping.loc[
        mapping.index.get_level_values("set_years").isin(years)
    ]
    storage_flow = map_and_expand(operational_storage_flow, times_power2energy)

The mapper is a ``pd.Series`` with a ``(set_years,
set_representative_hours_storage)`` MultiIndex. Its values are members of
``set_representative_hours``. The year dimension is therefore preserved while
only the within-year time dimension is mapped.


Align and mask
--------------
Sometimes the dimensions of a mask are not the same as the dimensions of the
variable or expression that we want to mask. ``align_and_mask`` in
``zen_garden.model.component.algebra`` aligns the mask with the
variable or expression and applies it:

.. code-block:: python

    lhs = align_and_mask(lhs, mask)

We use ``align_and_mask`` analogously to ``.where(mask)`` for expressions with
many dimensions, where ``.where(mask)`` does not work.
