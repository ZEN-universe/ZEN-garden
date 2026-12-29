=====
Model
=====

General
=======
.. autosummary::
   :toctree: generated

   zen_garden.optimization_workflow
   zen_garden.optimization_step

.. toctree::
   :maxdepth: 1

   modules/zen_garden.config


Elements
========
.. autosummary::
    :toctree: generated

    zen_garden.model.element.element
    zen_garden.model.element.energy_system
    zen_garden.model.element.carrier
    zen_garden.model.element.technology
    zen_garden.model.element.conversion_technology
    zen_garden.model.element.storage_technology
    zen_garden.model.element.transport_technology
    zen_garden.model.element.retrofitting_technology


Model construction
==================
.. autosummary::
    :toctree: generated

    zen_garden.model.schema
    zen_garden.model.element_type
    zen_garden.model.component_registry
    zen_garden.model.builder
    zen_garden.model.model_view
    zen_garden.model.lazy_build
    zen_garden.model.horizon_state
    zen_garden.model.element_factory


Component types
===============
.. autosummary::
    :toctree: generated

    zen_garden.model.component.set.set
    zen_garden.model.component.parameter.parameter
    zen_garden.model.component.mask.mask
    zen_garden.model.component.variable.variable
    zen_garden.model.component.expression.expression
    zen_garden.model.component.constraint.constraint


Constraints
===========
.. autosummary::
    :toctree: generated

    zen_garden.model.component.constraint.carrier
    zen_garden.model.component.constraint.conversion_technology
    zen_garden.model.component.constraint.energy_system
    zen_garden.model.component.constraint.retrofitting_technology
    zen_garden.model.component.constraint.storage_technology
    zen_garden.model.component.constraint.technology
    zen_garden.model.component.constraint.transport_technology


.. _api_reference.expressions:

Expressions
===========
.. autosummary::
    :toctree: generated

    zen_garden.model.component.expression.carrier
    zen_garden.model.component.expression.conversion_technology
    zen_garden.model.component.expression.energy_system
    zen_garden.model.component.expression.retrofitting_technology
    zen_garden.model.component.expression.storage_technology
    zen_garden.model.component.expression.technology
    zen_garden.model.component.expression.transport_technology




Optimization model
==================
.. autosummary::
    :toctree: generated

    zen_garden.model.optimization_model
    zen_garden.model.registries.base
    zen_garden.model.registries.constraint
    zen_garden.model.registries.expression
    zen_garden.model.registries.mask
    zen_garden.model.registries.parameter
    zen_garden.model.registries.set
    zen_garden.model.registries.set_registry
    zen_garden.model.registries.variable
    zen_garden.model.time_steps
