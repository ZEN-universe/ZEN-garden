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

    zen_garden.model.element
    zen_garden.elements.energy_system
    zen_garden.elements.carrier
    zen_garden.elements.technology
    zen_garden.elements.conversion_technology
    zen_garden.elements.storage_technology
    zen_garden.elements.transport_technology
    zen_garden.elements.retrofitting_technology


Model construction
==================
.. autosummary::
    :toctree: generated

    zen_garden.model.schema
    zen_garden.model.builder
    zen_garden.model.model_view
    zen_garden.model.lazy_build
    zen_garden.model.element_factory
    zen_garden.model.element_registry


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

    zen_garden.elements.carrier.constraints
    zen_garden.elements.conversion_technology.constraints
    zen_garden.elements.energy_system.constraints
    zen_garden.elements.retrofitting_technology.constraints
    zen_garden.elements.storage_technology.constraints
    zen_garden.elements.technology.constraints
    zen_garden.elements.transport_technology.constraints


.. _api_reference.expressions:

Expressions
===========
.. autosummary::
    :toctree: generated

    zen_garden.elements.carrier.expressions
    zen_garden.elements.conversion_technology.expressions
    zen_garden.elements.energy_system.expressions
    zen_garden.elements.retrofitting_technology.expressions
    zen_garden.elements.storage_technology.expressions
    zen_garden.elements.technology.expressions
    zen_garden.elements.transport_technology.expressions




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
