.. _class_structure.class_structure:

Class Structure
===============

.. mermaid::
   :zoom:

   ---
   title: Elements
   ---
   classDiagram
       class Element {
           +own_parameters
           +own_sets
           +always_construct
           +_initialize()
           +prepare_input_data()
           +finalize_input_data()
       }

       class Technology {
           +prepare_input_data()
       }
       class Carrier
       class EnergySystem {
           +_initialize()
           +finalize_input_data()
       }
       class ConversionTechnology {
           +_initialize()
       }
       class StorageTechnology {
           +_initialize()
       }
       class RetrofittingTechnology {
           +prepare_input_data()
       }
       class TransportTechnology {
           +_initialize()
       }


       Element <|-- Technology
       Element <|-- Carrier
       Element <|-- EnergySystem
       Technology <|-- ConversionTechnology
       Technology <|-- StorageTechnology
       Technology <|-- TransportTechnology
       ConversionTechnology <|-- RetrofittingTechnology

Every ``Element`` subclass declares which sets, parameters, variables,
constraints, and expressions belong to it through class attributes
(``own_sets``, ``own_parameters``, ``variables``, ``constraints``,
``expressions``); see :ref:`adding_elements.structure`. Only the methods
actually overridden by a subclass are listed on it above; the rest are
inherited unchanged from ``Element``.


.. mermaid::
   :zoom:

   ---
   title: Model Construction
   ---
   classDiagram
       class ModelBuilder {
           +optimization_model
           +model_schema
           +element_registry
           +network_topology
           +time_steps
           +build()
           +require(kind, component)
           +element_class_of(component)
       }
       class LazyBuilder {
           +declare(kind, name, build)
           +require(kind, name)
           +require_all(kind)
       }
       class ModelView {
           +var() param() expr() mask()
           +sets config time_steps elements
           +reads
       }
       class OptimizationModel
       class ElementRegistry
       class ModelSchema
       class NetworkTopology
       class TimeStepsDicts

       ModelBuilder *-- LazyBuilder
       ModelBuilder --> OptimizationModel : builds into
       ModelBuilder --> ModelSchema
       ModelBuilder --> ElementRegistry
       ModelBuilder --> NetworkTopology
       ModelBuilder --> TimeStepsDicts
       ModelView --> ModelBuilder : require()

There is one ``ModelBuilder`` per construction run. It reads the declared
sets, parameters, variables, expressions and constraints off every element
class, builds them in phases into the ``OptimizationModel`` and finally sets
the objective. Each component's ``build`` receives the builder: set hooks
(``get_data``, ``get_combinations``) read the schema, the network topology and
the element registry from it, while formulation hooks (``define``,
``compute``, ``get_mask``, ``get_bounds``, ``should_construct``) receive a
``ModelView`` ``m``. A parameter, mask or expression read through ``m`` is
built on that first read (``LazyBuilder``). No subclassing is needed to add a
new element type.


.. mermaid::
   :zoom:

   ---
   title: Default Config
   ---
   classDiagram

       class ConfigBase
       class Config
       class System
       class Solver
       class Analysis
       class Subsets
       class HeaderDataInputs
       class TimeSeriesAggregation

       ConfigBase <|-- Config
       ConfigBase <|-- Analysis
       ConfigBase <|-- Solver
       ConfigBase <|-- System
       ConfigBase <|-- Subsets
       ConfigBase <|-- HeaderDataInputs
       ConfigBase <|-- TimeSeriesAggregation
       Config *-- Analysis
       Config *-- Solver
       Config *-- System
       Analysis *-- Subsets
       Analysis *-- HeaderDataInputs
       Analysis *-- TimeSeriesAggregation


.. mermaid::
   :zoom:

   ---
   title: Optimization Model
   ---
   classDiagram
       class OptimizationModel
       class Registry
       class SetRegistry
       class ParameterRegistry
       class VariableRegistry
       class ConstraintRegistry
       class DomainSet
       class RelationSet
       class DictParameter
       class GenericDomainSet
       class GenericRelationSet
       class GenericParameter
       class InputParameter
       class DerivedParameter
       class GenericVariable
       class GenericConstraint

       Registry <|-- SetRegistry
       Registry <|-- ParameterRegistry
       Registry <|-- VariableRegistry
       Registry <|-- ConstraintRegistry
       SetRegistry *-- DomainSet
       SetRegistry *-- RelationSet
       ParameterRegistry *-- DictParameter
       OptimizationModel *-- SetRegistry
       OptimizationModel *-- ParameterRegistry
       OptimizationModel *-- VariableRegistry
       OptimizationModel *-- ConstraintRegistry
       GenericDomainSet ..> SetRegistry : build()
       GenericRelationSet ..> SetRegistry : build()
       GenericParameter <|-- InputParameter
       GenericParameter <|-- DerivedParameter
       GenericParameter ..> ParameterRegistry : build()
       GenericVariable ..> VariableRegistry : build()
       GenericConstraint ..> ConstraintRegistry : build()

``OptimizationModel`` holds one registry per component kind, each built once
for the whole model. ``GenericDomainSet`` and ``GenericRelationSet`` declare
independent domains and sparse typed relations, respectively.
``GenericParameter``, ``GenericVariable``, and ``GenericConstraint`` declare the
other model components (see :ref:`adding_elements.structure` and
:ref:`linopy.linopy`); each subclass's ``build`` method populates the matching
registry. A parameter is an ``InputParameter`` (read from the input data) or a
``DerivedParameter`` (computed during model construction).


.. mermaid::
   :zoom:

   ---
   title: Other Classes
   ---
   classDiagram
       class IISConstraintParser
       class ScenarioDict
       class InputDataChecks
       class StringUtils
       class ScenarioUtils
       class OptimizationError
       class ElementDataLoader
       class TimeSeriesAggregation
       class UnitConverter
       class Scaling
       class DatasetPathResolver
       class ElementFactory
