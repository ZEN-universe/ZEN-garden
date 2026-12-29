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

An ``Element`` loads the input data of one carrier or technology, or of the
energy system, into ``LoadedInputData``. Which sets, parameters, variables, expressions and
constraints belong to an element type is declared in the ``ModelSchema``; see
:ref:`adding_elements.structure`. Only the methods actually overridden by a
subclass are listed on it above; the rest are inherited unchanged from
``Element``.


.. mermaid::
   :zoom:

   ---
   title: Model Construction
   ---
   classDiagram
       class ModelBuilder {
           +optimization_model
           +model_schema
           +input_data
           +horizon_state
           +unit_converter
           +network_topology
           +time_steps
           +build()
           +require(kind, component)
           +owner_of(component)
       }
       class LazyBuilder {
           +declare(kind, name, build)
           +require(kind, name)
           +require_all(kind)
       }
       class ModelView {
           +var() param() expr() mask()
           +sets config time_steps input_data
           +reads
       }
       class OptimizationModel
       class PreparedInputData {
           +elements
           +values units
           +elements_of(element_type)
       }
       class HorizonState {
           +values
           +existing_capacity_ids
       }
       class UnitConverter
       class ModelSchema {
           +config
           +sets parameters variables expressions constraints
           +add_set() add_parameter() add_variable()
           +add_expression() add_constraint()
       }
       class ComponentRegistry {
           +add(kind, component, owner)
           +of_kind(kind)
           +owner_of(component)
       }
       class NetworkTopology
       class TimeStepsDicts

       ModelBuilder *-- LazyBuilder
       ModelBuilder --> OptimizationModel : builds into
       ModelBuilder --> ModelSchema
       ModelSchema *-- ComponentRegistry
       ModelBuilder --> PreparedInputData
       ModelBuilder --> HorizonState
       ModelBuilder --> UnitConverter
       ModelBuilder --> NetworkTopology
       ModelBuilder --> TimeStepsDicts
       ModelView --> ModelBuilder : require()

There is one ``ModelBuilder`` per construction run. It reads the sets,
parameters, variables, expressions and constraints from the ``ModelSchema``,
builds them in phases into the ``OptimizationModel`` and finally sets
the objective. Each component's ``build`` receives the builder: set hooks
(``get_data``, ``get_combinations``) read the schema, the network topology and
the input data from it, while formulation hooks (``define``,
``compute``, ``get_mask``, ``get_bounds``, ``should_construct``) receive a
``ModelView`` ``m``. A parameter, mask or expression read through ``m`` is
built on that first read (``LazyBuilder``).

The ``ComponentRegistry`` of a schema also stores the element type each component
belongs to (its *owner*). It decides from which input folders a parameter is
read, and whether a component is built if no such element is configured.


.. mermaid::
   :zoom:

   ---
   title: Data Flow
   ---
   flowchart LR
       files[(Input files)] --> loaded[LoadedInputData]
       loaded -->|TimeSeriesAggregation.aggregate| prepared[PreparedInputData]
       loaded -->|HorizonState.initial| state[HorizonState]
       prepared --> step[OptimizationStep]
       state --> step
       step -->|after each step of a rolling horizon| state

The input data flows in one direction. ``LoadedInputData`` has the parameters as
read from the dataset, with time series in full resolution. The time series
aggregation turns it into ``PreparedInputData``, from which every step builds its
model. Only the existing capacity, its capital costs and remaining lifetime, past
investments and past emissions change between the steps of a rolling horizon.
These parameters are in ``HorizonState`` instead of ``PreparedInputData``.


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
