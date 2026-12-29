"""Plugin that adds one component of every kind to the model schema."""

from zen_garden import ConfigBase, Event, EventPublisher, ModelSchema
from zen_garden.model.component.constraint.constraint import GenericConstraint
from zen_garden.model.component.expression.expression import GenericExpression
from zen_garden.model.component.parameter.parameter import InputParameter
from zen_garden.model.component.set.energy_system import SetNodes, SetTechnologies
from zen_garden.model.component.set.set import GenericDomainSet
from zen_garden.model.component.variable.variable import GenericVariable


class Config(ConfigBase):
    """Plugin configuration without settings."""


class SetPlugin(GenericDomainSet):
    """Set defined by the plugin."""

    name = "set_plugin"
    index_symbol = "z"
    set_symbol = r"\mathcal{Z}"

    @classmethod
    def get_data(cls, builder):
        return ["a", "b"]


class PluginTechnologyParameter(InputParameter):
    """Parameter read for every technology."""

    name = "plugin_technology_parameter"
    symbol = "a"
    indices = (SetTechnologies,)
    unit_category = {}


class PluginNodeParameter(InputParameter):
    """Parameter read from the energy system."""

    name = "plugin_node_parameter"
    symbol = "b"
    indices = (SetNodes,)
    unit_category = {}


class PluginVariable(GenericVariable):
    """Variable fixed to the technology parameter."""

    name = "plugin_variable"
    symbol = "x"
    indices = (SetTechnologies,)
    unit_category = {}


class PluginExpression(GenericExpression):
    """Twice the variable."""

    name = "plugin_expression"
    symbol = "y"
    indices = (SetTechnologies,)
    unit_category = {}
    formulation = r"2 \, \sym{plugin_variable}"

    @staticmethod
    def define(m):
        return 2 * m.var(PluginVariable)


class PluginConstraint(GenericConstraint):
    """Set the expression to twice the technology parameter."""

    name = "constraint_plugin"
    indices = (SetTechnologies,)
    formulation = r"\sym{plugin_expression} = 2 \, \sym{plugin_technology_parameter}"

    @staticmethod
    def define(m):
        return m.expr(PluginExpression) == 2 * m.param(PluginTechnologyParameter)


@EventPublisher.register(Event.after_model_schema_creation)
def extend_model(model_schema: ModelSchema) -> None:
    """Add the components, which requires the plugin to be configured."""
    assert "schema_plugin" in model_schema.config.plugins
    model_schema.add_set(SetPlugin)
    model_schema.add_parameter(PluginTechnologyParameter)
    model_schema.add_parameter(PluginNodeParameter)
    model_schema.add_variable(PluginVariable)
    model_schema.add_expression(PluginExpression)
    model_schema.add_constraint(PluginConstraint)
