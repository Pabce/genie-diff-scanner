"""Export concrete consumer bindings from the sealed source catalogue.

This offline step supplies the winning value and source identities. A family
adapter still determines observable activity, units and numerical availability.
"""
import math
import re


_NUMERIC_LITERAL = re.compile(r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?')


def _value(row):
    binding = row['binding']
    if binding['status'] == 'resolved' and binding['value']['type'] == 'double':
        value = binding['value']['value']
        if type(value) in (int, float) and math.isfinite(value):
            return float(value), binding['layer']
    elif binding['status'] == 'optional_default':
        expression = binding['default_expression']
        if isinstance(expression, str) and _NUMERIC_LITERAL.fullmatch(expression):
            value = float(expression)
            if math.isfinite(value):
                return value, 'source default'
    raise ValueError('Coordinate lacks a resolved numeric binding: '+repr(row['identity']))


def resolve_coordinates(catalogue, tune, consumers):
    """Resolve ``{local_name: (concrete_consumer, XML_key)}`` to manifest rows.

    A duplicate read of a coordinate preserves all source read IDs. Ambiguous
    values/suppliers are errors. A nonliteral C++ default requires a separately
    observed native getter, rather than an expression evaluator here.
    """
    result = {}
    identities = set()
    for name, (consumer, key) in consumers.items():
        if not isinstance(name, str) or not name or (consumer, key) in identities:
            raise ValueError('Local coordinates need unique consumer/key identities')
        identities.add((consumer, key))
        rows = tuple(catalogue.parameters(tune, consumer=consumer, key=key))
        if not rows or any(row['category'] != 'continuous_physics' for row in rows):
            raise ValueError('Missing continuous source reads for '+repr((consumer, key)))
        values = {_value(row) for row in rows}
        if len(values) != 1:
            raise ValueError('Conflicting source values or layers for '+repr((consumer, key)))
        value, source_layer = values.pop()
        result[name] = dict(tune=tune, consumer=consumer, key=key, value=value,
                            source_layer=source_layer, reads=sorted({row['read'] for row in rows}),
                            units=sorted({row['units'] for row in rows}))
    return result
