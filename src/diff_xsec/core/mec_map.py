"""Bind ordered scalar XML coordinates to the native MECScaleVsW vectors."""
import re

import jax.numpy as jnp

from .contracts import Parameter


_VECTORS = frozenset(('MECScaleVsW-LowerLimitQ0', 'MECScaleVsW-LowerLimitQ3',
                      'MECScaleVsW-WValues', 'MECScaleVsW-Weights'))
_ELEMENT = re.compile(r'([^\[\]]+)\[(0|[1-9][0-9]*)\]')


def controls(parameters):
    """Return raw key names, a live binder and native vector element identities."""
    scalars, elements, identities = [], {}, {}
    for name in parameters:
        match = _ELEMENT.fullmatch(name)
        if match is None:
            if name in _VECTORS:
                raise ValueError('Map vector coordinates require explicit scalar indices')
            scalars.append(name)
            identities[name] = name, None
            continue
        key, index = match.group(1), int(match.group(2))
        if key not in _VECTORS:
            raise ValueError('Unknown map vector coordinate '+name)
        elements.setdefault(key, {})[index] = name
        identities[name] = key, index
    vectors = {}
    for key, indexed in elements.items():
        if set(indexed) != set(range(len(indexed))):
            raise ValueError('Map vector indices must be contiguous from zero')
        vectors[key] = tuple(indexed[i] for i in range(len(indexed)))
    x, y = (len(vectors.get(key, ())) for key in ('MECScaleVsW-LowerLimitQ3', 'MECScaleVsW-LowerLimitQ0'))
    w, weights = (len(vectors.get(key, ())) for key in ('MECScaleVsW-WValues', 'MECScaleVsW-Weights'))
    if x < 2 or x != y or w != weights:
        raise ValueError('Native lower spline and W map vectors must have matching lengths')

    def bind(p):
        return {**{key: p[key] for key in scalars},
                **{key: jnp.stack([p[name] for name in names]) for key, names in vectors.items()}}

    return set(scalars) | vectors.keys(), bind, identities


def scaler_parameter(owner, key, index):
    units = 'GeV' if key in _VECTORS - {'MECScaleVsW-Weights'} else '1'
    return Parameter(owner, 'resolved XML', key, activity='active', units=units, element=index)
