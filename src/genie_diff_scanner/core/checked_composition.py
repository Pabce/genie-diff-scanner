"""Component sums that retain each compiled family's numeric status contract.

This opt-in wrapper does not change legacy ``compile_sum`` receipts. Structural
validation and consumer identities come from that constructor; actual child
Predictions, rather than bare kernels, establish numeric availability here.
Declared recipes confer no native channel or tune qualification.
"""
from collections.abc import Mapping
from dataclasses import dataclass, replace

import jax.numpy as jnp

from .composition import CompiledSum, _compile_sum
from .contracts import Prediction, Status


def _checked_gradient(model, gradient):
    """Return whether an unevaluated status needs the model's checked operator."""
    available = (gradient == Status.OK) | (gradient == Status.PHYSICAL_ZERO)
    pending = gradient == Status.UNQUALIFIED
    deferred = getattr(model, 'checks_gradient_status_in_operator', False)
    if not bool(jnp.all(available | (deferred & pending))):
        raise ValueError('Derivative unavailable for a required component prediction')
    return deferred and bool(jnp.any(pending))


def _leaf_channels(model):
    if isinstance(model, CheckedCompiledSum):
        return tuple(channel for child in model.components for channel in _leaf_channels(child))
    if not hasattr(model, 'algorithm'):
        raise TypeError('Only supported compiled family models can be summed')
    return ((model.algorithm, model.configuration, model.interaction, model.observable),)


@dataclass(frozen=True)
class CheckedCompiledSum(CompiledSum):
    """A declared sum with component-first values, statuses and AD checks.

    Public checking runs outside JIT, as in CompiledModel. ``operator`` is the
    legacy structural/numerical descriptor; calling it directly bypasses this
    wrapper's child-status checks and is not a checked evaluation.
    """

    requires_checked_composition = True

    def _restrict(self, selection):
        return replace(self, operator=replace(self.operator, free_parameters=selection))

    @property
    def component_labels(self):
        result = []
        for label, model in zip(self.labels, self.components):
            children = model.component_labels
            result.extend((label,) if len(children) == 1 else ((label, child) for child in children))
        return tuple(result)

    def _children(self, parameters, points):
        p, x = self.operator._validate(parameters, points)
        return x, tuple((model, {key: p[identity] for key, identity in binding.items()})
                        for model, binding in zip(self.components, self.bindings))

    @staticmethod
    def _predictions(children, points):
        predictions = tuple(model.evaluate(p, points) for model, p in children)
        for (model, _), prediction in zip(children, predictions):
            expected = (len(model.component_labels), len(points))
            if not isinstance(prediction, Prediction) or any(jnp.shape(v) != expected for v in prediction):
                raise ValueError('Compiled prediction shape must match its component labels and points')
        return Prediction(*(jnp.concatenate([prediction[i] for prediction in predictions], axis=0)
                            for i in range(len(Prediction._fields))))

    def evaluate(self, parameters, points):
        """Preserve actual child values, statuses and refinement diagnostics."""
        x, children = self._children(parameters, points)
        return self._predictions(children, x)

    def _derivative_inputs(self, parameters, points):
        x, children = self._children(parameters, points)
        prediction = self._predictions(children, x)
        # Check all required values even when the requested operator has no
        # dependency on a component. Signed finite values remain valid.
        if not bool(jnp.all(jnp.isfinite(prediction.total))):
            raise ValueError('Derivative unavailable for a required component prediction')
        selected = []
        offset = 0
        for (model, p), binding in zip(children, self.bindings):
            stop = offset + len(model.component_labels)
            declared_gradient = prediction.gradient_status[offset:stop]
            offset = stop
            local = tuple(key for key in model.free_parameters if binding[key] in self.free_parameters)
            if isinstance(model, CheckedCompiledSum):
                model = model._restrict(local)
                _, _, descendants = model._derivative_inputs(p, x)
                pending = bool(descendants)
            else:
                if local != model.free_parameters:
                    model = replace(model, free_parameters=local)
                    declared_gradient = model.evaluate(p, x).gradient_status
                pending = _checked_gradient(model, declared_gradient)
            # A concrete pending operator must run even if its selected axis
            # is empty. A successful ordinary empty child adds zero directly.
            if local or pending:
                selected.append((model, p, tuple(binding[key] for key in local)))
        return x, prediction, tuple(selected)

    def jacobian(self, parameters, points):
        x, _, children = self._derivative_inputs(parameters, points)
        result = jnp.zeros((len(x), len(self.free_parameters)), dtype=jnp.float64)
        positions = {key: i for i, key in enumerate(self.free_parameters)}
        for model, p, identities in children:
            # Check each local coordinate before shared identities can cancel.
            contribution = model.jacobian(p, x)
            for i, identity in enumerate(identities):
                result = result.at[:, positions[identity]].add(contribution[:, i])
        return self.operator._checked_derivative(result, None)

    def jvp(self, parameters, points, direction):
        x, prediction, children = self._derivative_inputs(parameters, points)
        direction = jnp.asarray(direction, dtype=jnp.float64)
        if direction.shape != (len(self.free_parameters),) or not bool(jnp.all(jnp.isfinite(direction))):
            raise ValueError('JVP direction must match selected coordinates')
        positions = {key: i for i, key in enumerate(self.free_parameters)}
        tangent = jnp.zeros(len(x), dtype=jnp.float64)
        for model, p, identities in children:
            local = jnp.asarray([direction[positions[key]] for key in identities], dtype=jnp.float64)
            # Child JVP checks coarse/fine point tangents before component sums.
            tangent = tangent + model.jvp(p, x, local)[1]
        return prediction.total, self.operator._checked_derivative(tangent, None)

    def vjp(self, parameters, points, cotangent):
        x, prediction, children = self._derivative_inputs(parameters, points)
        cotangent = jnp.asarray(cotangent, dtype=jnp.float64)
        if cotangent.shape != (len(x),) or not bool(jnp.all(jnp.isfinite(cotangent))):
            raise ValueError('Sum cotangent must match prediction points')
        positions = {key: i for i, key in enumerate(self.free_parameters)}
        gradient = jnp.zeros(len(self.free_parameters), dtype=jnp.float64)
        for model, p, identities in children:
            # Preserve legacy per-component pullback protection, also before
            # reducing two local consumers bound to one global coordinate.
            contribution = model.vjp(p, x, cotangent)[1]
            for i, identity in enumerate(identities):
                gradient = gradient.at[positions[identity]].add(contribution[i])
        return prediction.total, self.operator._checked_derivative(gradient, None)


def compile_checked_sum(components, *, required_components, parameter_bindings=None, free_parameters=None):
    """Validate a complete explicit recipe and retain its child status checks.

    Same structural checks and parameter-binding rules as ``compile_sum``.
    Defaults preserve child selections; explicit coordinates must be enabled by
    at least one child. Shared identities cannot silently drop an unselected
    dependent leaf. Proven inactive leaves may be omitted. All value bindings
    remain required. Neither constructor establishes native interaction-list closure.
    """
    if not isinstance(components, Mapping) or not components:
        raise ValueError('Named components required')
    structural_components = components
    if any(isinstance(model, CheckedCompiledSum) for model in components.values()):
        channels = tuple(channel for model in components.values() for channel in _leaf_channels(model))
        if len(set(channels)) != len(channels):
            raise ValueError('Duplicate native channel in component sum')
        structural_components = {
            key: replace(model.operator, algorithm=f'explicit_component_sum/{i}')
            if isinstance(model, CheckedCompiledSum) else model
            for i, (key, model) in enumerate(components.items())
        }
    legacy = _compile_sum(structural_components, required_components=required_components,
                         parameter_bindings=parameter_bindings, free_parameters=())
    models = tuple(components[label] for label in legacy.labels)
    eligible = tuple(dict.fromkeys(binding[key] for model, binding in zip(models, legacy.bindings)
                                   for key in model.free_parameters))
    selected = eligible if free_parameters is None else tuple(free_parameters)
    if len(set(selected)) != len(selected) or not set(selected) <= set(eligible):
        raise ValueError('Select unique coordinates enabled by child selections')
    for model, binding in zip(models, legacy.bindings):
        inactive = set(getattr(model, 'inactive_parameters', ()))
        for key, identity in binding.items():
            if identity in selected and key not in model.free_parameters and key not in inactive:
                raise ValueError('Shared coordinate also binds an unselected child leaf; select it explicitly in that child')
    operator = replace(legacy.operator, free_parameters=selected)
    return CheckedCompiledSum(legacy.labels, models, legacy.bindings, operator)
