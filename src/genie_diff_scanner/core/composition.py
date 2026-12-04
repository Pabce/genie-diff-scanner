"""Explicit component sums without inferred parameter sharing or tune closure."""
from dataclasses import dataclass
from collections.abc import Mapping
from types import MappingProxyType
import jax
import jax.numpy as jnp

from .compiled import CompiledModel
from .contracts import Prediction


@dataclass(frozen=True)
class CompiledSum:
    labels: tuple
    components: tuple
    bindings: tuple
    operator: CompiledModel
    # A declared recipe is not evidence that a native interaction list is closed.
    native_tune_qualified: bool = False

    @property
    def parameter_names(self):return self.operator.parameter_names

    @property
    def free_parameters(self):return self.operator.free_parameters

    @property
    def measure(self):return self.operator.measure

    @property
    def point_coordinates(self):return self.operator.point_coordinates

    def evaluate(self,parameters,points):
        result=self.operator.evaluate(parameters,points)
        shape=(len(self.components),-1)
        return Prediction(*(v.reshape(shape) for v in result))

    def jacobian(self,parameters,points):
        jac=self.operator.jacobian(parameters,points)
        return jac.reshape(len(self.components),-1,len(self.free_parameters)).sum(axis=0) if self.free_parameters else jnp.zeros((len(points),0),dtype=jnp.float64)

    def jvp(self,parameters,points,direction):
        value,tangent=self.operator.jvp(parameters,points,direction)
        return value.reshape(len(self.components),-1).sum(axis=0),tangent.reshape(len(self.components),-1).sum(axis=0)

    def vjp(self,parameters,points,cotangent):
        cotangent=jnp.asarray(cotangent,dtype=jnp.float64)
        if cotangent.shape!=(len(points),) or not bool(jnp.all(jnp.isfinite(cotangent))):
            raise ValueError('Sum cotangent must match prediction points')
        fn,vector,coarse=self.operator._selected(parameters,points)
        value,pull=jax.vjp(fn,vector)
        other_pull=jax.vjp(coarse,vector)[1] if coarse else None
        gradient=jnp.zeros_like(vector);n=len(points)
        for i in range(len(self.components)):
            # A shared-coordinate pullback sums consumer contributions. Check
            # each component before that sum to prevent cancellation of its
            # coarse/fine error. This uses VJPs, never a dense Jacobian.
            weight=jnp.zeros_like(value).at[i*n:(i+1)*n].set(cotangent)
            contribution=pull(weight)[0]
            other=other_pull(weight)[0] if other_pull else None
            gradient+=self.operator._checked_derivative(contribution,other)
        return value.reshape(len(self.components),-1).sum(axis=0),gradient


def _compile_sum(components, *, required_components, parameter_bindings=None, free_parameters=None):
    """Compose a declared nonoverlapping component recipe.

    ``required_components`` must match exactly. The caller owns the physical
    channel accounting; this API does not infer a complete tune or decide that
    alternative descriptions can be summed. Duplicate identical channels fail.

    By default every parameter has a distinct ``(component_label, XML_key)``
    identity. An explicit per-component mapping may share selected coordinates
    across consumers; equal XML spellings alone never establish sharing.
    """
    if not isinstance(components,Mapping) or not components:raise ValueError('Named components required')
    labels=tuple(required_components)
    if len(set(labels))!=len(labels) or set(labels)!=set(components):
        raise ValueError('Every required component must be present exactly once')
    models=tuple(components[k] for k in labels)
    if not all(isinstance(m,CompiledModel) for m in models):raise TypeError('Only supported compiled family models can be summed')
    anchor=models[0]
    domain=lambda m:(m.point_coordinates,m.measure.coordinates,m.measure.units,m.measure.normalization,m.measure.kind,
                      m.interaction.probe_pdg,m.interaction.target)
    if any(domain(m)!=domain(anchor) for m in models):raise ValueError('Component coordinates, units, measure, target and probe must agree')
    channels=[(m.algorithm,m.configuration,m.interaction,m.observable) for m in models]
    if len(set(channels))!=len(channels):raise ValueError('Duplicate native channel in component sum')
    if any(m.numerics!=anchor.numerics for m in models):raise ValueError('Use one explicit numerical policy for a component sum')
    if parameter_bindings is None:
        bindings=tuple({k:(label,k) for k in m.parameter_names} for label,m in zip(labels,models))
    else:
        if set(parameter_bindings)!=set(labels):raise ValueError('Bindings required for every component')
        bindings=tuple(dict(parameter_bindings[label]) for label in labels)
        for mapping,m in zip(bindings,models):
            if set(mapping)!=set(m.parameter_names):raise ValueError('Every local XML parameter needs an explicit identity')
            try:set(mapping.values())
            except TypeError as exc:raise ValueError('Parameter identities must be hashable') from exc
    keys=tuple(dict.fromkeys(global_key for binding in bindings for global_key in binding.values()))
    bindings=tuple(MappingProxyType(binding) for binding in bindings)
    selected=keys if free_parameters is None else tuple(free_parameters)
    if len(set(selected))!=len(selected) or not set(selected)<=set(keys):raise ValueError('Select unique bound parameter coordinates')
    def combined(coarse):
        positions={key:i for i,key in enumerate(keys)}
        @jax.jit
        def kernel(values,points):
            pieces=[]
            for model,binding in zip(models,bindings):
                p={local:values[positions[global_key]] for local,global_key in binding.items()}
                fn=(model.coarse_kernel or model.kernel) if coarse else model.kernel
                pieces.append(fn(p,points))
            # Refinement and AD checks see every component separately, so
            # cancellation cannot conceal a failed component or derivative.
            return jnp.concatenate(pieces)
        # Public consumer identities need only be hashable, not mutually
        # sortable as JAX dictionary keys. Trace a fixed tuple of leaf values.
        return lambda parameters,points:kernel(tuple(parameters[key] for key in keys),points)
    operator=CompiledModel('explicit_component_sum','declared_recipe',
        '; '.join(m.reference_profile for m in models),anchor.interaction,anchor.observable,
        anchor.point_coordinates,anchor.measure,keys,selected,combined(False),
        combined(True) if any(m.coarse_kernel is not None for m in models) else None,anchor.numerics)
    return CompiledSum(labels,models,bindings,operator)


def compile_sum(components, *, required_components, parameter_bindings=None, free_parameters=None):
    """Compose a declared recipe, retaining mandatory child status contracts.

    Legacy families keep their existing composition behavior. Families marked
    ``requires_checked_composition`` use actual child Predictions for values
    and derivative availability through the checked constructor.
    """
    if isinstance(components, Mapping) and any(
            getattr(model, 'requires_checked_composition', False) for model in components.values()):
        from .checked_composition import compile_checked_sum
        return compile_checked_sum(components, required_components=required_components,
                                   parameter_bindings=parameter_bindings, free_parameters=free_parameters)
    return _compile_sum(components, required_components=required_components,
                        parameter_bindings=parameter_bindings, free_parameters=free_parameters)
