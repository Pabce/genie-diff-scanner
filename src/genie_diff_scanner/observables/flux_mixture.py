"""Piecewise-linear flux averaging of explicit stationary-target observables.

Physics coordinates remain consumer-bound; flux heights and target abundances
are experimental inputs. No target mass, species multiplicity or solid-angle
Jacobian is inferred. Children supply total or already integrated bin measures.
"""
from dataclasses import dataclass, replace
from types import MappingProxyType
import numpy as np
import jax
import jax.numpy as jnp
from genie_diff_scanner.core.compiled import CompiledModel, Numerics
from genie_diff_scanner.core.contracts import Prediction


@dataclass(frozen=True)
class ObservableMeasure:
    """Result measure with explicit experimental exposure factors."""
    coordinates: tuple
    units: str
    normalization: str
    kind: str
    child_units: str
    child_normalization: str
    flux_units: str | None
    flux_normalized: bool
    targets_normalized: bool


_ENERGY_COORDINATES=('energy_GeV','hit_nucleon_rest_energy_GeV','hit_cluster_rest_energy_GeV')


def _flux_grid(models, flux_knots, energy_breaks):
    knots=np.asarray(flux_knots,dtype=float)
    extras=np.asarray(energy_breaks,dtype=float)
    if knots.ndim!=1 or len(knots)<2 or not np.all(np.isfinite(knots)) or knots[0]<0 or np.any(np.diff(knots)<=0):
        raise ValueError('Flux knots must be finite increasing nonnegative energies')
    if extras.ndim!=1 or not np.all(np.isfinite(extras)) or np.any((extras<=knots[0])|(extras>=knots[-1])):
        raise ValueError('Support breaks must lie strictly within flux support')
    bounds=(knots[0],knots[-1])
    automatic=tuple(edge for model in models if hasattr(model,'flux_energy_breaks')
                    for edge in model.flux_energy_breaks(bounds))
    return knots,tuple(np.unique(np.concatenate((knots,extras,automatic))))



def _select_flux_coordinates(children, bindings, experimental, requested):
    """Select child-enabled physics identities and all experimental coordinates."""
    for child,binding in zip(children,bindings):
        local=tuple(child.free_parameters)
        allowed=set(binding)-set(getattr(child,'inactive_parameters',()))
        if len(set(local))!=len(local) or not set(local)<=allowed:
            raise ValueError('Child flux selection must contain unique active coordinates')
    eligible=tuple(dict.fromkeys(binding[key] for child,binding in zip(children,bindings)
                                 for key in child.free_parameters))
    available=eligible+tuple(experimental)
    selected=available if requested is None else tuple(requested)
    if len(set(selected))!=len(selected) or not set(selected)<=set(available):
        raise ValueError('Select unique experimental or child-enabled physics coordinates')
    for child,binding in zip(children,bindings):
        inactive=set(getattr(child,'inactive_parameters',()))
        if any(identity in selected and key not in child.free_parameters and key not in inactive
               for key,identity in binding.items()):
            raise ValueError('Selected flux coordinate also binds an unselected dependent child leaf')
    return selected


@dataclass(frozen=True)
class FluxMixture:
    labels: tuple
    children: tuple
    bindings: tuple
    flux_knots: tuple
    breaks: tuple
    normalize_flux: bool
    normalize_targets: bool
    operator: CompiledModel
    unweighted_operator: CompiledModel
    result_measure: ObservableMeasure
    native_tune_qualified: bool = False

    @property
    def parameter_names(self): return self.operator.parameter_names

    @property
    def free_parameters(self): return self.operator.free_parameters

    @property
    def measure(self): return self.result_measure

    def _nodes(self, order):
        z,w=np.polynomial.legendre.leggauss(order)
        edges=np.asarray(self.breaks)
        half=(edges[1:]-edges[:-1])/2
        return ((edges[1:]+edges[:-1])[:,None]/2+half[:,None]*z).ravel(),(half[:,None]*w).ravel()

    def _validate(self, parameters, bins, derivatives=False):
        bins=jnp.asarray(bins,dtype=jnp.float64)
        self.operator._validate(parameters,bins)
        heights=np.array([parameters[('flux',i)] for i in range(len(self.flux_knots))])
        weights=np.array([parameters[('target',label)] for label in self.labels])
        if np.any(heights<0) or np.any(weights<0) or not np.all(np.isfinite(bins)):
            raise ValueError('Flux, abundances and bin coordinates must be finite and nonnegative where applicable')
        if not np.any(heights>0) or not np.any(weights>0):
            raise ValueError('Flux and target measures must each have positive total weight')
        self._check_children(parameters,bins,derivatives)
        # Outer energy integration must converge before abundance weighting.
        # A zero or tiny target abundance must never qualify an unresolved child.
        unweighted=self.unweighted_operator.evaluate(parameters,bins)
        if not bool(jnp.all(jnp.isfinite(unweighted.total))):
            raise ValueError('Required unweighted flux integral invalid or nonconverged')
        if derivatives:
            fn,vector,coarse=self.unweighted_operator._selected(parameters,bins)
            for i in range(len(vector)):
                direction=jnp.zeros_like(vector).at[i].set(1.)
                tangent=jax.jvp(fn,(vector,),(direction,))[1]
                other=jax.jvp(coarse,(vector,),(direction,))[1]
                self.unweighted_operator._checked_derivative(tangent,other)
        return bins

    def _check_children(self, parameters, bins, derivatives, *, label='child'):
        physics=set(value for binding in self.bindings for value in binding.values())
        if derivatives:
            experimental=tuple(key for key in self.parameter_names if key not in physics)
            selected=_select_flux_coordinates(self.children,self.bindings,experimental,self.free_parameters)
        else:
            selected=()
        resolved=[]
        for child,binding in zip(self.children,self.bindings):
            p={key:parameters[identity] for key,identity in binding.items()}
            local=tuple(key for key in child.free_parameters if binding[key] in selected)
            guard=getattr(child,'validate_flux_domain',None)
            if guard is not None:
                guard(p,(self.breaks[0],self.breaks[-1]),np.asarray(bins),free_parameters=local)
            resolved.append((child,p,local))
        # Neither a zero weight nor an excluded parameter can hide a failed
        # required child value. Only a selected, dependent leaf needs a
        # differentiable child domain for the requested operator.
        for order in (self.operator.numerics.order,2*self.operator.numerics.order):
            energies,_=self._nodes(order)
            points=jnp.concatenate((jnp.tile(jnp.asarray(energies),len(bins))[:,None],
                                    jnp.repeat(bins,len(energies),axis=0)),axis=1)
            for child,p,local in resolved:
                if not bool(jnp.all(jnp.isfinite(child.evaluate(p,points).total))):
                    raise ValueError(f'Required {label} invalid or nonconverged before weighting')
                if local:
                    replace(child,free_parameters=local).jacobian(p,points)

    def evaluate(self, parameters, bins):
        bins=self._validate(parameters,bins)
        result=self.operator.evaluate(parameters,bins)
        shape=(len(self.labels),len(bins))
        return Prediction(*(v.reshape(shape) for v in result))

    def jacobian(self, parameters, bins):
        bins=self._validate(parameters,bins,True)
        jac=self.operator.jacobian(parameters,bins)
        return jac.reshape(len(self.labels),len(bins),len(self.free_parameters)).sum(axis=0)

    def _checked_selected(self, parameters, bins):
        bins=self._validate(parameters,bins,True)
        fn,vector,coarse=self.operator._selected(parameters,bins)
        # Check every selected derivative independently without forming a dense
        # Jacobian. Components remain separate until after refinement checks.
        for i in range(len(vector)):
            direction=jnp.zeros_like(vector).at[i].set(1.)
            tangent=jax.jvp(fn,(vector,),(direction,))[1]
            other=jax.jvp(coarse,(vector,),(direction,))[1]
            self.operator._checked_derivative(tangent,other)
        return fn,vector,coarse

    def jvp(self, parameters, bins, direction):
        fn,vector,coarse=self._checked_selected(parameters,bins)
        direction=jnp.asarray(direction,dtype=jnp.float64)
        if direction.shape!=vector.shape or not bool(jnp.all(jnp.isfinite(direction))):
            raise ValueError('Direction must match selected observable coordinates')
        value,tangent=jax.jvp(fn,(vector,),(direction,))
        other=jax.jvp(coarse,(vector,),(direction,))[1]
        self.operator._checked_derivative(tangent,other)
        shape=(len(self.labels),len(bins))
        return value.reshape(shape).sum(axis=0),tangent.reshape(shape).sum(axis=0)

    def vjp(self, parameters, bins, cotangent):
        fn,vector,coarse=self._checked_selected(parameters,bins)
        cotangent=jnp.asarray(cotangent,dtype=jnp.float64)
        if cotangent.shape!=(len(bins),) or not bool(jnp.all(jnp.isfinite(cotangent))):
            raise ValueError('Cotangent must match bins')
        value,pull=jax.vjp(fn,vector)
        other_pull=jax.vjp(coarse,vector)[1]
        gradient=jnp.zeros_like(vector)
        for i in range(len(self.labels)):
            weight=jnp.zeros_like(value).at[i*len(bins):(i+1)*len(bins)].set(cotangent)
            contribution=pull(weight)[0]
            gradient+=self.operator._checked_derivative(contribution,other_pull(weight)[0])
        return value.reshape(len(self.labels),len(bins)).sum(axis=0),gradient


def compile_flux_mixture(children, *, required_targets, flux_knots, energy_breaks=(),
                         parameter_bindings=None, free_parameters=None,
                         normalize_flux=True, normalize_targets=True, flux_units=None, numerics=None):
    """Compile an explicit target-number mixture and flux-weighted observable.

    ``bins`` has shape (N, number of child coordinates after energy); for totals
    pass ``[[]]``. It contains physical bin edges, never density sample points.
    Target weights are number abundances in each child's existing target unit.
    No mass-fraction conversion or automatic complete-channel claim is made.
    Energy is the first child coordinate; rest-frame H3 energy requires an
    explicit stationary-target interpretation by the caller.
    """
    if not jax.config.x64_enabled: raise ValueError('JAX x64 required')
    labels=tuple(required_targets)
    if not labels or len(set(labels))!=len(labels) or set(labels)!=set(children):
        raise ValueError('Every required target must be supplied exactly once')
    models=tuple(children[label] for label in labels)
    if not all(isinstance(m,CompiledModel) for m in models):
        raise TypeError('Explicit compiled family children required')
    anchor=models[0]
    if anchor.measure.kind not in ('total','integral'): raise ValueError('Use total or finite-bin integral children')
    domain=lambda m:(m.point_coordinates,m.measure.units,m.measure.normalization,m.measure.kind,m.interaction.probe_pdg,m.interaction.current,m.interaction.process,m.observable)
    if any(domain(m)!=domain(anchor) for m in models): raise ValueError('Child observable coordinates, units, normalization and probe must agree')
    if anchor.point_coordinates[0] not in _ENERGY_COORDINATES:
        raise ValueError('First coordinate must be explicit incident energy')
    knots,breaks=_flux_grid(models,flux_knots,energy_breaks)
    if parameter_bindings is None:
        bindings=tuple({key:('physics',label,key) for key in m.parameter_names} for label,m in zip(labels,models))
    else:
        if set(parameter_bindings)!=set(labels): raise ValueError('Bindings required for every target')
        bindings=tuple(dict(parameter_bindings[label]) for label in labels)
        if any(set(b)!=set(m.parameter_names) for b,m in zip(bindings,models)): raise ValueError('Every consumer parameter requires a binding')
    physics=tuple(dict.fromkeys(v for b in bindings for v in b.values()))
    experimental=tuple(('flux',i) for i in range(len(knots)))+tuple(('target',label) for label in labels)
    if set(physics)&set(experimental): raise ValueError('Physics and experimental identities must be distinct')
    keys=physics+experimental
    selected=_select_flux_coordinates(models,bindings,experimental,free_parameters)
    policy=Numerics() if numerics is None else numerics
    if not isinstance(policy,Numerics): raise TypeError('Typed Numerics required')
    if not isinstance(normalize_flux,bool) or not isinstance(normalize_targets,bool):
        raise TypeError('Normalization choices must be explicit booleans')
    if not normalize_flux and (not isinstance(flux_units,str) or not flux_units.strip()):
        raise ValueError('Unnormalized flux requires explicit differential flux_units')
    if flux_units is not None and (not isinstance(flux_units,str) or not flux_units.strip()):
        raise ValueError('flux_units must be a nonempty unit expression')
    def kernel(order, weighted=True):
        z,w=np.polynomial.legendre.leggauss(order);edges=np.asarray(breaks);half=np.diff(edges)/2
        energy=jnp.asarray(((edges[1:]+edges[:-1])[:,None]/2+half[:,None]*z).ravel())
        quadrature=jnp.asarray((half[:,None]*w).ravel())
        def evaluate(p,bins):
            heights=jnp.asarray([p[('flux',i)] for i in range(len(knots))])
            flux=jnp.interp(energy,jnp.asarray(knots),heights)
            # Exact integral of the linear interpolant, with live heights.
            flux_norm=jnp.sum(jnp.diff(jnp.asarray(knots))*(heights[1:]+heights[:-1])/2) if normalize_flux else 1.
            weights=jnp.asarray([p[('target',label)] for label in labels])
            target_norm=jnp.sum(weights) if normalize_targets else 1.
            points=jnp.concatenate((jnp.tile(energy,len(bins))[:,None],jnp.repeat(bins,len(energy),axis=0)),axis=1)
            pieces=[]
            for i,(m,b) in enumerate(zip(models,bindings)):
                values=m.kernel({k:p[v] for k,v in b.items()},points).reshape(len(bins),len(energy))
                integral=jnp.sum(values*(quadrature*flux)[None,:],axis=1)/flux_norm
                pieces.append(weights[i]/target_norm*integral if weighted else integral)
            return jnp.concatenate(pieces)
        return evaluate
    op=CompiledModel('explicit_flux_target_mixture','declared_recipe',anchor.reference_profile,
                     anchor.interaction,anchor.observable,anchor.point_coordinates[1:],anchor.measure,
                     keys,selected,kernel(2*policy.order),kernel(policy.order),policy)
    unweighted=replace(op,kernel=kernel(2*policy.order,False),coarse_kernel=kernel(policy.order,False))
    units=anchor.measure.units if normalize_flux else f'({anchor.measure.units}) * ({flux_units}) * GeV'
    normalization=anchor.measure.normalization if normalize_targets else 'per_declared_ensemble'
    metadata=ObservableMeasure(anchor.measure.coordinates,units,normalization,anchor.measure.kind,
                               anchor.measure.units,anchor.measure.normalization,flux_units,
                               normalize_flux,normalize_targets)
    return FluxMixture(labels,models,tuple(MappingProxyType(b) for b in bindings),tuple(knots),breaks,
                       normalize_flux,normalize_targets,op,unweighted,metadata)
