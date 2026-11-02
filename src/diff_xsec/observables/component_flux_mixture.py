"""Explicit component-first flux and target-number composition.

Every leaf is checked independently, including its unweighted flux-hat moments.
A CompiledSum's anchor interaction is never treated as its channel inventory.
"""
from dataclasses import dataclass, replace
from types import MappingProxyType
import numpy as np
import jax
import jax.numpy as jnp
from diff_xsec.core.compiled import CompiledModel, Numerics, compile_model
from diff_xsec.core.composition import CompiledSum, compile_sum
from diff_xsec.core.contracts import Current, Interaction, Target, Measure
from .flux_mixture import FluxMixture, ObservableMeasure


@dataclass(frozen=True)
class ComponentFluxMixture(FluxMixture):
    """Rows are explicit (target label, channel label), never pre-summed targets."""
    target_labels: tuple = ()
    source_children: tuple = ()

    def _validate(self, parameters, bins, derivatives=False):
        bins=jnp.asarray(bins,dtype=jnp.float64)
        self.operator._validate(parameters,bins)
        heights=np.asarray([parameters[('flux',i)] for i in range(len(self.flux_knots))])
        weights=np.asarray([parameters[('target',label)] for label in self.target_labels])
        if np.any(heights<0) or np.any(weights<0) or not np.all(np.isfinite(bins)):
            raise ValueError('Flux, abundances and bin coordinates must be finite and nonnegative where applicable')
        if not np.any(heights>0) or not np.any(weights>0):
            raise ValueError('Flux and target measures must each have positive total weight')
        for order in (self.operator.numerics.order,2*self.operator.numerics.order):
            energies,_=self._nodes(order)
            points=jnp.concatenate((jnp.tile(jnp.asarray(energies),len(bins))[:,None],
                                    jnp.repeat(bins,len(energies),axis=0)),axis=1)
            for child,binding in zip(self.children,self.bindings):
                p={key:parameters[identity] for key,identity in binding.items()}
                pred=child.evaluate(p,points)
                if not bool(jnp.all(jnp.isfinite(pred.total))):
                    raise ValueError('Required component invalid or nonconverged before weighting')
                if derivatives:
                    replace(child,free_parameters=child.parameter_names).jacobian(p,points)
        # Hat moments contain neither flux heights nor target abundances. Thus
        # an empty panel or zero target cannot hide outer aliasing or AD error.
        safety=self.unweighted_operator.evaluate(parameters,bins)
        if not bool(jnp.all(jnp.isfinite(safety.total))):
            raise ValueError('Required unweighted component flux-hat moment nonconverged')
        if derivatives:
            fn,vector,coarse=self.unweighted_operator._selected(parameters,bins)
            for i in range(len(vector)):
                direction=jnp.zeros_like(vector).at[i].set(1.)
                tangent=jax.jvp(fn,(vector,),(direction,))[1]
                other=jax.jvp(coarse,(vector,),(direction,))[1]
                self.unweighted_operator._checked_derivative(tangent,other)
        return bins


def compile_component_flux_mixture(children, *, required_targets, flux_knots, energy_breaks=(),
        parameter_bindings=None, free_parameters=None, normalize_flux=True,
        normalize_targets=True, flux_units=None, numerics=None):
    """Compose explicit CompiledModel/CompiledSum target recipes.

    Weights count the common child normalization unit; no conversion is inferred.
    Consumer coordinates default to ('physics', target, child-coordinate), where
    a sum's child-coordinate is already an explicit consumer identity. Explicit
    target-level bindings may share identities. All leaves retain separate rows.
    """
    if not jax.config.x64_enabled: raise ValueError('JAX x64 required')
    targets=tuple(required_targets)
    if not targets or len(set(targets))!=len(targets) or set(targets)!=set(children):
        raise ValueError('Every required target must be supplied exactly once')
    sources=tuple(children[t] for t in targets)
    if not all(isinstance(m,(CompiledModel,CompiledSum)) for m in sources):
        raise TypeError('Explicit compiled family or component-sum children required')
    if parameter_bindings is None:
        target_bindings=tuple({k:('physics',t,k) for k in m.parameter_names} for t,m in zip(targets,sources))
    else:
        if set(parameter_bindings)!=set(targets): raise ValueError('Bindings required for every target')
        target_bindings=tuple(dict(parameter_bindings[t]) for t in targets)
        if any(set(b)!=set(m.parameter_names) for b,m in zip(target_bindings,sources)):
            raise ValueError('Every consumer parameter requires a binding')
    labels=[];models=[];bindings=[]
    # Check each actual component rather than the sum operator's anchor metadata.
    observable_by_channel={}
    for target,source,global_binding in zip(targets,sources,target_bindings):
        if isinstance(source,CompiledSum):
            if not source.labels or len(set(source.labels))!=len(source.labels) or len(source.labels)!=len(source.components) or len(source.bindings)!=len(source.components):
                raise ValueError('Malformed explicit component inventory')
            local=zip(source.labels,source.components,source.bindings)
        else: local=(('single',source,{k:k for k in source.parameter_names}),)
        target_identity=None;channels=set();consumed=set()
        for label,m,b in local:
            if not isinstance(m,CompiledModel) or set(b)!=set(m.parameter_names) or not set(b.values())<=set(source.parameter_names):
                raise ValueError('Every component needs a complete consumer binding')
            if target_identity is None: target_identity=m.interaction.target
            if m.interaction.target!=target_identity: raise ValueError('Components within a target must name the same target')
            channel=(m.algorithm,m.configuration,m.interaction.current,m.interaction.process,
                     m.interaction.hit_pdg,m.interaction.native_channel)
            if channel in channels: raise ValueError('Duplicate physical channel within target recipe')
            channels.add(channel)
            if channel in observable_by_channel and observable_by_channel[channel]!=m.observable:
                raise ValueError('Do not mix native/full-support or different observables for one channel')
            observable_by_channel[channel]=m.observable
            consumed.update(b.values())
            labels.append((target,label));models.append(m)
            bindings.append({k:global_binding[v] for k,v in b.items()})
        if consumed!=set(source.parameter_names): raise ValueError('Unconsumed sum coordinates are unsupported')
    anchor=models[0]
    domain=lambda m:(m.point_coordinates,m.measure.coordinates,m.measure.units,m.measure.normalization,
                     m.measure.kind,m.interaction.probe_pdg)
    if anchor.measure.kind not in ('total','integral') or any(domain(m)!=domain(anchor) for m in models):
        raise ValueError('Every component must agree on coordinates, units, normalization, kind and probe')
    if not anchor.point_coordinates or anchor.point_coordinates[0] not in ('energy_GeV','hit_nucleon_rest_energy_GeV'):
        raise ValueError('First coordinate must be explicit incident energy')
    knots=np.asarray(flux_knots,dtype=float);extras=np.asarray(energy_breaks,dtype=float)
    if knots.ndim!=1 or len(knots)<2 or not np.all(np.isfinite(knots)) or knots[0]<0 or np.any(np.diff(knots)<=0):
        raise ValueError('Flux knots must be finite increasing nonnegative energies')
    if extras.ndim!=1 or not np.all(np.isfinite(extras)) or np.any((extras<=knots[0])|(extras>=knots[-1])):
        raise ValueError('Support breaks must lie strictly within flux support')
    breaks=tuple(np.unique(np.concatenate((knots,extras))))
    try: physics=tuple(dict.fromkeys(v for b in bindings for v in b.values()))
    except TypeError as exc: raise ValueError('Parameter identities must be hashable') from exc
    experimental=tuple(('flux',i) for i in range(len(knots)))+tuple(('target',t) for t in targets)
    if set(physics)&set(experimental): raise ValueError('Physics and experimental identities must be distinct')
    keys=physics+experimental;selected=keys if free_parameters is None else tuple(free_parameters)
    if len(set(selected))!=len(selected) or not set(selected)<=set(keys): raise ValueError('Select unique supported coordinates')
    policy=Numerics() if numerics is None else numerics
    if not isinstance(policy,Numerics): raise TypeError('Typed Numerics required')
    if not isinstance(normalize_flux,bool) or not isinstance(normalize_targets,bool): raise TypeError('Normalization choices must be explicit booleans')
    if (not normalize_flux or flux_units is not None) and (not isinstance(flux_units,str) or not flux_units.strip()):
        raise ValueError('Unnormalized flux requires explicit differential flux_units')
    def kernel(order,moments=False):
        z,w=np.polynomial.legendre.leggauss(order);edges=np.asarray(breaks);half=np.diff(edges)/2
        energy=jnp.asarray(((edges[1:]+edges[:-1])[:,None]/2+half[:,None]*z).ravel())
        quad=jnp.asarray((half[:,None]*w).ravel())
        hats=jnp.stack([jnp.interp(energy,jnp.asarray(knots),jnp.eye(len(knots))[i]) for i in range(len(knots))])
        def evaluate(p,bins):
            heights=jnp.asarray([p[('flux',i)] for i in range(len(knots))])
            flux=heights@hats
            flux_norm=jnp.sum(jnp.diff(jnp.asarray(knots))*(heights[1:]+heights[:-1])/2) if normalize_flux else 1.
            weights=jnp.asarray([p[('target',t)] for t in targets])
            target_norm=jnp.sum(weights) if normalize_targets else 1.
            points=jnp.concatenate((jnp.tile(energy,len(bins))[:,None],jnp.repeat(bins,len(energy),axis=0)),axis=1)
            pieces=[]
            for (target,_),m,b in zip(labels,models,bindings):
                values=m.kernel({k:p[v] for k,v in b.items()},points).reshape(len(bins),len(energy))
                if moments:
                    pieces.append((values@(hats*quad).T).reshape(-1))
                else:
                    integral=jnp.sum(values*(quad*flux)[None,:],axis=1)/flux_norm
                    # One normalized target has exactly unit weight. Encode
                    # the algebraic identity so reverse AD also returns exact
                    # zero abundance dependence, without roundoff cancellation.
                    factor=1. if normalize_targets and len(targets)==1 else weights[targets.index(target)]/target_norm
                    pieces.append(factor*integral)
            return jnp.concatenate(pieces)
        return evaluate
    op=CompiledModel('explicit_component_flux_target_mixture','declared_recipe',anchor.reference_profile,
        anchor.interaction,'explicit_component_observables',anchor.point_coordinates[1:],anchor.measure,
        keys,selected,kernel(2*policy.order),kernel(policy.order),policy)
    safety=replace(op,kernel=kernel(2*policy.order,True),coarse_kernel=kernel(policy.order,True),free_parameters=physics)
    units=anchor.measure.units if normalize_flux else f'({anchor.measure.units}) * ({flux_units}) * GeV'
    metadata=ObservableMeasure(anchor.measure.coordinates,units,anchor.measure.normalization if normalize_targets else 'per_declared_ensemble',
        anchor.measure.kind,anchor.measure.units,anchor.measure.normalization,flux_units,normalize_flux,normalize_targets)
    return ComponentFluxMixture(tuple(labels),tuple(models),tuple(MappingProxyType(b) for b in bindings),tuple(knots),breaks,
        normalize_flux,normalize_targets,op,safety,metadata,False,targets,sources)


def compile_gvle_h1_native_sum(*, ibd_spec, nue_spec, numerics=None, free_parameters=None):
    """Restricted GVLE Default anti-nue H1 native-total recipe, no tune closure.

    H1 contains exactly one free proton and one electron. The SV adapter's
    per-free-proton result therefore equals one-H1's proton contribution, with
    factor one. This explicit identity is restricted here to H1; it never
    relabels a generic nuclear normalization. NuElectron keeps native y cuts.
    """
    if ibd_spec['algorithm']!='genie::StrumiaVissaniIBDPXSec' or nue_spec['algorithm']!='genie::NuElectronPXSec':
        raise ValueError('The H1 native recipe requires exactly SV IBD and NuElectron')
    if ibd_spec['configuration']!='Default' or nue_spec['configuration']!='Default':
        raise ValueError('The enumerated GVLE H1 recipe requires Default configurations')
    policy=Numerics() if numerics is None else numerics
    proton=Target(2212,1,1,'nucleon');hydrogen=Target(1000010010,1,1)
    sv=compile_model(ibd_spec,interaction=Interaction(-12,Current.CC,proton,'IBD',2212),observable='total',numerics=policy)
    ne=compile_model(nue_spec,interaction=Interaction(-12,Current.MIXED,hydrogen,'NuElectron'),observable='native_total',numerics=policy)
    sv=replace(sv,interaction=replace(sv.interaction,target=hydrogen),
        measure=Measure((),'GeV^-2','per_nucleus',kind='total',support_description='H1 only: one free proton per H1 nucleus; factor one'),
        reference_profile=sv.reference_profile+'; explicit H1 one-proton number identity')
    def clamp(model):
        def wrapped(fn):
            def kernel(p,x):
                raw=fn(p,x)
                return jnp.where(jnp.isfinite(raw),jnp.maximum(raw,0.),raw)
            return jax.jit(kernel)
        return replace(model,kernel=wrapped(model.kernel),coarse_kernel=wrapped(model.coarse_kernel) if model.coarse_kernel else None)
    return compile_sum({'ibd':clamp(sv),'nue':clamp(ne)},required_components=('ibd','nue'),free_parameters=free_parameters)
