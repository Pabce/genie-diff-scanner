"""Checked total-only H3 species and explicit hit-frame composition."""
from dataclasses import dataclass
import math

import jax
import jax.numpy as jnp

from .compiled import CompiledModel, Numerics
from .contracts import Current, Interaction, Measure, Parameter, Prediction, Status
from ..models import anomaly_gamma

ALGORITHM='genie::H3AMNuGammaPXSec'
KEYS=('AMNuGamma-Gw',)
SPECIES=(2212,2112)
DIRECT_CLUSTERS=(2000000200,2000000201,2000000202)
CONSTANTS={'mean_nucleon_mass':.938918747,'cm2_in_gev_minus2':2.568189462691132e27}


@dataclass(frozen=True)
class CompiledAnomalyGamma(CompiledModel):
    requires_checked_composition=True
    parameter_registry: tuple=()
    species: tuple=()
    frame: str=''
    components_kernel: object=None
    minimum_energy: float=0.
    flux_cutoffs: tuple=()

    def flux_energy_breaks(self, bounds):
        if bounds[0]<self.minimum_energy:
            raise ValueError('Flux support extends below the declared probe mass')
        return tuple(edge for edge in self.flux_cutoffs if bounds[0]<edge<bounds[1])

    def components(self, parameters, points):
        p,x=self._validate(parameters,points)
        return self._components(p,x)

    def _components(self,p,x):
        value=self.components_kernel(p,x)
        status=jnp.where(~jnp.isfinite(value),Status.NONCONVERGED,
                         jnp.where(value==0,Status.PHYSICAL_ZERO,Status.OK))
        status=jnp.where((~jnp.isfinite(x[:,0])|(x[:,0]<self.minimum_energy))[None,:],Status.INVALID_INPUT,status)
        return Prediction(value,status,status,jnp.zeros_like(value))

    def _prediction(self, parameters, points):
        part=self._components(parameters,points)
        value=part.total
        status=jnp.max(part.value_status,axis=0)
        status=jnp.where(status<=Status.PHYSICAL_ZERO,
                         jnp.where(jnp.isfinite(value),jnp.where(value==0,Status.PHYSICAL_ZERO,Status.OK),
                                   Status.NONCONVERGED),status)
        return Prediction(value[None,:],status[None,:],status[None,:],jnp.zeros_like(value[None,:]))

    def _selected(self,parameters,points):
        if len(set(self.free_parameters))!=len(self.free_parameters) or not set(self.free_parameters)<=set(KEYS):
            raise ValueError('Select unique owning H3 XML coordinates')
        return super()._selected(parameters,points)


def _boost(species, frame, motions):
    if frame!='moving_hit_lab':
        if motions:
            raise ValueError('Only moving-hit lab frame uses a motion declaration')
        return tuple((1.,0.,1.) for _ in species)
    if set(motions)!={str(k) for k in species}:
        raise ValueError('Each selected species requires an explicit hit four-momentum')
    out=[]
    for hit in species:
        d=motions[str(hit)]
        if set(d)!={'mass_GeV','momentum_GeV'}:
            raise ValueError('Explicit positive rest mass and Cartesian momentum required')
        mass=d['mass_GeV']
        momentum=tuple(d['momentum_GeV'])
        if len(momentum)!=3 or any(type(v) not in (int,float) or not math.isfinite(v)
                                   for v in (mass,*momentum)) or mass<=0:
            raise ValueError('Explicit finite hit state required')
        px,py,pz=momentum
        et=math.hypot(mass,px,py)
        e=math.hypot(et,pz)
        minus=(et/(e+pz))*et if pz>=0 else e-pz
        factor=minus/mass
        if not math.isfinite(factor) or factor<=0:
            raise ValueError('Nonrepresentable hit-frame conversion')
        pz_scale=pz/mass
        transverse=et/mass
        if not math.isfinite(pz_scale) or not math.isfinite(transverse):
            raise ValueError('Nonrepresentable hit momentum/mass ratio')
        out.append((factor,pz_scale,transverse))
    return tuple(out)


def _cutoff_energies(frame,probe_mass,boosts,cutoff):
    """Solve each source cutoff in the declared flux coordinate."""
    if frame!='moving_hit_lab' or probe_mass==0:
        return tuple(sorted({cutoff/factor for factor,_,_ in boosts}))
    roots=set()
    for _,pz_scale,transverse in boosts:
        minimum=probe_mass*transverse
        if minimum>=cutoff:
            continue
        # With E=m cosh(eta) and p=m sinh(eta), the rest energy is
        # minimum*cosh(eta-hit_rapidity), with eta nonnegative.
        rapidity=math.asinh(pz_scale/transverse)
        # log((C+sqrt(C*C-minimum*minimum))/minimum) avoids a large ratio.
        extent=math.log(cutoff+math.sqrt((cutoff-minimum)*(cutoff+minimum)))-math.log(minimum)
        for eta in (rapidity-extent,rapidity+extent):
            if eta>=0:
                roots.add(math.exp(math.log(probe_mass)+eta-math.log(2.))*(1+math.exp(-2*eta)))
    return tuple(sorted(roots))



def compile_anomaly_gamma(spec,*,interaction,observable,numerics=None,free_parameters=None):
    """Bind a single native hit or the explicit source-complete species sum."""
    if not jax.config.x64_enabled:
        raise ValueError('H3 requires JAX x64')
    expected={'schema_version','family_contract','algorithm','configuration','reference_profile',
              'parameters','assets','constants','selectors'}
    if (set(spec)!=expected or type(spec['schema_version']) is not int or spec['schema_version']!=1 or
            spec['family_contract']!='heading18-v1' or
            (spec['algorithm'],spec['configuration'])!=(ALGORITHM,'Default')):
        raise ValueError('Explicit heading18-v1 H3 manifest required')
    if not isinstance(spec['reference_profile'],str) or not spec['reference_profile'].strip():
        raise ValueError('Explicit H3 reference profile required')
    if not isinstance(interaction,Interaction):
        raise TypeError('Typed Interaction required')
    if (interaction.process!='AMNuGamma' or
            interaction.native_channel is not None or interaction.probe_pdg==0
            or type(interaction.probe_pdg) is not int or interaction.target.kind=='electron'):
        raise NotImplementedError('Explicit native H3 probe/nucleon context required')
    if observable not in ('total','species_sum_total'):
        raise NotImplementedError('H3 is total-only. The native differential is a placeholder')
    if numerics is not None and (type(numerics) is not Numerics or numerics!=Numerics()):
        raise ValueError('The analytic H3 total needs no numerical rule override')
    if spec['assets']:
        raise ValueError('H3 has no external asset')
    p=spec['parameters']
    if set(p)!=set(KEYS) or any(type(v) not in (int,float) or not math.isfinite(v) for v in p.values()):
        raise ValueError('Exact finite H3 XML control required')
    selected=KEYS if free_parameters is None else tuple(free_parameters)
    if len(set(selected))!=len(selected) or not set(selected)<=set(KEYS):
        raise ValueError('Select unique owning H3 XML coordinates')
    constants=dict(spec['constants'])
    if constants!=CONSTANTS:
        raise ValueError('Explicit pinned H3 constants required')
    selectors=spec['selectors']
    if set(selectors)!={'assume_free_nucleon','frame','hit_states','probe_mass_GeV'} or type(selectors['assume_free_nucleon']) is not bool:
        raise ValueError('Explicit H3 free-nucleon and hit-frame selectors required')
    frame=selectors['frame']
    if frame not in ('hit_rest','stationary_lab','moving_hit_lab'):
        raise ValueError('Choose explicit H3 hit-rest or lab frame')

    probe_mass=selectors['probe_mass_GeV']
    known={11:.0005109989461,12:0.,13:.1056583745,14:0.,15:1.77686,16:0.}
    if (type(probe_mass) not in (int,float) or not math.isfinite(probe_mass) or probe_mass<0 or
            (abs(interaction.probe_pdg) in known and probe_mass!=known[abs(interaction.probe_pdg)])):
        raise ValueError('Explicit source-consistent probe mass required')
    target=interaction.target
    counts={2212:target.Z,2112:target.A-target.Z} if target.kind=='nucleus' else {2212:0,2112:0}
    free=selectors['assume_free_nucleon']
    if observable=='species_sum_total':
        if interaction.current!=Current.NC or interaction.hit_pdg is not None or free:
            raise ValueError('The generated nuclear H3 sum requires NC and chooses each species once')
        species=tuple(k for k in SPECIES if counts[k]>0)
        if not species:
            raise NotImplementedError('The native list emits no H3 species for this bare target')
    else:
        hit=interaction.hit_pdg
        if type(hit) is not int or hit not in SPECIES+DIRECT_CLUSTERS:
            raise ValueError('Direct H3 total requires a registered nucleon or dinucleon hit')
        if hit in DIRECT_CLUSTERS and target.kind!='nucleus':
            raise ValueError('A native dinucleon cluster requires a nuclear target')
        species=(hit,)
    boosts=_boost(species,frame,selectors['hit_states'])
    center_counts=tuple(1 if free else counts[2212 if k==2212 else 2112] for k in species)

    @jax.jit
    def pieces(parameters,points):
        energy=points[:,0]
        def contribution(hit,centers,boost):
            factor,pz_scale,_=boost
            if frame=='moving_hit_lab' and probe_mass>0:
                ratio=probe_mass/jnp.maximum(energy,probe_mass)
                beta=jnp.sqrt((1-ratio)*(1+ratio))
                factor+=pz_scale*ratio*ratio/(1+beta)
            above=energy>1/factor
            boosted=jnp.where(above,0.,energy)*factor
            rest=jnp.where(above,1.,boosted)
            if frame!='hit_rest' and probe_mass>0:
                rest=jnp.where(energy>=probe_mass,rest,jnp.nan)
            return anomaly_gamma.total(parameters,rest,target=target,hit_pdg=2212 if hit==2212 else 2112,
                probe_pdg=interaction.probe_pdg,assume_free_nucleon=True,allow_other_probes=True,**constants)*centers
        return jnp.stack(tuple(contribution(*args) for args in zip(species,center_counts,boosts)))

    cluster=species[0] in DIRECT_CLUSTERS
    rest_axis='hit_cluster_rest_energy_GeV' if cluster else 'hit_nucleon_rest_energy_GeV'
    axes=(rest_axis,) if frame=='hit_rest' else ('energy_GeV',)
    norm='per_nucleon' if free or target.kind=='nucleon' else 'per_nucleus'
    support='Native nucleon formula evaluated in the declared dinucleon rest frame' if cluster else ''
    return CompiledAnomalyGamma(ALGORITHM,'Default',spec['reference_profile'],interaction,observable,axes,
        Measure((),'GeV^-2',norm,kind='total',support_description=support),KEYS,selected,
        jax.jit(lambda p,x:jnp.sum(pieces(p,x),axis=0)),
        parameter_registry=(Parameter(ALGORITHM+'/Default','resolved XML',KEYS[0],activity='active',units='dimensionless'),),
        species=species,frame=frame,components_kernel=pieces,
        minimum_energy=probe_mass if frame!='hit_rest' else 0.,
        flux_cutoffs=_cutoff_energies(frame,probe_mass,boosts,constants['mean_nucleon_mass']/2))
