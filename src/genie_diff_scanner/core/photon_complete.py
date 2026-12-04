"""Complete-chart checked PhotonCOH and PhotonRES observables."""
from dataclasses import dataclass
import hashlib
import math

import jax
import jax.numpy as jnp
import numpy as np

from .contracts import Interaction, Measure, Parameter, Prediction, Status
from .photon import (BORN, COH, COHERENT, COH_POINT, COH_TOTAL, FINAL_MASSES,
                     HIT_MASSES, INTEGRATOR, RES, RES_BIN, RES_POINT,
                     SF_NAMES, CompiledPhoton, PhotonNumerics, _batch, _direct_outgoing, _near)
from ..assets import photon_sf
from ..models import high_energy_born as born
from ..models import photon_coherent_full as coh_full
from ..models import photon_coherent_literal as coh_literal
from ..models import photon_res_full as res_full
from ..models.photon_res import KEYS
from ..numerics.genie_spline import evaluate


COH_BIN = 'n1n2n3_bin'
RES_TOTAL = 'support_split_total'
NATIVE_CUT = 'native_count_cut_total'
LITERAL_POINT = 'literal_native_density'


@dataclass(frozen=True)
class CompletePhoton(CompiledPhoton):
    tie_columns: object = None
    flux_domain_guard: object = None

    def validate_flux_domain(self, parameters, energy_bounds, bins, *, free_parameters):
        if self.flux_domain_guard is not None:
            self.flux_domain_guard(parameters,energy_bounds,bins,free_parameters)

    def _prediction(self, parameters, points):
        result = super()._prediction(parameters, points)
        if self.tie_columns is not None and self.free_parameters:
            mask = self.tie_columns(parameters, points)
            selected = jnp.asarray([k in self.free_parameters for k in self.parameter_names])
            tie = jnp.any(mask & selected[None,:], axis=1)[None,:]
            gradient = jnp.where(tie & (result.value_status<=Status.PHYSICAL_ZERO),
                                 Status.UNDEFINED_DERIVATIVE,result.gradient_status)
            return result._replace(gradient_status=gradient)
        return result


def _res_tables(assets):
    if (set(assets)!={'directory','source_commit','sha256'} or
            not isinstance(assets['directory'],str) or not assets['directory'] or
            not isinstance(assets['source_commit'],str) or not assets['source_commit'].strip()):
        raise ValueError('Explicit source and directory of the twelve external SF tables required')
    hashes=dict(assets['sha256'])
    if set(hashes)!=SF_NAMES or any(not isinstance(x,str) or len(x)!=hashlib.sha256().digest_size*2
                                    or any(c not in '0123456789abcdef' for c in x) for x in hashes.values()):
        raise ValueError('Every required native SF table must have an exact SHA-256')
    return photon_sf.load(assets['directory'],expected_hashes=hashes)



class DivergentPhotonFlux(ValueError):
    """Required PhotonRES child is nonintegrable on a positive-measure energy interval."""
    status=Status.DIVERGENT


def _nonzero_sf_intervals(spline):
    knots=np.asarray(spline.x)
    y=np.asarray(spline.y)
    nonzero=np.abs(y)>=.001*np.finfo(np.float64).eps
    live=nonzero[:-1]|nonzero[1:]
    starts=np.flatnonzero(live&~np.r_[False,live[:-1]])
    ends=np.flatnonzero(live&~np.r_[live[1:],False])+1
    return tuple(zip(knots[starts],knots[ends]))


def _log_one_plus_exp(x):
    return max(x,0.)+math.log1p(math.exp(-abs(x)))


def _res_flux_guard(spline,m,pion,binned,native_threshold):
    # In an open spline panel a nonzero polynomial has only isolated
    # zeros. Adjacent nonzero panels may be united for this existence test.
    sf_intervals=_nonzero_sf_intervals(spline)
    log_factor=math.log(2/m)

    def guard(p,energy_bounds,bins,selected):
        w,q,floor=(float(p[k]) for k in KEYS)
        if q<=0 or (pion and w>m):
            return
        lo=max(float(energy_bounds[0]),q/(2*m),native_threshold)
        hi=float(energy_bounds[1])
        if lo>=hi or hi<=0:
            return
        logq=math.log(q)-math.log(2*m)
        for box in bins:
            if binned:
                n1lo,n1hi,n2lo,n2hi=map(float,box)
                if not -1<=n1lo<n1hi<=1 or not 0<=n2lo<n2hi<=1:
                    continue
            else:
                n2lo,n2hi=0.,1.
            def log_ratio(loge,edge):
                return -_log_one_plus_exp(loge+log_factor)-(1-edge)*(logq-loge)

            for xlo,xhi in sf_intervals:
                low=max(lo,m/2*(1/xhi-1))
                limit=max(xlo,floor)
                if limit>=xhi:
                    continue
                high=min(hi,m/2*(1/limit-1))
                if not low<high:
                    continue
                a,b=math.log(low),math.log(high)
                edges=[a,b]
                for n2 in (n2lo,n2hi):
                    turning=math.log1p(-n2)-math.log(n2)-log_factor if 0<n2<1 else a
                    pieces=[a,turning,b] if a<turning<b else [a,b]
                    edges.extend(pieces)
                    for l,r in zip(pieces,pieces[1:]):
                        left,right=log_ratio(l,n2),log_ratio(r,n2)
                        if (left<0<right) or (right<0<left):
                            # Monotone on each side of the sole stationary point.
                            for _ in range(60):
                                mid=(l+r)/2
                                if (log_ratio(mid,n2)>0)==(left>0):
                                    l=mid
                                else:
                                    r=mid
                            edges.append((l+r)/2)
                edges=sorted(set(edges))
                for left,right in zip(edges,edges[1:]):
                    mid=(left+right)/2
                    if log_ratio(mid,n2lo)>0 and log_ratio(mid,n2hi)<0:
                        raise DivergentPhotonFlux('DIVERGENT PhotonRES child on an open flux-energy interval')
                # At isolated tangency a finite flux value can exist, but a
                # selected moving Q2 edge can open a divergent interval.
                if 'Q2Grid-Min' in selected:
                    for edge in edges[1:-1]:
                        lower,upper=log_ratio(edge,n2lo),log_ratio(edge,n2hi)
                        tol=32*np.finfo(np.float64).eps*max(1.,abs(edge))
                        if lower>=-tol and upper<=tol and min(abs(lower),abs(upper))<=tol:
                            raise ValueError('PhotonRES flux derivative at a pole/chart tangency')
    return guard


def _nearest_knot(spline,x):
    right=jnp.clip(jnp.searchsorted(spline.x,x,side='left'),1,spline.x.size-1)
    left=right-1
    index=jnp.where(abs(x-spline.x[left])<=abs(x-spline.x[right]),left,right)
    return index,spline.x[index]


def _table_event(spline,x,*,derivative):
    i,knot=_nearest_knot(spline,x)
    l=res_full._side_value(spline,knot,False)
    r=res_full._side_value(spline,knot,True)
    nonsmooth=~_near(l,r)
    if derivative:
        dl=res_full._side_slope(spline,knot,False)
        dr=res_full._side_slope(spline,knot,True)
        # The native cubic spline is C1 between two ordinary cubic
        # segments. Check one-sided slopes only at a fallback/range join.
        eps=.001*jnp.finfo(jnp.float64).eps
        cubic=(i>0)&(i<spline.x.size-1)&jnp.all(
            jnp.abs(spline.y[jnp.clip(i+jnp.asarray([-1,0,1]),0,spline.x.size-1)])>=eps)
        nonsmooth |= ~cubic & ~_near(dl,dr)
    return _near(x,knot)&nonsmooth

def _res_bind(spec, interaction, observable, numerics):
    target=interaction.target
    if (interaction.process!='PhotonResonance' or interaction.hit_pdg not in HIT_MASSES
            or target.kind=='electron'):
        raise ValueError('PhotonRES requires an explicit stationary p/n hit and signed outgoing tag')
    if target.kind=='nucleon' and interaction.hit_pdg!=target.pdg:
        raise ValueError('A bare target must match the selected hit')
    if observable not in (RES_POINT,LITERAL_POINT,RES_BIN,RES_TOTAL,NATIVE_CUT):
        raise NotImplementedError('Choose native-chart density, finite bin, support total or literal count/cut')
    fixed={'born':BORN._asdict(),'hit_masses_GeV':{str(k):v for k,v in HIT_MASSES.items()},
           'outgoing_masses_GeV':{str(k):v for k,v in FINAL_MASSES.items()}}
    if spec['constants']!=fixed:
        raise ValueError('Explicit pinned PhotonRES masses and constants required')
    hit,probe=interaction.hit_pdg,interaction.probe_pdg
    tag,outgoing_mass=_direct_outgoing(interaction.native_channel,spec['selectors'].get('direct_outgoing_mass_GeV'))
    spline=_res_tables(spec['assets'])[(hit,probe)]
    pion=tag in (111,211,-211)
    free=spec['selectors']['assume_free_nucleon'] and observable!=NATIVE_CUT
    literal=observable in (LITERAL_POINT,NATIVE_CUT)
    native_bare=literal and target.kind=='nucleon'
    count=1 if free else target.Z if hit==2212 else target.A-target.Z
    options=dict(hit_mass=HIT_MASSES[hit],outgoing_mass=outgoing_mass,
                 outgoing_pdg=tag,probe_pdg=probe,constants=BORN,count=count)
    m,ml=options['hit_mass'],options['outgoing_mass']
    point=observable in (RES_POINT,LITERAL_POINT)
    binned=observable==RES_BIN
    native_cut=observable==NATIVE_CUT
    # Native KPhaseSpace uses the stationary selected hit for PhotonRES.
    threshold=max(0.,(ml*ml-m*m)/(2*m))

    def bounds(row):
        return jnp.reshape(row[1:],(2,2)) if binned else ((-1.,1.),(0.,1.))

    def build(order):
        def row(p,x):
            result=res_full.prediction(spline,p,x[0],bounds=bounds(x),order=(order,order),**options)
            if native_cut:
                below=(x[0]<=threshold)&(result.value_status!=Status.INVALID_INPUT)
                result=result._replace(values=jnp.where(below,0.,result.values),
                                       value_status=jnp.where(below,Status.PHYSICAL_ZERO,result.value_status),
                                       gradient_status=jnp.where(below,Status.PHYSICAL_ZERO,result.gradient_status))
            if native_bare:
                result=_native_res_veto(result)
            return result
        return _batch(row)

    @jax.jit
    def ties(p,points):
        def one(x):
            box=((x[1],x[1]),(x[2],x[2])) if point else bounds(x)
            g=res_full.geometry(spline,p,x[0],hit_mass=m,outgoing_mass=ml,pion=pion,bounds=box)
            w,_,floor=(p[k] for k in KEYS)
            wn,lo,_,mass,sfmin=g.lower_candidates
            hi,sfmax=g.upper_candidates
            if point:
                a,b=x[1:]
                z=jnp.exp(jnp.log(g.x0)-jnp.log(g.x0)*b)
                floor_tie=_near(z,floor)
                w_tie=pion&(w>0)&_near(z,wn)
                floor_open=(z>=floor)|floor_tie
                w_open=(not pion)|(w<=0)|(z>=wn)|w_tie
                interference=abs(tag)+1==abs(probe)
                matrix=res_full._amplitude(z*g.s,a,ml,interference,BORN)
                sf=evaluate(spline,z)
                active=(count!=0)&(matrix!=0)&(sf!=0)
                cut=floor_tie&w_open&active
                wcut=w_tie&floor_open&active
                table_tie=_table_event(spline,z,derivative=True)&floor_open&w_open&(z>mass)
                mass_tie=_near(z,mass)&floor_open&w_open&(sf!=0)
                can_move=(b!=1)&((a!=1)|interference)&(count!=0)
                q_tie=can_move&(cut|wcut|table_tie|mass_tie|_near(z,g.pole))
                return jnp.asarray([wcut,q_tie,cut])
            wl=pion&(w>0)&_near(g.lower,wn)
            ql=_near(g.lower,lo)&(jnp.asarray(box)[1,0]!=1)
            qh=_near(g.upper,hi)&(jnp.asarray(box)[1,1]!=1)
            fl=_near(g.lower,floor)
            collision=_near(g.lower,g.upper)
            def competing(edge, candidates):
                return jnp.sum(_near(edge,candidates))>1
            regular=(g.lower<=g.upper)&(jnp.asarray(box)[0,0]<jnp.asarray(box)[0,1])
            lower_event=collision|competing(g.lower,g.lower_candidates)|_table_event(spline,g.lower,derivative=False)
            upper_event=collision|_near(hi,sfmax)|_table_event(spline,g.upper,derivative=False)
            # A mass opening has zero amplitude. At this particular lower
            # boundary the integral has equal zero first derivatives.
            lower_event &= ~_near(g.lower,mass)
            return regular & jnp.asarray([wl&lower_event,(ql&lower_event)|(qh&upper_event),fl&lower_event])
        return jax.vmap(one)(points)

    if point:
        def row(p,x):
            result=res_full.point(spline,p,*x,**options)
            return _native_res_veto(result) if native_bare else result
        primary=_batch(row)
        refinement=None
        coordinates=('energy_GeV','n1','n2')
        axes=('n1','n2')
    else:
        primary,refinement=build(2*numerics.order),build(numerics.order)
        coordinates=('energy_GeV','n1_lower','n1_upper','n2_lower','n2_upper') if binned else ('energy_GeV',)
        axes=()
    kind='density' if point else 'integral' if binned else 'total'
    norm='per_nucleon' if free or target.kind=='nucleon' else 'per_nucleus'
    flux_guard=None if point or native_bare or count==0 or m<=ml else _res_flux_guard(
        spline,m,pion,binned,threshold if native_cut else 0.)
    return (primary,refinement,None if native_bare else ties,coordinates,
            Measure(axes,'GeV^-2',norm,kind=kind),KEYS,(() if pion else (KEYS[0],)),flux_guard)


def _native_res_veto(result):
    # A Target copy preserves the hit only for ions. The directly
    # constructed bare-PDG state is vetoed before the SF lookup.
    valid=result.value_status!=Status.INVALID_INPUT
    status=jnp.where(valid,Status.PHYSICAL_ZERO,Status.INVALID_INPUT)
    return result._replace(values=jnp.where(valid,0.,jnp.nan),value_status=status,gradient_status=status)


def _coh_bind(spec, interaction, observable, numerics):
    if (interaction.process!='PhotonCoherent' or interaction.hit_pdg is not None or
            interaction.native_channel is not None):
        raise ValueError('PhotonCOH requires an explicit ion without a hit or outgoing tag')
    if observable not in (COH_POINT,COH_BIN,COH_TOTAL,LITERAL_POINT):
        raise NotImplementedError('Choose native/physical density, finite chart bin or full physical total')
    constants=COHERENT._asdict()
    constants['born']=BORN._asdict()
    if spec['constants']!=constants or set(spec['assets']) not in (set(),{'literal_born'}):
        raise ValueError('Explicit PhotonCOH constants and only a separately declared literal asset allowed')
    opts=dict(target=interaction.target,probe_pdg=interaction.probe_pdg,constants=COHERENT,
              assume_free_nucleon=spec['selectors']['assume_free_nucleon'])
    if interaction.target.kind!='nucleus':
        if observable!=LITERAL_POINT:
            raise NotImplementedError('No positive coherent target mass for a native bare PDG')
        def bare(p,x):
            valid=jnp.all(jnp.isfinite(x))&(x[0]>0)&(abs(x[1])<=1)&jnp.all(x[2:]>=0)&jnp.all(x[2:]<=1)
            status=jnp.where(valid,Status.UNQUALIFIED,Status.INVALID_INPUT)[None]
            return Prediction(jnp.full((1,),jnp.nan),status,status,jnp.full((1,),jnp.nan))
        return (_batch(bare),None,None,('energy_GeV','n1','n2','n3'),
                Measure(('n1','n2','n3'),'GeV^-2','per_nucleus'),(),(),None)
    if observable in (COH_POINT,LITERAL_POINT):
        if observable==LITERAL_POINT:
            if 'literal_born' not in spec['assets']:
                raise ValueError('Literal PhotonCOH requires the explicit system-only Born arithmetic asset')
            arithmetic=coh_literal.load_arithmetic(spec['assets']['literal_born'])
            c=born.couplings(BORN)
            opts.update(arithmetic=arithmetic,
                        amplitude_constants=(float(born.rho2(c.alpha)),float(jnp.real(c.sw2))))
            density=coh_literal.prediction
        else:
            density=coh_full.point
        return (_batch(lambda p,x:density(p,*x,**opts)),None,None,
                ('energy_GeV','n1','n2','n3'),Measure(('n1','n2','n3'),'GeV^-2','per_nucleus'),(),(),None)
    binned=observable==COH_BIN
    def build(orders):
        return _batch(lambda p,x:coh_full.prediction(
            p,x[0],bounds=jnp.reshape(x[1:],(3,2)) if binned else ((-1.,1.),(0.,1.),(0.,1.)),
            orders=orders,**opts))
    n=numerics.order
    coordinates=('energy_GeV','n1_lower','n1_upper','n2_lower','n2_upper','n3_lower','n3_upper') if binned else ('energy_GeV',)
    return (build((8*n,4*n,4*n)),build((6*n,3*n,3*n)),None,coordinates,
            Measure((),'GeV^-2','per_nucleus',kind='integral' if binned else 'total'),(),(),None)


def compile_complete_photon(spec, *, interaction, observable, numerics=None, free_parameters=None):
    if not jax.config.x64_enabled:
        raise ValueError('Photon requires JAX x64')
    expected={'schema_version','family_contract','algorithm','configuration','reference_profile',
              'parameters','selectors','assets','constants'}
    if (set(spec)!=expected or type(spec['schema_version']) is not int or spec['schema_version']!=1
            or spec['family_contract']!='heading18-v1' or spec['configuration']!='Default'):
        raise ValueError('Exact heading18-v1 photon manifest required')
    algorithm=spec['algorithm']
    if algorithm not in (RES,COH):
        raise NotImplementedError('Only source-defined PhotonRES and PhotonCOH')
    if not isinstance(spec['reference_profile'],str) or not spec['reference_profile'].strip():
        raise ValueError('Explicit reference profile required')
    if not isinstance(interaction,Interaction):
        raise TypeError('Typed Interaction required')
    if (type(interaction.probe_pdg) is not int or
            abs(interaction.probe_pdg) not in ((12,14,16) if algorithm==RES else (11,12,13,14,15,16))):
        raise NotImplementedError('Explicit source-mapped signed probe required')
    selectors=spec['selectors']
    optional={'direct_outgoing_mass_GeV'} if algorithm==RES else set()
    if (set(selectors)-optional!={'XSec-Integrator','assume_free_nucleon'} or
            selectors['XSec-Integrator']!=INTEGRATOR or type(selectors['assume_free_nucleon']) is not bool):
        raise ValueError('Explicit native integrator and free-nucleon selector required')
    numerics=PhotonNumerics() if numerics is None else numerics
    if not isinstance(numerics,PhotonNumerics):
        raise TypeError('Typed PhotonNumerics required')
    bind=_res_bind if algorithm==RES else _coh_bind
    primary,refinement,ties,coordinates,measure,keys,inactive,flux_guard=bind(spec,interaction,observable,numerics)
    params=spec['parameters']
    if set(params)!=set(keys) or any(type(v) not in (int,float) or not math.isfinite(v) for v in params.values()):
        raise ValueError('Exact finite owning XML coordinates required')
    active=tuple(k for k in keys if k not in inactive)
    selected=active if free_parameters is None else tuple(free_parameters)
    if len(set(selected))!=len(selected) or not set(selected)<=set(active):
        raise ValueError('Select unique active owning XML coordinates')
    units=dict(zip(KEYS,('GeV','GeV^2','dimensionless')))
    registry=tuple(Parameter(algorithm+'/Default','resolved XML',k,units=units[k],
                             activity='inactive' if k in inactive else 'active') for k in keys)
    return CompletePhoton(algorithm,'Default',spec['reference_profile'],interaction,observable,
                          coordinates,measure,keys,selected,jax.jit(lambda p,x:primary(p,x).values[0]),
                          jax.jit(lambda p,x:refinement(p,x).values[0]) if refinement is not None and keys else None,
                          numerics,primary,refinement,None,inactive,registry,tie_columns=ties,flux_domain_guard=flux_guard)
