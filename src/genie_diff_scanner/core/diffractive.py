"""Checked current-state Rein diffraction; no history-dependent native integral."""
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path

import jax
import jax.numpy as jnp
from .coherent_current import is_native_weak_mix
from .compiled import CompiledModel, Numerics
from .contracts import Current, Interaction, Measure, Parameter, Prediction, Status
from ..models import diffractive_rein as point, diffractive_rein_integrals as base
from ..models import diffractive_rein_split_integrals as split
from ..models.inelastic_phase_space import Constants as PhaseConstants

ALGORITHM = 'genie::ReinDFRPXSec'
POINT = 'd3Sigma_dxdy_dt'
TOTAL = 'current_state_total'
BIN = 'xyt_bin'
FULL_TOTAL = 'full_support_total'
PHYSICAL_BIN = 'physical_xyt_bin'
PHYSICAL_POINT = 'physical_d3Sigma_dxdy_dt'
CAP = 'phase::DFR-t-max'
ICAP = 'integrator::DFR-t-max'
EM_FLOOR = point.EM_FLOOR
NATIVE_HEAD = 'b230cbdd6b35bedcd0725cd0962a9ff57d58d695'
ASSET_SHA256 = '06bd25f13b26e27121e8cb430e673284ff65f7cae523a3702c14dad0808983c3'


@dataclass(frozen=True)
class DiffractiveNumerics(Numerics):
    order: int = 64
    relative_tolerance: float = 2e-6
    absolute_tolerance: float = 1e-30
    fine_order: int = 96
    derivative_tolerance: float = 2e-5

    def __post_init__(self):
        super().__post_init__()
        if type(self.fine_order) is not int or self.fine_order <= self.order:
            raise ValueError('Fine order must be an integer above coarse order')
        if not math.isfinite(self.derivative_tolerance) or self.derivative_tolerance <= 0:
            raise ValueError('Positive finite derivative tolerance required')


@dataclass(frozen=True)
class CompiledDiffractive(CompiledModel):
    requires_checked_composition = True
    prediction_kernel: object = None
    coarse_prediction_kernel: object = None
    derivative_domain: object = None
    boundary_cap_coordinates: tuple = ()
    parameter_registry: tuple[Parameter, ...] = ()
    fixed_geometry_xml: bool = False
    em_floor_mass: float | None = None
    em_floor_tie_kernel: object = None

    def raw_prediction(self, parameters, points):
        p, x = self._validate(parameters, points)
        return self.prediction_kernel(p, x)

    def _prediction(self, parameters, points):
        fine = self.prediction_kernel(parameters, points)
        if self.coarse_prediction_kernel is None:
            if self.fixed_geometry_xml:
                # Only the phase cap can change this point's support at fixed
                # kinematics. An excluded or identically zero point is smooth.
                cap_jump=(points[:,3]==parameters[CAP])[None,:]&(fine.value_status==Status.OK)
                cutoff=cap_jump & (CAP in self.free_parameters)
                if self.em_floor_mass is not None and EM_FLOOR in self.free_parameters:
                    q2=(2*self.em_floor_mass*points[:,0]*points[:,1]*points[:,2])[None,:]
                    cutoff |= (parameters[EM_FLOOR]>=0)&(q2==parameters[EM_FLOOR])&(fine.value_status==Status.OK)
                gradient=jnp.where(cutoff, Status.UNDEFINED_DERIVATIVE,fine.value_status)
                return fine._replace(gradient_status=gradient)
            return fine
        coarse = self.coarse_prediction_kernel(parameters, points)
        valid = (fine.value_status <= Status.PHYSICAL_ZERO) & (coarse.value_status <= Status.PHYSICAL_ZERO)
        error = jnp.where(valid, jnp.abs(fine.values-coarse.values), jnp.nan)
        converged = error <= self.numerics.absolute_tolerance + self.numerics.relative_tolerance*jnp.abs(fine.values)
        status = jnp.where((fine.value_status <= Status.PHYSICAL_ZERO) & ~valid, coarse.value_status, fine.value_status)
        status = jnp.where(valid & ~converged, Status.NONCONVERGED, status)
        gradient = jnp.where((fine.gradient_status == Status.UNQUALIFIED) & self.derivative_domain(parameters, points)[None, :],
                             status, fine.gradient_status)
        gradient = jnp.where((gradient <= Status.PHYSICAL_ZERO) & (coarse.gradient_status == Status.UNDEFINED_DERIVATIVE),
                             Status.UNDEFINED_DERIVATIVE, gradient)
        if self.boundary_cap_coordinates and not set(self.free_parameters).intersection(self.boundary_cap_coordinates):
            gradient=jnp.where((gradient==Status.UNDEFINED_DERIVATIVE)&(status<=Status.PHYSICAL_ZERO),status,gradient)
        if self.em_floor_tie_kernel is not None and EM_FLOOR in self.free_parameters:
            floor_tie=self.em_floor_tie_kernel(parameters,points)[None,:]
            gradient=jnp.where((gradient<=Status.PHYSICAL_ZERO)&floor_tie,Status.UNDEFINED_DERIVATIVE,gradient)
        gradient = jnp.where(status > Status.PHYSICAL_ZERO, status, gradient)
        return Prediction(fine.values, status, gradient, error)

    def _operators(self, parameters, points):
        if len(set(self.free_parameters)) != len(self.free_parameters) or not set(self.free_parameters) <= set(self.parameter_names):
            raise ValueError('Unique represented XML coordinates required')
        p, x = self._validate(parameters, points)
        result = self._prediction(p, x)
        if not bool(jnp.all(result.gradient_status <= Status.PHYSICAL_ZERO)):
            raise ValueError('Derivative unavailable for this status or unqualified geometry')
        vector = jnp.asarray([p[k] for k in self.free_parameters], dtype=jnp.float64)
        def bind(kernel):
            return lambda selected: kernel({**p, **dict(zip(self.free_parameters, selected))}, x)
        scale = jnp.maximum(jnp.abs(vector), .1)
        budget = self.numerics.absolute_tolerance + self.numerics.derivative_tolerance*jnp.abs(result.total)
        return bind(self.kernel), bind(self.coarse_kernel) if self.coarse_kernel else None, vector, scale, budget

    @staticmethod
    def _check(fine, coarse, budget):
        if not bool(jnp.all(jnp.isfinite(fine))):
            raise ValueError('Nonfinite derivative')
        if coarse is not None and not bool(jnp.all(jnp.isfinite(coarse) & (jnp.abs(fine-coarse) <= budget))):
            raise ValueError('Parameter/value-scaled derivative refinement did not converge')
        return fine

    def jacobian(self, parameters, points):
        fine, coarse, vector, scale, budget = self._operators(parameters, points)
        return self._check(jax.jacrev(fine)(vector), jax.jacrev(coarse)(vector) if coarse else None,
                           budget[:, None]/scale[None, :])

    def jvp(self, parameters, points, direction):
        fine, coarse, vector, scale, budget = self._operators(parameters, points)
        direction = jnp.asarray(direction, dtype=jnp.float64)
        if direction.shape != vector.shape or not bool(jnp.all(jnp.isfinite(direction))):
            raise ValueError('JVP direction must match selected coordinates')
        value, tangent = jax.jvp(fine, (vector,), (direction,))
        previous = jax.jvp(coarse, (vector,), (direction,))[1] if coarse else None
        return value, self._check(tangent, previous, budget*jnp.sum(jnp.abs(direction)/scale))

    def vjp(self, parameters, points, cotangent):
        fine, coarse, vector, scale, budget = self._operators(parameters, points)
        value, pullback = jax.vjp(fine, vector)
        cotangent = jnp.asarray(cotangent, dtype=jnp.float64)
        if cotangent.shape != value.shape or not bool(jnp.all(jnp.isfinite(cotangent))):
            raise ValueError('VJP cotangent must match prediction points')
        previous = jax.vjp(coarse, vector)[1](cotangent)[0] if coarse else None
        return value, self._check(pullback(cotangent)[0], previous, jnp.dot(jnp.abs(cotangent), budget)/scale)


def compile_diffractive(spec, *, interaction, observable, numerics=None, free_parameters=None):
    """Current-state density or positive-pion-energy total with explicit cap consumers.

    XML Ma/beta change only the smooth integrand. Heading 14 totals use the
    live cap face on regular geometry, with independent value and operator
    refinement. Legacy manifests retain their original cap qualification.
    """
    if not jax.config.x64_enabled:
        raise ValueError('Diffraction requires JAX x64')
    expected = {'schema_version','algorithm','configuration','reference_profile','parameters','selectors','assets','constants','phase_constants','lepton_masses'}
    broad=spec.get('family_contract')=='heading14-dfr-v1'
    if set(spec) != expected|({'family_contract'} if broad else set()) or type(spec['schema_version']) is not int or spec['schema_version'] != 1:
        raise ValueError('Exact version-1 diffraction manifest required')
    if (spec['algorithm'], spec['configuration']) != (ALGORITHM, 'Default'):
        raise NotImplementedError('Only the Rein diffraction Default profile is supported')
    if not isinstance(spec['reference_profile'], str) or not spec['reference_profile'].strip():
        raise ValueError('Explicit current-state reference profile required')
    if not isinstance(interaction, Interaction):
        raise TypeError('Typed interaction required')
    if type(interaction.probe_pdg) is not int or interaction.process != 'DFR' or interaction.hit_pdg != 2212:
        raise ValueError('Explicit stationary struck-proton diffraction interaction required')
    probe=interaction.probe_pdg
    neutrino=abs(probe) in (12,14,16)
    mixed=broad and is_native_weak_mix(interaction)
    em=broad and interaction.current==Current.EM and interaction.native_channel is None
    dark=broad and interaction.current==Current.EXOTIC and interaction.native_channel in ('DarkMatter','Dark[NC]')
    standard=(interaction.current in (Current.CC,Current.NC) and interaction.native_channel is None)
    if not (standard or mixed or em or dark) or (interaction.current==Current.CC and not neutrino):
        raise NotImplementedError('No defined final lepton for this native diffraction current/probe')
    if not broad and not neutrino:
        raise NotImplementedError('Legacy diffraction manifest requires a signed neutrino')
    direct_asset=broad and 'probe_masses' in spec['assets']
    if (em or dark or not neutrino) and not direct_asset:
        raise ValueError('Direct diffraction requires the explicit native probe-mass catalogue')
    target=interaction.target
    accepted_target=(target.kind=='nucleon' and target.pdg==2212) or (
                     broad and target.kind=='nucleus' and target.pdg==1000010010)
    if not accepted_target:
        raise NotImplementedError('Only the stationary free proton is supported')
    if set(spec['selectors']) != {'kinematics','shared_tmax'} or spec['selectors']['kinematics'] != 'current-state' or type(spec['selectors']['shared_tmax']) is not bool:
        raise ValueError('Explicit current-state kinematics and shared-cap binding required')
    shared = spec['selectors']['shared_tmax']
    owner_cut=observable not in (FULL_TOTAL,PHYSICAL_BIN)
    binned=observable in (BIN,PHYSICAL_BIN)
    integrated=observable==TOTAL or (broad and observable in (BIN,FULL_TOTAL,PHYSICAL_BIN))
    if observable!=POINT and not integrated and not (broad and observable==PHYSICAL_POINT):
        raise NotImplementedError('Unknown current-state diffraction observable')
    if not integrated and not shared and not broad:
        raise NotImplementedError('The point manifest represents only its phase cap; use the shared manifest')
    configured = point.PARAMETER_KEYS + (() if shared else (ICAP,)) + ((EM_FLOOR,) if direct_asset else ())
    keys = point.PARAMETER_KEYS + ((ICAP,) if not shared and integrated and owner_cut else ()) + ((EM_FLOOR,) if em else ())
    rule_shared = shared or not owner_cut
    if set(spec['parameters']) != set(configured) or any(type(v) not in (int,float) or not math.isfinite(v) for v in spec['parameters'].values()):
        raise ValueError('Complete finite XML defaults required')
    selected = keys if free_parameters is None else tuple(free_parameters)
    if len(set(selected)) != len(selected) or not set(selected) <= set(keys):
        raise ValueError('Select unique active XML coordinates')
    for values, fields in ((spec['constants'],point.Constants._fields),(spec['phase_constants'],PhaseConstants._fields)):
        if set(values) != set(fields) or any(type(v) not in (int,float) or not math.isfinite(v) or v <= 0 for v in values.values()):
            raise ValueError('Complete positive finite constants required')
    if spec['lepton_masses'] != {'12':.0005109989461,'14':.1056583745,'16':1.77686}:
        raise NotImplementedError('Only pinned charged-lepton masses supported')
    assets = spec['assets']
    if set(assets) != ({'pion_total','probe_masses'} if direct_asset else {'pion_total'}) or set(assets['pion_total']) != {'path','sha256','kind'} or assets['pion_total']['kind'] != 'Rein-pion-total-v1':
        raise ValueError('Explicit portable native pion table required')
    asset = assets['pion_total']
    if asset['sha256'] != ASSET_SHA256:
        raise NotImplementedError('Alternative pion assets require a separate geometry qualification')
    payload = Path(asset['path']).read_bytes()
    if hashlib.sha256(payload).hexdigest() != asset['sha256']:
        raise ValueError('Pion table asset hash mismatch')
    data = json.loads(payload)
    # This bounded adapter uses the source's constants and table construction.
    if spec['constants'] != data['constants'] or spec['phase_constants'] != data['phase_constants']:
        raise NotImplementedError('Alternative constants need a separate geometry qualification')
    table = point.PionTable(**{k:jnp.asarray(v,dtype=jnp.float64) for k,v in data['table'].items()})
    if jnp.shape(table.total) != (60,):
        raise ValueError('Exactly 60 pion-table entries required')
    c = point.Constants(**spec['constants']); pc = PhaseConstants(**spec['phase_constants'])
    current = 'CC' if interaction.current==Current.CC else 'NC'
    probe_mass=0.
    if direct_asset:
        probe_asset=assets['probe_masses']
        if set(probe_asset)!={'path','sha256'}:
            raise ValueError('Explicit native probe-mass asset path and hash required')
        probe_path=Path(probe_asset['path'])
        if not probe_path.is_absolute():
            probe_path=Path(__file__).resolve().parents[3]/probe_path
        encoded=probe_path.read_bytes()
        if hashlib.sha256(encoded).hexdigest()!=probe_asset['sha256']:
            raise ValueError('Native probe mass identity mismatch')
        catalogue=json.loads(encoded)
        if catalogue['native_commit']!=NATIVE_HEAD:
            raise ValueError('Native probe mass revision mismatch')
        try:
            probe_mass=float(catalogue['masses'][str(probe)])
            fs_mass=float(catalogue['masses']['2000030000']) if interaction.native_channel=='Dark[NC]' else probe_mass
        except KeyError:
            raise NotImplementedError('Native PDG service has no required probe or final-lepton mass') from None
        if not all(math.isfinite(m) and m>=0 for m in (probe_mass,fs_mass)):
            raise ValueError('Finite nonnegative native probe and final-lepton masses required')
    else:
        fs_mass=0.
    ml=spec['lepton_masses'][str(abs(probe))] if current=='CC' else fs_mass
    options=dict(mass=c.proton_mass,lepton_mass=ml,current=current,table=table,constants=c,phase_constants=pc)
    if broad:
        options['probe_mass']=probe_mass

    def numerical_inputs(p):
        if not em:
            return p,options
        return {key:value for key,value in p.items() if key!=EM_FLOOR},dict(options,em_q2_min=p[EM_FLOOR])

    tau = abs(interaction.probe_pdg) == 16 and current == 'CC'
    if numerics is None:
        numerics = DiffractiveNumerics(order=48,fine_order=64) if tau and integrated else DiffractiveNumerics()
    if not isinstance(numerics,DiffractiveNumerics):
        raise TypeError('Typed DiffractiveNumerics required')
    def prediction(order):
        if not integrated:
            def fn(p,row):
                physics,opts=numerical_inputs(p)
                r=point.density(physics,*row,**opts)
                if observable!=PHYSICAL_POINT:
                    return r
                pion=c.pion_mass if current=='CC' else c.neutral_pion_mass
                excluded=(row[0]*row[2]-row[3]/(2*c.proton_mass)<pion)
                if em:
                    excluded |= row[0]*(1-row[2]) < ml
                excluded &= r.value_status!=Status.INVALID_INPUT
                return r._replace(value=jnp.where(excluded,0.,r.value),
                                  value_status=jnp.where(excluded,Status.PHYSICAL_ZERO,r.value_status),
                                  gradient_status=jnp.where(excluded,Status.PHYSICAL_ZERO,r.gradient_status))
        else:
            model=split if tau or broad else base
            def fn(p,row):
                domain=dict(physical=True,bounds=row[1:] if binned else None,owner_cut=owner_cut) if broad else {}
                physics,opts=numerical_inputs(p)
                result=model.integral(physics,row[0],shared_tmax=rule_shared,t_order=order,p_order=order,t_panels=4,
                                      **domain,**opts)
                if broad:
                    def face(_):
                        phase=physics[CAP]
                        cap=phase if rule_shared else jnp.minimum(phase,physics[ICAP])
                        r=model.integral(physics,row[0],shared_tmax=rule_shared,t_order=order,p_order=order,t_panels=4,
                                         fixed_t=cap,**domain,**opts)
                        return jnp.where(r.value_status==Status.PHYSICAL_ZERO,Status.UNQUALIFIED,
                                         result.gradient_status)
                    gradient=jax.lax.cond(result.gradient_status==Status.UNDEFINED_DERIVATIVE,face,
                                         lambda _: result.gradient_status,None)
                    result=result._replace(gradient_status=gradient)
                return result
        def calculate(p,x):
            result = jax.vmap(lambda row: fn(p,row))(x)
            return Prediction(*(jnp.asarray(v)[None,:] for v in result))
        return jax.jit(calculate)

    def differentiated(order):
        node_options=dict(shared_tmax=rule_shared,t_order=order,p_order=order,t_panels=4,
                          physical=True,owner_cut=owner_cut)
        integrand_options={key:options[key] for key in ('mass','current','table','constants')}

        def nodes(parameters,row,**kwargs):
            bounds=row[1:] if binned else None
            physics,opts=numerical_inputs(parameters)
            return split.reduced_nodes(physics,row[0],bounds=bounds,**node_options,**opts,**kwargs).reduced

        def on_rule(parameters,row,rule,**kwargs):
            return split.integrate_nodes(parameters,row[0],rule,**integrand_options,**kwargs).value

        @jax.custom_jvp
        def evaluate(parameters,row):
            return on_rule(parameters,row,nodes(parameters,row))

        def derivative(primals,tangents):
            parameters,row=primals
            direction,row_direction=tangents
            symbolic_zero=jax.custom_derivatives.SymbolicZero
            direction={key:jnp.zeros_like(parameters[key]) if isinstance(seed,symbolic_zero) else seed
                       for key,seed in direction.items()}
            rule=nodes(parameters,row)
            keys=('DFR-Ma','DFR-Beta')
            smooth={key:parameters[key] for key in keys}
            seed={key:direction[key] for key in keys}
            value,gradient=jax.jvp(lambda p:on_rule(p,row,rule),(smooth,),(seed,))
            phase=parameters[CAP]; owner=phase if rule_shared else parameters[ICAP]
            cap=jnp.minimum(phase,owner)
            speed=direction[CAP] if rule_shared else jnp.where(phase<owner,direction[CAP],direction[ICAP])
            if binned:
                speed=jnp.where(cap<row[6],speed,0.)
            face=on_rule(parameters,row,nodes(parameters,row,fixed_t=cap))
            gradient+=face*speed
            if em:
                floor=parameters[EM_FLOOR]
                gradient-=on_rule(parameters,row,rule,fixed_q=floor)*jnp.where(floor>0,direction[EM_FLOOR],0.)
            if not isinstance(row_direction,symbolic_zero):
                gradient+=jax.jvp(lambda x:on_rule(parameters,x,nodes(parameters,x)),(row,),(row_direction,))[1]
            return value,gradient

        evaluate.defjvp(derivative,symbolic_zeros=True)
        return jax.jit(lambda p,x:jax.lax.map(lambda row:evaluate(p,row),x))

    fine = prediction(numerics.fine_order)
    coarse = prediction(numerics.order) if integrated else None
    threshold = max(0.,((.5*(pc.proton_mass+pc.neutron_mass)+pc.pion_mass+ml)**2-c.proton_mass**2)/(2*c.proton_mass))
    def domain(p,x):
        if broad:
            return jnp.ones(x.shape[0],dtype=bool)
        # No neighborhood is inferred from finite-difference step sizes. The
        # exact reviewed support geometry is retained as an explicit boundary.
        if shared:
            anchor = (x[:,0] == (5. if tau else 3.)) & (p[CAP] == .35)
            anchor &= ((interaction.probe_pdg == 16 and current == 'CC') if tau else interaction.probe_pdg == 14)
        else:
            anchor = ((x[:,0] == 3.) & (interaction.probe_pdg == 14) & (current == 'CC') &
                      (((p[CAP] == .3)&(p[ICAP] == .35))|((p[CAP] == .35)&(p[ICAP] == .3))))
        cap = p[CAP] if shared else jnp.minimum(p[CAP],p[ICAP])
        empty = (x[:,0] >= 0) & ((x[:,0] < threshold)|(cap < pc.small_number))
        # The saved root/support checks certify these rule pairs. Alternative
        # node sets remain value-only until their geometry has its own check.
        reviewed_pair = (48,64) if tau else (64,96)
        anchor &= (numerics.order,numerics.fine_order) == reviewed_pair
        return anchor | empty
    coordinates=('energy_GeV',)
    if not integrated:
        coordinates+=('x','y','abs_t_GeV2')
    elif binned:
        coordinates+=('x_lower','x_upper','y_lower','y_upper','t_lower_GeV2','t_upper_GeV2')
    kind='integral' if binned else 'total' if integrated else 'density'
    measure = Measure(() if integrated else ('x','y','abs_t'), 'GeV^-2' if integrated else 'GeV^-4',
                      'per_nucleon',kind=kind,
                      support_description='Stationary free-proton current-state measure; no history-dependent DFRXSec integral')
    fine_value=jax.jit(lambda p,x:fine(p,x).values[0])
    coarse_value=jax.jit(lambda p,x:coarse(p,x).values[0]) if coarse else None
    if broad and integrated:
        fine_value,coarse_value=differentiated(numerics.fine_order),differentiated(numerics.order)
    floor_tie=None
    if em and integrated:
        @jax.jit
        def floor_tie(p,x):
            def inspect(_):
                physics,opts=numerical_inputs(p)
                def one(row):
                    nd=split.reduced_nodes(physics,row[0],bounds=row[1:] if binned else None,
                         shared_tmax=rule_shared,t_order=numerics.fine_order,p_order=numerics.fine_order,
                         t_panels=4,physical=True,owner_cut=owner_cut,**opts).reduced
                    return jnp.any((nd.weights>0)&(nd.qhi>nd.qlo)&(nd.qlo==0.))
                return jax.lax.map(one,x)
            return jax.lax.cond(p[EM_FLOOR]==0.,inspect,lambda _:jnp.zeros(x.shape[0],dtype=bool),None)

    registry=()
    if broad:
        registry=(Parameter(ALGORITHM+'/Default','resolved XML','DFR-Ma',activity='active',units='GeV'),
                  Parameter(ALGORITHM+'/Default','resolved XML','DFR-Beta',activity='active',units='GeV^-2'),
                  Parameter('genie::KPhaseSpace','CommonParamList/Diffractive','DFR-t-max',activity='active',units='GeV^2'),
                  Parameter('genie::DFRXSec/Default','resolved XML','DFR-t-max',
                            activity='active' if integrated and owner_cut else 'inactive',units='GeV^2',
                            dependencies=(CAP if shared else ICAP,)))
        if direct_asset:
            registry+=(Parameter('genie::KPhaseSpace','CommonParamList/Kinematics','EM-Q2-min',
                                 activity='active' if em else 'inactive',units='GeV^2'),)
    return CompiledDiffractive(ALGORITHM,'Default',spec['reference_profile'],interaction,observable,coordinates,measure,keys,selected,
        fine_value,coarse_value,numerics,fine,coarse,jax.jit(domain) if coarse else None,
        (CAP,ICAP) if broad and integrated else (),registry,broad,c.proton_mass if em else None,floor_tie)
