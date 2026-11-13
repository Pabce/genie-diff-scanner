"""Checked adapters for direct and stationary outgoing ordinary DIS densities."""

from dataclasses import dataclass, replace
import math
from pathlib import Path

import jax
import jax.numpy as jnp

from .compiled import CompiledModel, Numerics
from .contracts import Current, Interaction, Measure, Parameter, Prediction, Status
from ..assets import grv98
from ..models import charm_dis, dis_general, dis_native_total, dis_projection, dis_structure
from ..models import inelastic_phase_space as phase

QPM = 'genie::QPMDISPXSec'
AIVAZIS = 'genie::AivazisCharmPXSecLO'
GRV = 'genie::GRV98LO/Default'
BYPDF = 'genie::BYPDF/Default'
STRUCTURES = {'genie::BYStrucFunc/Default': 'BY', 'genie::QPMDISStrucFunc/Default': 'QPM'}
CONFIGURATIONS = {QPM: 'Default', AIVAZIS: 'CC-Default'}
QUARKS = ((2, False), (2, True), (-2, True), (1, False), (1, True), (-1, True),
          (3, True), (-3, True), (4, True), (-4, True))
FLAG_KEYS = ('assume_free_nucleon', 'no_nuclear_correction', 'IncludeR', 'IncludeNuclMod',
             'Use2016Corrections', 'Charm-Prod-Off')


@dataclass(frozen=True)
class CompiledDIS(CompiledModel):
    requires_checked_composition = True
    prediction_kernel: object = None
    parameter_registry: tuple = ()
    consumer_bindings: tuple = ()

    def _prediction(self, parameters, points):
        return self.prediction_kernel(parameters, points)

    def _selected(self, parameters, points):
        active = {name for name, entry in zip(self.parameter_names, self.parameter_registry, strict=True)
                  if entry.activity == 'active'}
        if len(set(self.free_parameters)) != len(self.free_parameters) or not set(self.free_parameters) <= active:
            raise ValueError('Select unique structurally active XML coordinates')
        return super()._selected(parameters, points)

    def raw_prediction(self, parameters, points):
        """The point-density prediction with its original value/gradient markers."""
        return self.evaluate(parameters, points)


def _numeric_block(block, names, description, *, nonnegative=()):
    if set(block) != set(names) or any(
        type(value) not in (int, float) or not math.isfinite(value)
        or (value < 0 if key in nonnegative else value <= 0)
        for key, value in block.items()
    ):
        raise ValueError(f'Complete finite physical {description} required')
    return dict(block)


def _asset(assets, asset_root):
    if set(assets) != {'grv98_lo'}:
        raise ValueError('Explicit GRV98 LO asset required')
    asset = assets['grv98_lo']
    if (set(asset) != {'path', 'sha256', 'kind'} or asset['kind'] != 'GRV98LO-ROOT640'
            or asset['sha256'] != grv98.REFERENCE_SHA256
            or not isinstance(asset['path'], str) or not asset['path']):
        raise ValueError('Unsupported GRV98 asset identity')
    path = Path(asset['path'])
    if not path.is_absolute():
        path = (Path.cwd() if asset_root is None else Path(asset_root)) / path
    return grv98.prepare(grv98.load(path))


def _profile(spec, interaction):
    qpm = spec['algorithm'] == QPM
    roles = dict(spec['consumers'])
    expected = {'xsec', 'structure', 'pdf', 'charm', 'charm_pdf'} if qpm else {'charm', 'pdf'}
    if set(roles) != expected or roles['charm'] != AIVAZIS + '/CC-Default':
        raise ValueError('Exact owning and child consumer identities required')
    pdf_roles = ('pdf', 'charm_pdf') if qpm else ('pdf',)
    if any(roles[name] not in (BYPDF, GRV) for name in pdf_roles):
        raise NotImplementedError('Only the named GRV98LO and BYPDF consumers are supported')
    if dict(spec['base_pdfs']) != {role: GRV for role in pdf_roles}:
        raise ValueError('Exact GRV98 base-PDF bindings required')
    aliases = {'charm_pdf': 'pdf'} if qpm and roles['charm_pdf'] == roles['pdf'] else {}
    if dict(spec['aliases']) != aliases:
        raise ValueError('Consumer aliases must match the actual factory identities')
    if qpm and (roles['xsec'] != QPM+'/Default' or roles['structure'] not in STRUCTURES):
        raise NotImplementedError('Unsupported QPM structure or owning consumer')

    flags = dict(spec['selectors'])
    required_flags = set(FLAG_KEYS if qpm else ('assume_free_nucleon',))
    if set(flags) != required_flags | {'hit_quark'} or any(type(flags[key]) is not bool for key in required_flags):
        raise ValueError('Explicit discrete interaction/structure flags required')
    if flags['hit_quark'] is not None:
        item = flags['hit_quark']
        if (not isinstance(item, (tuple, list)) or len(item) != 2
                or type(item[0]) is not int or type(item[1]) is not bool or tuple(item) not in QUARKS):
            raise ValueError('Unsupported discrete hit-quark/sea pair')
        flags['hit_quark'] = tuple(item)

    current, probe, hit = interaction.current, interaction.probe_pdg, interaction.hit_pdg
    channel = None if qpm else 'charm'
    if interaction.process != 'DIS' or interaction.native_channel != channel:
        raise ValueError('Explicit DIS interaction and owning channel required')
    if current not in ((Current.CC, Current.NC, Current.EM) if qpm else (Current.CC, Current.NC)):
        raise NotImplementedError('Unsupported DIS current')
    probes = (11, 13, 15) if current == Current.EM else (12, 14, 16)
    if abs(probe) not in probes or hit not in (2212, 2112) or interaction.target.kind == 'electron':
        raise ValueError('DIS requires the matching lepton probe and nucleon hit')
    return qpm, roles, aliases, flags


def _bindings(qpm, roles, aliases, flags, interaction, parameters):
    model = STRUCTURES[roles['structure']] if qpm else None
    keys = {'charm': charm_dis.KEYS, 'pdf': dis_structure.PDF_KEYS if roles['pdf'] == BYPDF else ()}
    if qpm:
        keys.update(xsec=dis_general.KEYS, structure=dis_structure.BASE_KEYS+(
            dis_structure.BY_KEYS if model == 'BY' else ()),
            charm_pdf=dis_structure.PDF_KEYS if roles['charm_pdf'] == BYPDF else ())
    current, probe, hit = interaction.current, interaction.probe_pdg, interaction.hit_pdg
    count = interaction.target.Z if hit == 2212 else interaction.target.A-interaction.target.Z
    assume = flags['assume_free_nucleon']
    quark = flags['hit_quark']
    charm_flavor = quark is None or (
        (quark[0] in (-1, -3) and quark[1]) if probe < 0 else (quark[0] == 1 or quark == (3, True))
    )
    charm_active = current == Current.CC and charm_flavor and (
        count > 0 if qpm else (count > 0 or assume)
    ) and (not qpm or not assume)
    sf_active = qpm and count > 0 and dis_structure._switches(quark, probe, current)[1]
    sf_slow = sf_active and current == Current.CC and not flags.get('Charm-Prod-Off', False)
    activity = {
        'charm': set(keys['charm']) if charm_active else set(),
        'pdf': set(keys['pdf']) if (sf_active if qpm else charm_active) else set(),
    }
    if qpm:
        structure = set(keys['structure']) if sf_active else set()
        if current != Current.CC:
            structure.difference_update(('CKM-Vcd', 'CKM-Vcs', 'CKM-Vud', 'CKM-Vus', 'Charm-Mass'))
        elif not sf_slow:
            structure.difference_update(('CKM-Vcd', 'CKM-Vcs', 'Charm-Mass'))
        if current != Current.NC:
            structure.discard('WeinbergAngle')
        xsec = set()
        if sf_active and not assume:
            xsec.add('DIS-CC-XSecScale' if current == Current.CC else 'DIS-EM-XSecScale')
        if sf_active and current == Current.EM:
            xsec.add('WeinbergAngle')
        activity.update(xsec=xsec, structure=structure,
                        charm_pdf=set(keys['charm_pdf']) if charm_active else set())
    bindings = {
        role: {key: f'{aliases.get(role, role)}:{key}' for key in members}
        for role, members in keys.items()
    }
    parameter_names = tuple(sorted({name for members in bindings.values() for name in members.values()}))
    if set(parameters) != set(parameter_names) or any(
        type(value) not in (int, float) or not math.isfinite(value) for value in parameters.values()
    ):
        raise ValueError('Manifest must supply every represented, unique finite XML leaf')
    active = {bindings[role][key] for role, members in activity.items() for key in members}
    registry = tuple(Parameter(roles[name.split(':', 1)[0]], 'resolved XML', name.split(':', 1)[1],
                               activity='active' if name in active else 'inactive')
                     for name in parameter_names)
    return model, bindings, parameter_names, active, registry, sf_active, sf_slow


def _support_tie(energy, x, y, mass, lepton_mass, current, charm, constants):
    q2 = 2*mass*energy*x*y
    w = phase.positive_sqrt(mass*mass+2*mass*energy*y*(1-x))
    lo, hi, qlo, qhi, above = phase.dis_limits(
        energy, mass, lepton_mass, w, current=current, charm=charm, constants=constants)
    added = constants.lightest_charm_hadron_mass if charm else constants.pion_mass
    threshold_w = (constants.proton_mass+constants.neutron_mass)/2+added
    threshold = jnp.maximum(0., ((threshold_w+lepton_mass)**2-mass*mass)/(2*mass))
    inside = (w >= lo)&(w <= hi)&(q2 >= qlo)&(q2 <= qhi)&(lo >= 0)&(qlo >= 0)
    edge = (w == lo)|(w == hi)|(q2 == qlo)|(q2 == qhi)
    return (x > 0)&(y > 0)&((energy == threshold)|(above&inside&edge))


def _pdf_interpolation_tie(grid, x, q2, *, x_moves, q2_moves):
    """Exact floor/grid/triangle predicates, restricted to live arguments."""
    xx = jnp.clip(x, grid.x[0], grid.x[-1])
    qq = grv98.effective_q2(grid, q2)
    x_live = x_moves&(x >= grid.x[0])&(x <= grid.x[-1])
    q_live = q2_moves&(q2 > .8)&(q2 <= grid.q2[-1])
    gx, gq = jnp.log(grid.x), jnp.log(grid.q2)
    lx, lq = jnp.log(xx), jnp.log(qq)
    i = jnp.clip(jnp.searchsorted(gx,lx,side='right')-1,0,len(gx)-2)
    j = jnp.clip(jnp.searchsorted(gq,lq,side='right')-1,0,len(gq)-2)
    u, v = (lx-gx[i])/(gx[i+1]-gx[i]), (lq-gq[j])/(gq[j+1]-gq[j])
    diagonal = jnp.where(grid.diagonals[i,j], u == v, u+v == 1)
    return ((x_live&jnp.any(grid.x == xx)) | (q_live&jnp.any(grid.q2 == qq))
            | (q2_moves&(q2 == .8)) | ((x_live|q_live)&diagonal))


def _charm_tie(grid, aux, pdf):
    active = aux.channel_active&aux.support
    xi = aux.xi
    q2 = aux.q2
    if pdf:
        floor = pdf['PDF-Q2min']
        interpolation = _pdf_interpolation_tie(grid, xi, jnp.where(q2 < floor, floor, q2),
                                                x_moves=True, q2_moves=q2 <= floor)
        interpolation = interpolation|(q2 == floor)
    else:
        interpolation = _pdf_interpolation_tie(grid, xi, q2, x_moves=True, q2_moves=False)
    return active&((xi == 1)|((xi > 0)&(xi < 1)&interpolation))


def _structure_tie(grid, tree, x, q2, mass, model, slow_enabled):
    p, pdf = tree['structure'], tree['pdf']
    c = dis_structure.Constants()
    xi = dis_structure.scaling_variable(p, x, q2, model, c)
    qpdf = jnp.maximum(q2, p['PDF-Q2min'])
    q_live = q2 <= p['PDF-Q2min']
    tie = (q2 == p['PDF-Q2min'])|(q2 == p['LowQ2CutoffF1F2'])
    if pdf:
        floor = pdf['PDF-Q2min']
        tie = tie|(qpdf == floor)
        q_live = q_live|(qpdf <= floor)
        qpdf = jnp.where(qpdf < floor, floor, qpdf)
    tie = tie|_pdf_interpolation_tie(grid, xi, qpdf, x_moves=model=='BY', q2_moves=q_live)
    if slow_enabled:
        xc = xi*(1+p['Charm-Mass']**2/q2)
        w2 = mass*mass+q2*(1/xi-1)
        threshold = (mass+c.lightest_charm_hadron_mass)**2
        tie = tie|((xc == 1)&(w2 >= threshold))|((w2 == threshold)&(xc >= 0)&(xc <= 1))
        tie = tie|((xc >= 0)&(xc < 1)&(w2 > threshold)
                   &_pdf_interpolation_tie(grid, xc, qpdf, x_moves=True, q2_moves=q_live))
    return tie


def compile_dis(spec, *, interaction, observable, numerics=None, free_parameters=None, asset_root=None):
    """Compile an ordinary point-density manifest with its live XML dependency graph."""
    if not jax.config.x64_enabled:
        raise ValueError('Compiled DIS requires JAX x64')
    expected = {'schema_version', 'algorithm', 'configuration', 'reference_profile', 'parameters',
                'consumers', 'base_pdfs', 'aliases', 'selectors', 'assets', 'constants', 'phase_space',
                'structure_constants', 'stationary_kinematics'}
    if set(spec) != expected or spec['schema_version'] != 1:
        raise ValueError('Exact version-1 DIS manifest required')
    if not isinstance(interaction, Interaction):
        raise TypeError('Typed Interaction required')
    if spec['algorithm'] not in CONFIGURATIONS or CONFIGURATIONS[spec['algorithm']] != spec['configuration']:
        raise NotImplementedError('Unsupported named ordinary DIS configuration')
    if not isinstance(spec['reference_profile'], str) or not spec['reference_profile'].strip():
        raise ValueError('Explicit DIS reference profile required')
    fresh = observable == 'dis_fresh_owner_integrand'
    if observable not in ('dSigma_dxdy', 'd2Sigma_dEprime_dcostheta', 'dis_fresh_owner_integrand'):
        raise NotImplementedError('Direct, stationary outgoing and explicit fresh-owner point densities are supported')
    if numerics is not None and not isinstance(numerics, Numerics):
        raise TypeError('Typed Numerics required')

    qpm, roles, aliases, flags = _profile(spec, interaction)
    if fresh and (not qpm or flags['assume_free_nucleon'] or flags['no_nuclear_correction']):
        raise NotImplementedError('Fresh QPM point owns its interaction flags')
    model, bindings, names, active, registry, sf_active, slow_enabled = _bindings(
        qpm, roles, aliases, flags, interaction, spec['parameters'])
    if fresh and interaction.current == Current.EM and dis_native_total.em_charm_channel(flags['hit_quark']):
        count = interaction.target.Z if interaction.hit_pdg == 2212 else interaction.target.A-interaction.target.Z
        if count > 0:
            active.update(bindings['charm'].values(), bindings['charm_pdf'].values())
            registry = tuple(replace(leaf, activity='active') if name in active else leaf
                             for name, leaf in zip(names, registry, strict=True))
    selected = tuple(name for name in names if name in active) if free_parameters is None else tuple(free_parameters)
    if len(set(selected)) != len(selected) or not set(selected) <= active:
        raise ValueError('Select unique structurally active XML coordinates')
    kinematics = _numeric_block(spec['stationary_kinematics'],
        ('hit_mass', 'pdg_nucleon_mass', 'lepton_mass', 'incident_mass'), 'stationary masses',
        nonnegative=('lepton_mass','incident_mass'))
    constants_type = dis_general.Constants if qpm else charm_dis.Constants
    constants = constants_type(**_numeric_block(spec['constants'], constants_type._fields, 'coupling constants'))
    phase_space = phase.Constants(**_numeric_block(spec['phase_space'], phase.Constants._fields,
        'phase-space constants', nonnegative=('em_q2_min','weak_q2_min')))
    expected_structure = dis_structure.Constants()._asdict() if qpm else {}
    if dict(spec['structure_constants']) != expected_structure:
        raise NotImplementedError('Only the pinned structure-function constants are supported')
    grid = _asset(spec['assets'], asset_root)
    mass, ml = kinematics['hit_mass'], kinematics['lepton_mass']
    opts = dict(target=interaction.target,hit_pdg=interaction.hit_pdg,probe_pdg=interaction.probe_pdg,
                current=interaction.current,mass=mass,lepton_mass=ml,nucleon_mass=kinematics['pdg_nucleon_mass'],
                pdf_model=roles['pdf'].split('::')[1].split('/')[0],hit_quark=flags['hit_quark'],
                assume_free_nucleon=flags['assume_free_nucleon'],constants=constants,phase_space=phase_space)
    if qpm:
        opts.update(model=model,charm_pdf_model=roles['charm_pdf'].split('::')[1].split('/')[0],
                    include_r=flags['IncludeR'],include_nuclear=flags['IncludeNuclMod'],
                    use2016=flags['Use2016Corrections'],charm_off=flags['Charm-Prod-Off'],
                    no_nuclear_correction=flags['no_nuclear_correction'])
    density = dis_general.qpm_dxy if qpm else charm_dis.aivazis_dxy
    if fresh:
        density = dis_native_total.qpm_fresh_integrand
        opts.pop('assume_free_nucleon')
        opts.pop('no_nuclear_correction')
    current = interaction.current
    assume = flags['assume_free_nucleon']
    normalization = 'per_nucleon' if assume or interaction.target.kind == 'nucleon' else 'per_nucleus'
    projected = observable == 'd2Sigma_dEprime_dcostheta'
    coordinates = ('energy_GeV','Eprime_GeV','costheta') if projected else ('energy_GeV','x','y')
    measure = Measure(('Eprime','costheta') if projected else ('x','y'),
                      'GeV^-3' if projected else 'GeV^-2', normalization,
                      support_description='Fresh native QPM owner bits and explicit charm child' if fresh else
                      'Stationary struck-nucleon density; target factors as selected')

    def point(tree, row):
        e, second, third = row
        mapped = chart_valid = jnp.asarray(True)
        jac = jnp.ones_like(e)
        x, y = second, third
        if projected:
            mi = kinematics['incident_mass']
            chart_valid = (jnp.all(jnp.isfinite(row))&(e > mi)&(second >= 0)&(jnp.abs(third) <= 1)
                           &(second != ml)&(second != e))
            x, y, jac = dis_projection.to_xy(e,second,third,mass=mass,lepton_mass=ml,incident_mass=mi)
            mapped = chart_valid&jnp.isfinite(x)&jnp.isfinite(y)&(x >= 0)&(x <= 1)&(y > 0)&(y < 1)
        es, xs, ys = jnp.where(mapped,e,10.), jnp.where(mapped,x,.2), jnp.where(mapped,y,.4)
        value, aux = density(grid,tree,es,xs,ys,return_aux=True,**opts)
        finite = chart_valid&jnp.isfinite(value)
        value = jnp.where(finite,jnp.where(mapped,value*jnp.where(mapped,jac,1.),0.),jnp.nan)
        value_status = jnp.where(finite&jnp.isfinite(value),
            jnp.where(value < 0,Status.UNQUALIFIED,jnp.where(value == 0,Status.PHYSICAL_ZERO,Status.OK)),
            Status.INVALID_INPUT)
        tie = _support_tie(es,xs,ys,mass,ml,current,not qpm,phase_space)
        if qpm:
            pre_tie = sf_active&(aux.pre_clamp == 0)
            q2 = jnp.where(aux.support,2*mass*es*xs*ys,1.)
            sf_tie = sf_active&_structure_tie(grid,tree,jnp.where(aux.support,xs,.2),q2,mass,model,slow_enabled)
            branch_tie = pre_tie|sf_tie
            if aux.final_clamp is not None:
                child_live = jnp.asarray(False)
                child_tie = jnp.asarray(False)
                if aux.charm is not None:
                    child_live = aux.charm.channel_active&aux.charm.support&(aux.charm.xi > 0)&(aux.charm.xi <= 1)
                    child_tie = _charm_tie(grid,aux.charm,tree['charm_pdf'])
                final_tie = (aux.final_clamp == 0)&((sf_active&(aux.pre_clamp >= 0))|child_live)
                branch_tie = ((aux.final_clamp >= 0)&(branch_tie|child_tie))|final_tie
            tie = tie|(aux.support&branch_tie)
        else:
            tie = (tie&aux.channel_active)|_charm_tie(grid,aux,tree['pdf'])
        grad = jnp.where((value_status <= Status.PHYSICAL_ZERO)&mapped&tie,
                         Status.UNDEFINED_DERIVATIVE,value_status)
        return value, value_status, grad

    @jax.jit
    def prediction(parameters, points):
        tree = {role:{key:parameters[name] for key,name in members.items()}
                for role,members in bindings.items()}
        value,status,gradient = jax.vmap(point,in_axes=(None,0))(tree,points)
        return Prediction(value[None,:],status[None,:],gradient[None,:],jnp.zeros_like(value)[None,:])

    return CompiledDIS(spec['algorithm'],spec['configuration'],spec['reference_profile'],
                       interaction,observable,coordinates,measure,names,selected,
                       lambda p,x: prediction(p,x).values[0],numerics=numerics or Numerics(),
                       prediction_kernel=prediction,parameter_registry=registry,
                       consumer_bindings=tuple((role,key,name) for role,members in bindings.items()
                                               for key,name in members.items()))
