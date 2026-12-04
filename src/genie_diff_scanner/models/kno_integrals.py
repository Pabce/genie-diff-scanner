"""Developing raw finite-bin/full-support KNO projections; not yet qualified.

Stored-W multiplicity surfaces and PDG-mass joining surfaces are distinct for
off-shell hits. All cuts/cache knots are rebuilt under differentiation. Independent
top/hadronizer cut derivatives can be undefined when their discontinuities coincide;
a shared XML alias must vary both consumers together. No convergence certificate
or general derivative-domain certificate is supplied by this raw integrator.
"""
import jax
import jax.numpy as jnp
from genie_diff_scanner.core import Current
from . import agky_kno,kno_cached,kno_dis,dis_general,dis_native_total,dis_native_total_integrals
from . import dis_integrals,inelastic_phase_space as phase


def _options(parameters,join_mode,fresh_total_profile,options):
    if set(parameters)!={'join','hadronizer','dis'}:raise ValueError('Explicit KNO consumer parameter trees required')
    if join_mode not in ('uncached','cached'):raise ValueError('Explicit native KNO join mode required')
    if not isinstance(fresh_total_profile,bool):raise ValueError('Total flag profile is discrete')
    opts=dict(options);opts.setdefault('phase_space',phase.Constants());opts.setdefault('pdf_model','BYPDF')
    if opts.get('nucleon_mass') is None:opts['nucleon_mass']=.938272081 if opts['hit_pdg']==2212 else .939565413
    if fresh_total_profile and ('assume_free_nucleon' in opts or 'no_nuclear_correction' in opts):
        raise ValueError('Fresh native total profile sets its own flags')
    return opts


def _cache(parameters,opts,join_mode):
    if join_mode=='uncached':return None
    return kno_cached.build(parameters['join'],parameters['hadronizer'],probe_pdg=opts['probe_pdg'],
        hit_pdg=opts['hit_pdg'],current=opts['current'])


def _nodes(grid,parameters,energy,opts,cache,*,fresh_total_profile,q2_bounds,x_bounds,y_bounds,w_bounds,
           q_order,x_order,log_panels):
    m=opts['mass'];mn=opts['nucleon_mass'];c=agky_kno.Constants()
    stored=lambda w:phase.positive_sqrt(m*m+(m/mn)*(w*w-mn*mn))
    outer=jnp.asarray([c.neutron_mass+c.pion_mass+.001,parameters['join']['Wcut']])
    surfaces=[stored(outer)]
    if cache is None:
        surfaces += [jnp.asarray([parameters['hadronizer']['Wcut'],(c.proton_mass+c.neutron_mass)/2+c.pion_mass]),
                     c.neutron_mass+jnp.arange(1,18)*c.pion_mass]
    else:
        knots=jnp.where(jnp.arange(cache.spline.x.size)<cache.count,cache.spline.x,cache.spline.x[0])
        surfaces.append(stored(knots))
    keys=('mass','lepton_mass','current','phase_space','model','pdf_model','charm_pdf_model','charm_off','assume_free_nucleon','nucleon_mass')
    geometry={k:opts[k] for k in keys if k in opts}
    q_splits=dis_native_total_integrals.threshold_splits(parameters['dis'],energy,**geometry)
    return dis_integrals.nodes(grid,parameters['dis'],energy,family='QPM',q2_bounds=q2_bounds,x_bounds=x_bounds,
        y_bounds=y_bounds,w_bounds=w_bounds,q_order=q_order,x_order=x_order,log_panels=log_panels,
        q2_splits=q_splits,w_splits=jnp.concatenate(surfaces),
        em_charm_subtraction=fresh_total_profile and opts['current']==Current.EM,**geometry)


def nodes(grid,parameters,energy,*,join_mode='uncached',fresh_total_profile=False,q2_bounds=None,x_bounds=None,
          y_bounds=None,w_bounds=None,q_order=4,x_order=4,log_panels=8,**options):
    """Live xy nodes/measure for an explicit KNO density projection."""
    opts=_options(parameters,join_mode,fresh_total_profile,options);cache=_cache(parameters,opts,join_mode)
    return _nodes(grid,parameters,energy,opts,cache,fresh_total_profile=fresh_total_profile,q2_bounds=q2_bounds,
        x_bounds=x_bounds,y_bounds=y_bounds,w_bounds=w_bounds,q_order=q_order,x_order=x_order,log_panels=log_panels)


def integral(grid,parameters,energy,*,join_mode='uncached',fresh_total_profile=False,q2_bounds=None,x_bounds=None,
             y_bounds=None,w_bounds=None,q_order=4,x_order=4,log_panels=8,**options):
    """Raw GeV^-2 native-density projection; refine values and gradients."""
    opts=_options(parameters,join_mode,fresh_total_profile,options);cache=_cache(parameters,opts,join_mode)
    x,y,weights,valid=_nodes(grid,parameters,energy,opts,cache,fresh_total_profile=fresh_total_profile,
        q2_bounds=q2_bounds,x_bounds=x_bounds,y_bounds=y_bounds,w_bounds=w_bounds,q_order=q_order,x_order=x_order,log_panels=log_panels)
    xx=jnp.where(weights!=0,x,.2);yy=jnp.where(weights!=0,y,.4)
    def point(pair):
        x,y=pair
        if cache is None:return kno_dis.uncached_dxy(grid,parameters,energy,x,y,fresh_total_profile=fresh_total_profile,**opts)
        bare=(dis_native_total.qpm_fresh_integrand if fresh_total_profile else dis_general.qpm_dxy)(grid,parameters['dis'],energy,x,y,**opts)
        factor=kno_cached.evaluate(cache,parameters['join'],energy,x,y,nucleon_mass=opts['nucleon_mass'],current=opts['current'])
        return jnp.maximum(0.,bare*factor)
    values=jax.lax.map(jax.checkpoint(point),jnp.stack((xx,yy),axis=1),batch_size=128)
    answer=jnp.sum(jnp.where(weights!=0,values*weights,0.))
    return jnp.where(valid&jnp.all(jnp.isfinite(values)),answer,jnp.nan)
