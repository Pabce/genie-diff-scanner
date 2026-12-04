"""Raw cached-KNO projections using separate live W panels.

Development API: values/gradients require profile-specific refinement and native
comparison. Splitting each cache interval separately avoids the quadratic-size
Cartesian product of all cache W surfaces in the general xy rule.
"""
import jax
import jax.numpy as jnp
from genie_diff_scanner.core import Current
from . import kno_integrals,kno_cached,dis_integrals,dis_native_total_integrals,kno_pdf_crossings
from . import dis_general,dis_native_total,inelastic_phase_space as phase


def _prepare(parameters,energy,options,w_bounds,fresh_total_profile):
    opts=kno_integrals._options(parameters,'cached',fresh_total_profile,options)
    cache=kno_integrals._cache(parameters,opts,'cached');m=opts['mass'];mn=opts['nucleon_mass'];ml=opts['lepton_mass']
    lo,hi,_,_,above=phase.dis_limits(energy,m,ml,m,current=opts['current'],constants=opts['phase_space'])
    valid=jnp.isfinite(energy)&(energy>0)&jnp.isfinite(m)&(m>0)&jnp.isfinite(ml)&(ml>=0)&jnp.isfinite(mn)&(mn>0)
    valid &= jnp.all(jnp.isfinite(jnp.asarray(jax.tree_util.tree_leaves(parameters))))
    # Native configuration rejects nonpositive joining cuts. An invalid cache
    # remains invalid when every integration panel is empty; it is not a
    # physical zero of a valid model.
    valid &= (parameters['join']['Wcut']>0)&cache.defined
    if w_bounds is not None:
        if len(w_bounds)!=2:raise ValueError('Two W endpoints required')
        valid &= jnp.all(jnp.isfinite(jnp.asarray(w_bounds)))&(w_bounds[0]>=0)&(w_bounds[1]>=w_bounds[0])
        lo=jnp.maximum(lo,w_bounds[0]);hi=jnp.minimum(hi,w_bounds[1])
    opened=above&(hi>lo)&valid;lo=jnp.where(opened,lo,1.1);hi=jnp.where(opened,hi,1.1)
    active=jnp.arange(cache.spline.x.size)<cache.count
    original=jnp.where(active,cache.spline.x,cache.spline.x[0])
    outer=jnp.concatenate((original,jnp.atleast_1d(parameters['join']['Wcut'])))
    stored=phase.positive_sqrt(m*m+(m/mn)*(outer*outer-mn*mn))
    # Strict interior placement follows the physical endpoint at exact ties.
    # Physical coincident discontinuities need their own derivative status;
    # this raw API makes no global topology qualification.
    interior=jnp.where((stored>lo)&(stored<hi),stored,lo)
    edges=jnp.sort(jnp.concatenate((jnp.asarray([lo,hi]),interior)))
    return opts,cache,edges,valid,opened


def _nodes(grid,parameters,energy,opts,bounds,*,q2_bounds,x_bounds,y_bounds,q_order,x_order,log_panels,fresh_total_profile):
    keys=('mass','lepton_mass','current','phase_space','model','pdf_model','charm_pdf_model','charm_off','assume_free_nucleon','nucleon_mass')
    geometry={k:opts[k] for k in keys if k in opts}
    cuts=dis_native_total_integrals.threshold_splits(parameters['dis'],energy,**geometry)
    extra=kno_pdf_crossings.frozen_q_splits(grid,parameters['dis'],opts['mass'],bounds,q2_bounds,
        model=opts.get('model','BY'),pdf_model=opts.get('pdf_model','BYPDF'))
    cuts=jnp.concatenate((jnp.atleast_1d(cuts),extra))
    return dis_integrals.nodes(grid,parameters['dis'],energy,family='QPM',q2_bounds=q2_bounds,x_bounds=x_bounds,y_bounds=y_bounds,
        w_bounds=bounds,q_order=q_order,x_order=x_order,log_panels=log_panels,q2_splits=cuts,
        em_charm_subtraction=fresh_total_profile and opts['current']==Current.EM,**geometry)


def panel_edges(parameters,energy,*,w_bounds=None,fresh_total_profile=False,**options):
    """Live stored-W cache panels, with scalar input/support flags."""
    _,_,edges,valid,opened=_prepare(parameters,energy,options,w_bounds,fresh_total_profile)
    return edges,valid,opened


def panel_nodes(grid,parameters,energy,bounds,*,fresh_total_profile=False,q2_bounds=None,x_bounds=None,y_bounds=None,
                q_order=4,x_order=4,log_panels=2,**options):
    """Export one live W panel's xy measure for independent native evaluation."""
    opts=kno_integrals._options(parameters,'cached',fresh_total_profile,options)
    return _nodes(grid,parameters,energy,opts,bounds,q2_bounds=q2_bounds,x_bounds=x_bounds,y_bounds=y_bounds,
        q_order=q_order,x_order=x_order,log_panels=log_panels,fresh_total_profile=fresh_total_profile)


def integral(grid,parameters,energy,*,fresh_total_profile=False,q2_bounds=None,x_bounds=None,y_bounds=None,w_bounds=None,
             q_order=4,x_order=4,log_panels=2,**options):
    """Raw native xy-density projection in GeV^-2, with live cached spline."""
    opts,cache,edges,valid,opened=_prepare(parameters,energy,options,w_bounds,fresh_total_profile)
    for bound in (q2_bounds,x_bounds,y_bounds):
        if bound is not None:
            if len(bound)!=2:raise ValueError('Two bin endpoints required')
            valid &= jnp.all(jnp.isfinite(jnp.asarray(bound)))&(bound[0]>=0)&(bound[1]>=bound[0])
    if x_bounds is not None:valid &= x_bounds[1]<=1
    if y_bounds is not None:valid &= y_bounds[1]<=1
    bare=dis_native_total.qpm_fresh_integrand if fresh_total_profile else dis_general.qpm_dxy
    def point(pair):
        x,y=pair;value=bare(grid,parameters['dis'],energy,x,y,**opts)
        join=kno_cached.evaluate(cache,parameters['join'],energy,x,y,nucleon_mass=opts['nucleon_mass'],current=opts['current'])
        return jnp.maximum(0.,value*join)
    def compute(bounds):
        x,y,weights,good=_nodes(grid,parameters,energy,opts,bounds,q2_bounds=q2_bounds,x_bounds=x_bounds,y_bounds=y_bounds,
            q_order=q_order,x_order=x_order,log_panels=log_panels,fresh_total_profile=fresh_total_profile)
        safe=jnp.stack((jnp.where(weights!=0,x,.2),jnp.where(weights!=0,y,.4)),axis=1)
        values=jax.lax.map(jax.checkpoint(point),safe,batch_size=128)
        value=jnp.sum(jnp.where(weights!=0,weights*values,0.))
        return jnp.where(good&jnp.all(jnp.isfinite(values)),value,jnp.nan)
    def at_panel(bounds):return jax.lax.cond(bounds[1]>bounds[0],jax.checkpoint(compute),lambda _:jnp.asarray(0.),bounds)
    values=jax.lax.map(at_panel,jnp.stack((edges[:-1],edges[1:]),axis=1))
    # Validate the bare child even for an empty bin; invalid parameters may not
    # be hidden by the zero-width-panel branch.
    child_check=bare(grid,parameters['dis'],10.,.2,.4,**opts)
    value=jnp.sum(values)
    return jnp.where(valid&jnp.isfinite(child_check),jnp.where(opened,value,0.),jnp.nan)
