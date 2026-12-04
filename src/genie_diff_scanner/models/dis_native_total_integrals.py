"""Raw quadrature for the explicitly selected fresh native DIS total profile.

Refine values and derivatives separately. This does not implement cached native
splines, does not fold nuclear momentum and provides no error certificate.
"""
from functools import partial
import jax
import jax.numpy as jnp
from genie_diff_scanner.core import Current
from . import dis_integrals,dis_native_total,dis_structure,inelastic_phase_space as phase


def _slow_support_boundary(q,variables,upper):
    e,m,ml,incoming2,wl,wh,by_a,by_b,proton_mass,delta,use_by=variables
    s=m*m+2*m*e+incoming2;a=m*e/s
    max_w2=s+ml*ml-(q+ml*ml)/(2*a)-2*s*ml*ml*a/(q+ml*ml)
    w2=wl*wl if upper else jnp.minimum(wh*wh,max_w2)
    x=q/(w2-m*m+q)
    xi=2*x*(q+by_b)/(q*(1+jnp.sqrt(1+(2*proton_mass*x)**2/q))+2*by_a*x)
    xi=jnp.where(use_by,xi,x)
    return xi-q/(q+delta)


@partial(jax.custom_jvp,nondiff_argnums=(3,))
def _support_root(lo,hi,variables,upper):
    flo=_slow_support_boundary(lo,variables,upper)
    fhi=_slow_support_boundary(hi,variables,upper)
    sign=flo>=0
    def step(_,interval):
        left,right=interval;mid=(left+right)/2
        same=(_slow_support_boundary(mid,variables,upper)>=0)==sign
        return jnp.where(same,mid,left),jnp.where(same,right,mid)
    left,right=jax.lax.fori_loop(0,60,step,(lo,hi))
    return jnp.where(flo==0,lo,jnp.where(fhi==0,hi,(left+right)/2))


@_support_root.defjvp
def _support_root_jvp(upper,primals,tangents):
    lo,hi,variables=primals;_,_,dvariables=tangents
    root=_support_root(lo,hi,variables,upper)
    derivative=jax.grad(_slow_support_boundary,argnums=0)(root,variables,upper)
    _,numerator=jax.jvp(lambda v:_slow_support_boundary(root,v,upper),(variables,),(dvariables,))
    # Bracket endpoints only locate an interior root; implicit differentiation
    # follows the live boundary equation rather than the bisection decisions.
    return root,-numerator/jnp.where(derivative!=0,derivative,jnp.nan)


def threshold_splits(parameters,energy,*,mass,lepton_mass,current,phase_space=phase.Constants(),
                     model='BY',charm_off=False,**unused):
    """Outer intersections of charm support with native angular boundaries.

    The structure-function slow PDF and the Aivazis child have distinct charm
    thresholds. Inner x partitions alone do not split their outer onset/end.
    These live intersections change quadrature geometry, never the density.
    """
    c=phase_space;e=jnp.asarray(energy);m=jnp.asarray(mass);ml=jnp.asarray(lepton_mass)
    wl,wh,_,_,above=phase.dis_limits(e,m,ml,m,current=current,constants=c)
    _,_,ql,qh,_=phase.dis_limits(e,m,ml,wl,current=current,constants=c)
    active=above&(ql>0)&(qh>ql)
    ql=jnp.where(active,ql,1.);qh=jnp.where(active,qh,1.)
    splits=[]
    if current in (Current.CC,Current.EM):
        wcharm=c.neutron_mass+c.lightest_charm_hadron_mass
        _,_,cl,ch,_=phase.dis_limits(e,m,ml,wcharm,current=current,charm=True,constants=c)
        splits.append(jnp.clip(jnp.asarray([cl,ch]),ql,qh))
    if current==Current.CC and not charm_off:
        p=parameters['structure'];constants=dis_structure.Constants()
        es=jnp.where(active,e,10.);ms=jnp.where(active,m,constants.proton_mass);mls=jnp.where(active,ml,.1056583745)
        wls=jnp.where(active,wl,c.neutron_mass+c.pion_mass)
        whs=jnp.where(active,wh,jnp.sqrt(ms*ms+2*ms*es)-mls-c.small_number)
        delta=jnp.maximum((ms+constants.lightest_charm_hadron_mass)**2-ms*ms,p['Charm-Mass']**2)
        variables=jnp.asarray([es,ms,mls,0.,wls,whs,p.get('BY-A',0.),p.get('BY-B',0.),constants.proton_mass,delta,float(model=='BY')])
        bracket=jnp.geomspace(ql,qh,33)
        for upper in (False,True):
            f=jax.vmap(lambda q:_slow_support_boundary(q,variables,upper))(bracket)
            crossing=(f[:-1]*f[1:]<=0)&~((f[:-1]==0)&(f[1:]==0))&active
            roots=jax.vmap(lambda a,b:_support_root(a,b,variables,upper))(bracket[:-1],bracket[1:])
            splits.append(jnp.where(crossing,roots,ql))
    return jnp.concatenate(splits) if splits else jnp.asarray([ql])


def integral(grid,parameters,energy,*,q2_bounds=None,x_bounds=None,y_bounds=None,w_bounds=None,
             q_order=4,x_order=4,log_panels=8,**options):
    opts=dict(options)
    if 'assume_free_nucleon' in opts or 'no_nuclear_correction' in opts:
        raise ValueError('Fresh native DIS total sets its own interaction bits')
    opts.setdefault('phase_space',phase.Constants());opts.setdefault('pdf_model','BYPDF')
    opts.setdefault('nucleon_mass',.938272081 if opts['hit_pdg']==2212 else .939565413)
    keys=('mass','lepton_mass','current','phase_space','model','pdf_model','charm_pdf_model','charm_off','nucleon_mass')
    geometry={k:opts[k] for k in keys if k in opts}
    splits=threshold_splits(parameters,energy,**geometry)
    x,y,weights,valid=dis_integrals.nodes(grid,parameters,energy,family='QPM',q2_bounds=q2_bounds,
        x_bounds=x_bounds,y_bounds=y_bounds,w_bounds=w_bounds,q_order=q_order,x_order=x_order,
        log_panels=log_panels,em_charm_subtraction=opts['current']==Current.EM,q2_splits=splits,**geometry)
    xx=jnp.where(weights!=0,x,.2);yy=jnp.where(weights!=0,y,.4)
    evaluate=jax.checkpoint(lambda pair:dis_native_total.qpm_fresh_integrand(grid,parameters,energy,pair[0],pair[1],**opts))
    values=jax.lax.map(evaluate,jnp.stack((xx,yy),axis=1),batch_size=128)
    result=jnp.sum(jnp.where(weights!=0,values*weights,0.))
    return jnp.where(valid&jnp.all(jnp.isfinite(values)),result,jnp.nan)
