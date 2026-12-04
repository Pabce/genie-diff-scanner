"""Moving-boundary integration of the explicit QPM/Aivazis native xy measure.

No event-sampling law is imported. Native totals may use a separate stochastic
integrator. Numerical rules require value and derivative refinement per profile.
"""
import jax
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.assets.grv98 import diagonal_crossings
from genie_diff_scanner.core import Current
from . import dis_general,charm_dis,dis_structure,inelastic_phase_space as phase


def _ordered_edges(cuts):
    """Coalesce exact duplicate numerical edges, including their tangents.

    Equal endpoints of a discarded zero-width panel must move together so
    continuous-density boundary terms cancel. No neighborhood is merged or
    smoothed. This does not certify independently coincident physical jumps.
    Input order gives mandatory physical boundaries priority over spare knots.
    """
    edges=jnp.sort(cuts,stable=True)
    def follow(previous,cut):
        edge=jnp.where(cut==previous,previous,cut)
        return edge,edge
    _,tail=jax.lax.scan(follow,edges[0],edges[1:])
    return jnp.concatenate((edges[:1],tail))


def quadratic_roots(a,b,c):
    disc=b*b-4*a*c;root=phase.positive_sqrt(disc)
    large=-.5*(b+jnp.where(b>=0,root,-root))
    r1=large/jnp.where(a!=0,a,1.);r2=c/jnp.where(large!=0,large,1.)
    valid=(disc>=0)&(a!=0)
    return jnp.where(valid,jnp.minimum(r1,r2),-1.),jnp.where(valid,jnp.maximum(r1,r2),-1.)


def q2_at_fixed_x(energy,mass,lepton_mass,x,*,current):
    """Analytic angular-boundary crossings at fixed Bjorken x."""
    e,m,ml=energy,mass,lepton_mass;ml2=ml*ml
    s=m*m+2*m*e+(ml2 if current==Current.EM else 0.);a=m*e/s;b=s+ml2-m*m
    r=1/jnp.where(x>0,x,1.)-1
    lo,hi=quadratic_roots(1+2*a*r,2*ml2-2*a*b+2*a*r*ml2,ml2*ml2-2*a*b*ml2+4*a*a*s*ml2)
    return jnp.where(x>0,lo,0.),jnp.where(x>0,hi,0.)


def inverse_scaling(p,xi,q2,model):
    """Positive-branch inverse of native BY xi(x,Q²), or QPM identity."""
    if model=='QPM':return xi
    if model!='BY':raise ValueError('QPM/BY scaling required')
    safe=jnp.where(xi>0,xi,1.)
    k=(q2+p['BY-B'])/safe-p['BY-A'];den=k*k-dis_structure.Constants().proton_mass**2*q2
    valid=(xi>0)&(k>0)&(den>0)
    return jnp.where(valid,q2*k/jnp.where(valid,den,1.),1.)


def inverse_charm_xi(p,xi,q2,mass):
    """Inverse of xi=eta*(1+mc²/Q²), including the hit mass in eta."""
    eta=xi/(1+p['Charm-Mass']**2/q2);den=1-mass*mass*eta*eta/q2
    return jnp.where((eta>0)&(den>0),eta/jnp.where(den>0,den,1.),1.)


def effective_pdf_q(p,q2,model,structure_floor=None):
    result=q2 if structure_floor is None else jnp.maximum(q2,structure_floor)
    return jnp.maximum(result,p['PDF-Q2min']) if model=='BYPDF' else result


def x_partitions(grid,p,q2,lo,hi,*,family,mass,current,model='BY',pdf_model='BYPDF',charm_pdf_model='GRV98LO',
                 charm_off=False,assume_free_nucleon=False,phase_space=phase.Constants(),nucleon_mass=None,em_charm_subtraction=False,w_splits=None):
    """All PDF triangle and native discontinuity boundaries at fixed Q².

    BY/charm inverses keep XML-dependent cell and charm thresholds live. The
    experimental nuclear-factor clip x=.75 is a separate fixed boundary.
    """
    edges=[jnp.asarray([lo,hi])]
    if w_splits is not None:
        denominator=jnp.atleast_1d(w_splits)**2-mass*mass+q2
        edges.append(jnp.where(denominator>0,q2/jnp.where(denominator>0,denominator,1.),0.))
    edges.append(jnp.atleast_1d(.75))
    if family=='QPM':
        sp=p['structure'];lookup_q=effective_pdf_q(p['pdf'],q2,pdf_model,sp['PDF-Q2min'])
        knots=jnp.concatenate((grid.x,diagonal_crossings(grid,lookup_q)))
        edges.append(inverse_scaling(sp,knots,q2,model))
        if current==Current.CC and not charm_off:
            slow=1+sp['Charm-Mass']**2/q2
            edges.append(inverse_scaling(sp,knots/slow,q2,model))
            delta=(mass+dis_structure.Constants().lightest_charm_hadron_mass)**2-mass*mass
            edges.append(inverse_scaling(sp,jnp.asarray([q2/(q2+delta),1/slow]),q2,model))
        use_charm=(current==Current.CC or (em_charm_subtraction and current==Current.EM)) and not assume_free_nucleon
        cp,pp=p['charm'],p['charm_pdf'];cpdf=charm_pdf_model
    elif family=='CHARM':use_charm=current==Current.CC;cp,pp=p['charm'],p['pdf'];cpdf=pdf_model
    else:raise ValueError('QPM or CHARM density required')
    if use_charm:
        mn=mass if nucleon_mass is None else nucleon_mass
        charm_q=q2*mn/mass
        lookup_q=effective_pdf_q(pp,charm_q,cpdf)
        knots=jnp.concatenate((grid.x,diagonal_crossings(grid,lookup_q)))
        edges.append(inverse_charm_xi(cp,knots,charm_q,mn))
        wcharm=phase_space.neutron_mass+phase_space.lightest_charm_hadron_mass
        edges.append(jnp.asarray([q2/(wcharm*wcharm-mass*mass+q2)]))
    return _ordered_edges(jnp.clip(jnp.concatenate(edges),lo,hi))


def nodes(grid,p,energy,*,family,mass,lepton_mass,current,q2_bounds=None,x_bounds=None,y_bounds=None,w_bounds=None,
          q_order=4,x_order=4,log_panels=8,phase_space=phase.Constants(),model='BY',pdf_model='BYPDF',
          charm_pdf_model='GRV98LO',charm_off=False,assume_free_nucleon=False,nucleon_mass=None,em_charm_subtraction=False,
          q2_splits=None,w_splits=None):
    """Return flattened x,y and weights for d²σ/dxdy, plus numeric domain flag.

    Bounds optionally intersect x, y, W and Q² bins. Q² is outermost: native
    allowed W at fixed Q² is algebraically inverted from Q2Lim_W, retaining the
    massive EM convention. The xy Jacobian is 1/(2 M E x). Moving XML cutoffs and
    all x/PDF/charm boundaries are recomputed, including under differentiation.
    Optional w_splits adds live stored-W surfaces to both inner partitions and
    their outer angular/bin intersections; omitting it preserves prior rules.
    """
    if type(q_order) is not int or type(x_order) is not int or min(q_order,x_order)<2 or type(log_panels) is not int or log_panels<1:
        raise ValueError('Positive static quadrature counts required')
    if family not in ('QPM','CHARM'):raise ValueError('QPM/CHARM family required')
    if not isinstance(em_charm_subtraction,bool):raise ValueError('Native EM-charm selector is discrete')
    if em_charm_subtraction and family!='QPM':raise ValueError('EM charm subtraction is a QPM total-profile dependency')
    if family=='CHARM' and current==Current.EM:raise ValueError('Charm is weak only')
    for bound in (q2_bounds,x_bounds,y_bounds,w_bounds):
        if bound is not None and len(bound)!=2:raise ValueError('Two bin endpoints required')
    c=phase_space;e=jnp.asarray(energy);m=jnp.asarray(mass);ml=jnp.asarray(lepton_mass)
    wl,wh,_,_,above=phase.dis_limits(e,m,ml,m,current=current,charm=family=='CHARM',constants=c)
    if w_bounds is not None:wl=jnp.maximum(wl,w_bounds[0]);wh=jnp.minimum(wh,w_bounds[1])
    _,_,ql,qh,_=phase.dis_limits(e,m,ml,wl,current=current,charm=family=='CHARM',constants=c)
    if q2_bounds is not None:ql=jnp.maximum(ql,q2_bounds[0]);qh=jnp.minimum(qh,q2_bounds[1])
    nonempty=above&(wl>0)&(wh>wl)&(ql>0)&(qh>ql)
    es=jnp.where(nonempty,e,10.);ms=jnp.where(m>0,m,.938272081);mls=jnp.where(ml>=0,ml,0.)
    ql=jnp.where(nonempty,ql,1.);qh=jnp.where(nonempty,qh,1.)
    logarithmic=jnp.geomspace(ql,qh,log_panels+1)
    qedges=[logarithmic[jnp.asarray([0,log_panels])]]
    if q2_splits is not None:qedges.append(jnp.atleast_1d(q2_splits))
    wr=jnp.asarray([wl,wh])
    if w_splits is not None:
        ws=jnp.clip(jnp.atleast_1d(w_splits),jnp.where(nonempty,wl,1.1),jnp.where(nonempty,wh,1.1))
        wr=jnp.concatenate((wr,ws))
        _,_,wqlo,wqhi,_=phase.dis_limits(es,ms,mls,ws,current=current,charm=family=='CHARM',constants=c)
        qedges.extend((wqlo,wqhi))
    # Resolve integration-limit branch changes before increasing quadrature.
    # Without the fixed-x/angle crossings, a finite x bin has an interior Q²
    # kink even though every inner PDF cell has been split exactly.
    _,_,qwhlo,qwhhi,_=phase.dis_limits(es,ms,mls,wh,current=current,charm=family=='CHARM',constants=c)
    qedges.append(jnp.asarray([qwhlo,qwhhi]))
    if x_bounds is not None:
        xb=jnp.asarray(x_bounds);xql,xqh=q2_at_fixed_x(es,ms,mls,xb,current=current)
        qedges.extend((xql,xqh))
        den=jnp.where(xb<1,1-xb,1.)
        crossings=xb[:,None]*(wr[None,:]**2-ms*ms)/den[:,None]
        qedges.append(jnp.where(xb[:,None]<1,crossings,qh).ravel())
    if y_bounds is not None:
        yb=jnp.asarray(y_bounds);ml2=mls*mls
        ss=ms*ms+2*ms*es+(ml2 if current==Current.EM else 0.);aa=ms*es/ss
        bb=ss+ml2-ms*ms-2*ms*es*yb
        yl,yh=quadratic_roots(1-2*aa,2*ml2-2*aa*(bb+ml2),ml2*ml2-2*aa*bb*ml2+4*aa*aa*ss*ml2)
        qedges.extend((yl,yh,(ms*ms+2*ms*es*yb[:,None]-wr[None,:]**2).ravel()))
        if x_bounds is not None:qedges.append((2*ms*es*jnp.asarray(x_bounds)[:,None]*yb[None,:]).ravel())
    if family=='QPM':
        qedges.append(jnp.asarray([p['structure']['PDF-Q2min'],p['structure']['LowQ2CutoffF1F2']]))
        if pdf_model=='BYPDF':qedges.append(jnp.atleast_1d(p['pdf']['PDF-Q2min']))
    use_charm=(current==Current.CC or (em_charm_subtraction and current==Current.EM)) and (family=='CHARM' or not assume_free_nucleon)
    if use_charm:
        mn=ms if nucleon_mass is None else nucleon_mass
        ratio=ms/mn
        qedges.extend((grid.q2*ratio,jnp.asarray([.8*ratio])))
        cp=p['pdf'] if family=='CHARM' else p['charm_pdf']
        cm=pdf_model if family=='CHARM' else charm_pdf_model
        if cm=='BYPDF':qedges.append(jnp.atleast_1d(cp['PDF-Q2min']*ratio))
    # The same knots are retained. Physical/root/control boundaries precede
    # auxiliary log/PDF/legacy knots when two entries are exactly equal.
    qedges.extend((logarithmic[1:-1],grid.q2,jnp.asarray([.35,.8])))
    qe=_ordered_edges(jnp.clip(jnp.concatenate(qedges),ql,qh));width=jnp.log(qe[1:]/qe[:-1])
    qn,qw=np.polynomial.legendre.leggauss(q_order);xn,xw=np.polynomial.legendre.leggauss(x_order)
    q=(qe[:-1,None]*jnp.exp(width[:,None]*jnp.asarray((qn+1)/2))).ravel()
    qweight=(q.reshape(-1,q_order)*width[:,None]*jnp.asarray(qw/2)).ravel()
    s=ms*ms+2*ms*es+(mls*mls if current==Current.EM else 0.);a=ms*es/s
    max_w2=s+mls*mls-(q+mls*mls)/(2*a)-2*s*mls*mls*a/(q+mls*mls)
    top_w2=jnp.minimum(wh*wh,max_w2)
    dlo=top_w2-ms*ms+q;dhi=wl*wl-ms*ms+q
    xlo=jnp.maximum(0.,q/jnp.where(dlo>0,dlo,1.));xhi=jnp.minimum(1.,q/jnp.where(dhi>0,dhi,1.))
    if x_bounds is not None:xlo=jnp.maximum(xlo,x_bounds[0]);xhi=jnp.minimum(xhi,x_bounds[1])
    if y_bounds is not None:
        xlo=jnp.maximum(xlo,q/(2*ms*es*jnp.maximum(y_bounds[1],1e-300)))
        xhi=jnp.minimum(xhi,q/(2*ms*es*jnp.maximum(y_bounds[0],1e-300)))
    opened=(top_w2>wl*wl)&(dlo>0)&(dhi>0)&(xhi>xlo)&(xlo>0)&nonempty
    xlo=jnp.where(opened,xlo,.2);xhi=jnp.where(opened,xhi,.2)
    partition=lambda qq,ll,hh:x_partitions(grid,p,qq,ll,hh,family=family,mass=ms,current=current,model=model,pdf_model=pdf_model,charm_pdf_model=charm_pdf_model,charm_off=charm_off,assume_free_nucleon=assume_free_nucleon,phase_space=c,nucleon_mass=nucleon_mass,em_charm_subtraction=em_charm_subtraction,w_splits=w_splits)
    edges=jax.vmap(partition)(q,xlo,xhi);dx=edges[:,1:]-edges[:,:-1]
    x=edges[:,:-1,None]+dx[:,:,None]*jnp.asarray((xn+1)/2)
    y=q[:,None,None]/(2*ms*es*x)
    weights=qweight[:,None,None]*dx[:,:,None]*jnp.asarray(xw/2)/(2*ms*es*x)
    weights=jnp.where(opened[:,None,None],weights,0.)
    valid=jnp.isfinite(e)&(e>0)&jnp.isfinite(m)&(m>0)&jnp.isfinite(ml)&(ml>=0)
    if q2_splits is not None:valid &= jnp.all(jnp.isfinite(jnp.asarray(q2_splits)))
    if w_splits is not None:valid &= jnp.all(jnp.isfinite(jnp.asarray(w_splits)))&jnp.all(jnp.asarray(w_splits)>=0)
    for bound in (q2_bounds,x_bounds,y_bounds,w_bounds):
        if bound is not None:valid &= jnp.all(jnp.isfinite(jnp.asarray(bound)))&(bound[1]>=bound[0])&(bound[0]>=0)
    if x_bounds is not None:valid &= x_bounds[1]<=1
    if y_bounds is not None:valid &= y_bounds[1]<=1
    return x.ravel(),y.ravel(),weights.ravel(),valid


def integral(grid,parameters,energy,*,family,q2_bounds=None,x_bounds=None,y_bounds=None,w_bounds=None,
             q_order=4,x_order=4,log_panels=8,**options):
    """Native-density projection, GeV^-2; refine values and derivatives separately."""
    opts=dict(options);opts.setdefault('phase_space',phase.Constants())
    opts.setdefault('pdf_model','BYPDF' if family=='QPM' else 'GRV98LO')
    opts.setdefault('nucleon_mass',.938272081 if opts['hit_pdg']==2212 else .939565413)
    keys=('mass','lepton_mass','current','phase_space','model','pdf_model','charm_pdf_model','charm_off','assume_free_nucleon','nucleon_mass')
    geometry={k:opts[k] for k in keys if k in opts}
    x,y,weights,valid=nodes(grid,parameters,energy,family=family,q2_bounds=q2_bounds,x_bounds=x_bounds,y_bounds=y_bounds,w_bounds=w_bounds,
        q_order=q_order,x_order=x_order,log_panels=log_panels,**geometry)
    kernel=dis_general.qpm_dxy if family=='QPM' else charm_dis.aivazis_dxy
    # Zero-width panels still trace; their harmless supported coordinates avoid
    # underflow/division artifacts without changing any live integration node.
    xx=jnp.where(weights!=0,x,.2);yy=jnp.where(weights!=0,y,.4)
    evaluate=jax.checkpoint(lambda pair:kernel(grid,parameters,energy,pair[0],pair[1],**opts))
    values=jax.lax.map(evaluate,jnp.stack((xx,yy),axis=1),batch_size=128)
    result=jnp.sum(jnp.where(weights!=0,values*weights,0.))
    return jnp.where(valid&jnp.all(jnp.isfinite(values)),result,jnp.nan)
