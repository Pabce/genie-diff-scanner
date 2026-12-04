"""Developing regular equation-domain Smith--Moniz nuclear total.

This is a raw deterministic projection of the unchanged public 2D density.
It is not a copy of the default adaptive integrator or finite-tolerance native
threshold minimizer. Refinement and native evidence are required separately.
"""
import jax
import jax.numpy as jnp
from genie_diff_scanner.core.contracts import Prediction,Status,Measure
from genie_diff_scanner.numerics.moving_boundary import gauss_legendre
from . import nuclear_smith_moniz as sm
from . import nuclear_smith_moniz_projection as projection
from . import nuclear_smith_moniz_threshold as opening
from . import nuclear_smith_moniz_q2 as qgeometry
from . import nuclear_smith_moniz_phase as phase
from . import nuclear_smith_moniz_total_geometry as outer
from . import nuclear_smith_moniz_inner_geometry as inner
from . import nuclear_smith_moniz_endpoint_geometry as endpoint
from .res_mk_panels import continuous_panels

MEASURE=Measure((),'GeV^-2','per_nucleus',support_description='Raw regular equation-defined nuclear Smith-Moniz Q2/nu integral; native96 momentum projection by default')



def _lab_cosine(q2, energy, mass, transfer):
    outgoing = energy - transfer
    p2 = outgoing*outgoing-mass*mass
    p = jnp.sqrt(jnp.where(p2>0,p2,1.))
    return jnp.where(p2>0, (outgoing-(q2+mass*mass)/(2*energy))/p, jnp.inf)


def _cosine_crossings(q2, energy, mass, c_lo, c_hi, low, high):
    # Solve El - cos(theta)*sqrt(El²-ml²) = (Q²+ml²)/(2E).
    # Keep only roots of the unsquared equation's sign convention.
    q = (q2+mass*mass)/(2*energy)
    c = jnp.asarray([c_lo,c_hi])
    a = 1-c*c
    delta = q*q-a*mass*mass
    root = jnp.where(delta>0,jnp.sqrt(jnp.where(delta>0,delta,1.)),0.)
    safe_a = jnp.where(a>0,a,1.)
    first = (q+jnp.abs(c)*root)/safe_a
    second = (q*q+c*c*mass*mass)/jnp.where(
        q+jnp.abs(c)*root>0, q+jnp.abs(c)*root, 1.)
    # At |c|=1 only the finite rational root remains. At vanishing
    # discriminant or c=0 both algebraic roots coincide.
    endpoints = jnp.stack((first,second))
    qualifying = ((delta>=0)[None,:] & (endpoints>=mass)
                  & ((c*(endpoints-q)>=0) | (c==0)))
    qualifying &= jnp.stack((a>0,jnp.ones_like(a,dtype=bool)))
    cuts = energy-endpoints
    return jnp.where(qualifying & (cuts>low) & (cuts<high),cuts,low).reshape(-1)

def _cosine_surface_cuts(medium,residual_mass,energy,energy_bin,cosines):
    """Outer Q² contacts of a fixed lab angle with native transfer surfaces.

    Writing t=E'+p' makes both Q² and nu quadratic numerators divided
    by t. The two Fermi surfaces give a quartic and the residual-mass
    floor and p=0 line give quadratics. All roots partition a continuous
    inner integral. Unused branches add harmless subdivisions.
    """
    from .mec_map_roots import real_roots
    mi,mf,mt,ml,kf,er=medium
    elo,ehi=(ml,energy) if energy_bin is None else energy_bin
    elo=jnp.maximum(ml,elo);ehi=jnp.minimum(energy,ehi)
    def lightcone(ep):
        p2=(ep-ml)*(ep+ml)
        return ep+jnp.where(p2>0,jnp.sqrt(jnp.where(p2>0,p2,1.)),0.)
    lower,upper=lightcone(elo),lightcone(ehi)
    ef=jnp.sqrt(mi*mi+kf*kf)
    u=ef-er;b=u*u-kf*kf;final_p2=u*u-mf*mf
    t=jnp.array([0.,1.,0.])
    nu=jnp.array([-.5*ml*ml,energy,-.5])
    def angle(c):
        q=jnp.array([energy*(1+c)*ml*ml,-ml*ml,energy*(1-c)])
        def contacts(polynomial,enabled=True):
            ts=real_roots(polynomial,lower,upper).roots
            active=(ts>lower)&(ts<upper)&enabled
            safe=jnp.where(active,ts,1.)
            return jnp.where(active,jnp.polyval(q[::-1],safe)/safe,-1.)
        fermi=u*nu-.5*(q+(mf*mf-b)*t)
        occupancy=.5*((kf*kf-final_p2)*t-q)
        nn=jnp.convolve(nu,nu);qt=jnp.convolve(q,t)
        outside=jnp.convolve(fermi,fermi)-kf*kf*(nn+qt)
        joining=(ef*ef-final_p2)*nn-2*ef*jnp.convolve(occupancy,nu)+jnp.convolve(occupancy,occupancy)-final_p2*qt
        return jnp.concatenate((contacts(outside),contacts(joining,final_p2>=0),
            contacts(2*mt*nu-q+(mt*mt-(residual_mass+mf)**2)*t),
            contacts(2*(mi-er)*nu-q+((mi-er)**2-mf*mf)*t),
            contacts(nu-(ef-mi)*t),contacts(nu)))
    def selected(c):
        return jax.lax.cond((jnp.abs(c)<1.)&(upper>lower),angle,lambda _:jnp.full((16,),-1.),c)
    return jax.lax.map(selected,cosines).ravel()


def _lab_outer_cuts(medium, residual_mass, energy, energy_bin, cosine_bin):
    """Lab chart corners, caustics, and energy-edge transfer intersections."""
    mi,mf,mt,ml,kf,er=medium
    cuts=[]
    if cosine_bin is not None:
        cosines=jnp.asarray(cosine_bin)
        cuts.append(_cosine_surface_cuts(medium,residual_mass,energy,energy_bin,cosines))
        # A positive-cosine curve Q²(E') has an internal minimum where
        # dQ²/dE' = 0. Only the forward branch has that turning point.
        a=1-cosines*cosines
        root=jnp.where(a>0.,jnp.sqrt(jnp.where(a>0.,a,1.)),0.)
        tangency=2*energy*ml*root-ml*ml
        cuts.append(jnp.where((cosines>0)&(a>0),tangency,-1.))
    if energy_bin is not None:
        energies=jnp.asarray(energy_bin)
        physical=energies>=ml
        p2=(energies-ml)*(energies+ml)
        p=jnp.where(p2>0.,jnp.sqrt(jnp.where(p2>0.,p2,1.)),0.)
        cosines = jnp.asarray((-1.,1.) if cosine_bin is None else cosine_bin)
        corners=2*energy*(energies[:,None]-p[:,None]*cosines)-ml*ml
        cuts.append(jnp.where(physical[:,None],corners,-1.).ravel())
        nu=energy-energies
        nuclear=2*mt*nu+mt*mt-(residual_mass+mf)**2
        cuts.append(nuclear)
        # From (u*nu - (Q²+mf²-b)/2)^2 = kF² (nu²+Q²).
        u=jnp.sqrt(mi*mi+kf*kf)-er
        b=u*u-kf*kf
        d=2*u*nu-mf*mf+b
        rad=d+kf*kf+nu*nu
        root=jnp.sqrt(jnp.where(rad>0.,rad,1.))
        fermi=d[:,None]+2*kf*kf+2*kf*root[:,None]*jnp.asarray([-1.,1.])
        cuts.append(jnp.where(rad[:,None]>0.,fermi,-1.).ravel())
    return jnp.concatenate(cuts) if cuts else jnp.empty(0)


def _zero_transfer_cuts(medium, residual_mass, energy, lower, upper):
    """Outer Q² roots at nu=0, where occupancy exhausts the native p interval."""
    mi,mf,mt,ml,kf,er=medium
    u=jnp.sqrt(mi*mi+kf*kf)-er
    # nu_1,2=0 implies ((Q²+mf²-b)/2)²=kf² Q², with b=u²-kf².
    d=u*u-mf*mf
    root=jnp.sqrt(jnp.where(d>0,d,1.))
    fermi=(root+jnp.asarray([-kf,kf]))**2
    # The lepton maximum nu is zero when (Q²+ml²)²=4 E² Q².
    ell=energy*energy-ml*ml
    pl=jnp.sqrt(jnp.where(ell>0,ell,1.))
    lepton=(energy+jnp.asarray([-pl,pl]))**2
    nuclear=jnp.asarray([mt*mt-(residual_mass+mf)**2])
    cuts=jnp.concatenate((fermi,lepton,nuclear))
    regular=jnp.array([d>0,d>0,ell>0,ell>0,True])
    exothermic=(er<0.) | (residual_mass+mf<mt)
    return jnp.where(regular&exothermic&(cuts>lower)&(cuts<upper),cuts,lower)


def integral(parameters,medium,spec,energy,residual_mass,*,constants=sm.Constants(),
             q_order=8,nu_order=12,momentum_order=96,q2_lower=None,q2_upper=None,
             energy_bin=None,cosine_bin=None):
    """Raw regular A>=4 total with live physical boundaries and all controls.

    Regular nuclear inputs use timelike effective nucleon masses. A zero
    lower Q² uses the endpoint-resolving sine map. Physical below-threshold
    zero requires valid model inputs. The projected child supplies species
    multiplicity and the XML rate scale.
    """
    if any(type(n) is not int or n<2 for n in (q_order,nu_order,momentum_order)):
        raise ValueError('Static Gaussian orders >=2 required')
    data=jnp.asarray((*medium,residual_mass,energy))
    if data.shape!=(8,):raise ValueError('Scalar medium, residual mass and energy required')
    mi,mf,mt,ml,kf,er,mr,e=data
    input_valid=(jnp.all(jnp.isfinite(data))&(mi>0)&(mf>0)&(mt>0)&(ml>0)
                 &(kf>0)&(mi>er)&(mr>0)&(e>0))
    for edge in (q2_lower, q2_upper):
        if edge is not None:
            if jnp.ndim(edge):
                raise ValueError('Scalar Q² bin endpoints required')
            input_valid &= jnp.isfinite(edge) & (edge >= 0)
    if q2_lower is not None and q2_upper is not None:
        input_valid &= q2_upper >= q2_lower
    if energy_bin is not None:
        e_lo, e_hi = jnp.asarray(energy_bin)
        input_valid &= jnp.isfinite(e_lo) & jnp.isfinite(e_hi) & (e_lo >= 0) & (e_hi >= e_lo)
    if cosine_bin is not None:
        c_lo, c_hi = jnp.asarray(cosine_bin)
        input_valid &= (jnp.isfinite(c_lo) & jnp.isfinite(c_hi)
                        & (c_lo >= -1) & (c_hi <= 1) & (c_hi >= c_lo))
    base=sm.Medium(.939565413,.938272081,11.1748631,.1056583745,.221,.025)
    # Model-input validation precedes every support/empty-domain shortcut.
    probe=projection.density(parameters,base,spec,8.,.3,.2,constants=constants,order=2)
    input_valid &= probe.value_status[0]!=Status.INVALID_INPUT
    threshold=opening.threshold(medium,residual_mass)
    below=threshold.valid&(e<=threshold.value)
    geometry_work=input_valid&threshold.valid&~below
    m=sm.Medium(*(jnp.where(geometry_work,a,b) for a,b in zip(medium,base)))
    se=jnp.where(geometry_work,e,8.);sr=jnp.where(geometry_work,mr,10.2540193)
    qrange=qgeometry.q2_bounds(m,sr,se)
    supported=threshold.valid&qrange.valid&~qrange.empty
    low = qrange.low if q2_lower is None else jnp.maximum(qrange.low, q2_lower)
    high = qrange.high if q2_upper is None else jnp.minimum(qrange.high, q2_upper)
    empty = geometry_work & (qrange.valid & qrange.empty | (supported & (high <= low)))
    work=geometry_work&supported&~empty
    qlow=jnp.where(work,low,.3);qhigh=jnp.where(work,high,.6)
    cuts=outer.outer_switches(m,sr,se,qlow,qhigh)
    extra=endpoint.endpoint_switches(m,sr,se,qlow,qhigh)
    all_cuts=jnp.concatenate((cuts.cuts,extra.cuts));active=jnp.concatenate((cuts.active,extra.active))
    coincident=jnp.any((all_cuts[:,None]==all_cuts[None,:])&active[:,None]&active[None,:]
                       &jnp.triu(jnp.ones((22,22),dtype=bool),1))
    extra_zero=_zero_transfer_cuts(m,sr,se,qlow,qhigh)
    lab_outer=_lab_outer_cuts(m,sr,se,energy_bin,cosine_bin)
    provider_cuts=jnp.asarray(spec.form_factors.transfer_cuts(parameters))
    edges=continuous_panels(qlow,qhigh,
        jnp.concatenate((all_cuts,extra_zero,lab_outer,provider_cuts)),jnp.empty(0))
    z,zw=gauss_legendre(q_order);v,vw=gauss_legendre(nu_order)
    def qpoint(q):
        bounds=phase.transfer_bounds(m,sr,se,q)
        # Native occupancy forces E_initial >= E_F - nu while p <= kF.
        # For nu<0 the allowed momentum interval has zero measure.
        nonnegative = jnp.maximum(bounds.low,0.)
        upper = jnp.maximum(nonnegative,bounds.high)
        joins=inner.inner_switches(m,q,nonnegative,upper,signed_transfer=True)
        vlo, vhi = nonnegative, upper
        if energy_bin is not None:
            vlo = jnp.clip(se-e_hi, nonnegative, upper)
            vhi = jnp.clip(se-e_lo, nonnegative, upper)
        lab_cuts = jnp.empty(0)
        if cosine_bin is not None:
            lab_cuts = _cosine_crossings(q, se, m.lepton_mass, c_lo, c_hi, vlo, vhi)
        vedges=continuous_panels(vlo,vhi,jnp.concatenate((joins.cuts,lab_cuts)),jnp.empty(0))
        def nu_panel(pair):
            lo,hi=pair
            def compute(_):
                nu=lo+(hi-lo)*v
                child=projection.density(parameters,m,spec,se,q,nu,constants=constants,order=momentum_order)
                return (jnp.sum((hi-lo)*vw*child.values[0]),
                        jnp.all(child.value_status[0]<=Status.PHYSICAL_ZERO),
                        jnp.any(child.value_status[0]==Status.INVALID_INPUT))
            active = hi > lo
            if cosine_bin is not None:
                cosine = _lab_cosine(q, se, m.lepton_mass, (lo+hi)/2)
                active &= (cosine >= c_lo) & (cosine <= c_hi)
            return jax.lax.cond(active,compute,lambda _:(jnp.asarray(0.),jnp.asarray(True),jnp.asarray(False)),None)
        values,good,bad=jax.lax.map(jax.checkpoint(nu_panel),jnp.stack((vedges[:-1],vedges[1:]),axis=1))
        active_geometry=(upper<=nonnegative)|joins.valid
        deriv_tie=bounds.tie|((upper>nonnegative)&joins.tie)
        return jnp.sum(values),bounds.valid&active_geometry&jnp.all(good),jnp.any(bad),deriv_tie
    def qpanel(pair):
        lo,hi=pair
        def compute(_):
            positive = lo > 0.
            safe_lo = jnp.where(positive,lo,1.)
            safe_hi = jnp.where(positive,hi,1.)
            span=jnp.log(safe_hi/safe_lo)
            log_q=safe_lo*jnp.exp(span*z)
            zmap=jnp.sin(jnp.pi*z/2)**2
            q=jnp.where(positive,log_q,lo+(hi-lo)*zmap)
            jacobian=(hi-lo)*jnp.pi/2*jnp.sin(jnp.pi*z)
            weights=jnp.where(positive,span*log_q,jacobian)*zw
            values,good,bad,tie=jax.lax.map(jax.checkpoint(qpoint),q)
            return jnp.sum(weights*values),jnp.all(good),jnp.any(bad),jnp.any(tie)
        return jax.lax.cond(hi>lo,compute,lambda _:(jnp.asarray(0.),jnp.asarray(True),jnp.asarray(False),jnp.asarray(False)),None)
    def compute(_):
        values,good,bad,tie=jax.lax.map(jax.checkpoint(qpanel),jnp.stack((edges[:-1],edges[1:]),axis=1))
        return jnp.sum(values),cuts.valid&extra.valid&jnp.all(good),jnp.any(bad),cuts.tie|extra.tie|coincident|jnp.any(tie)
    value,good,bad,tie=jax.lax.cond(work,compute,lambda _:(jnp.asarray(0.),jnp.asarray(True),jnp.asarray(False),jnp.asarray(False)),None)
    accepted=input_valid&~bad&threshold.valid&(below|empty|(supported&good&jnp.isfinite(value)&(value>=0)))
    status=jnp.where(~input_valid|bad,Status.INVALID_INPUT,jnp.where(~accepted,Status.UNQUALIFIED,
                    jnp.where(value==0,Status.PHYSICAL_ZERO,Status.OK)))
    # The opening selects a branch. Away from it the integration bounds
    # depend on the beam energy and medium, never on the threshold's slope.
    boundary=(e==threshold.value)|jnp.where(work,qrange.tie|tie,False)
    for edge in (q2_lower, q2_upper):
        if edge is not None:
            boundary |= geometry_work & supported & ((edge == qrange.low) | (edge == qrange.high))
    gradient=jnp.where(status>1,status,jnp.where(boundary,Status.UNDEFINED_DERIVATIVE,Status.UNQUALIFIED))
    return Prediction(jnp.atleast_1d(jnp.where(accepted,value,jnp.nan)),jnp.atleast_1d(status),jnp.atleast_1d(gradient),jnp.full((1,),jnp.nan))


def checked_integral(*args, coarse=(8, 12, 96), fine=(16, 24, 96),
                     rtol=3e-7, atol=0., **options):
    """Paired Q²/nu or finite-bin rule for the native96 density measure.

    Momentum order defaults to 96 in both comparisons because 96 defines the
    native published 2D density. A different order is a separate diagnostic.
    """
    from .nuclear_nieves_stationary_checked import _compare

    if len(coarse) != 3 or len(fine) != 3 or any(a > b for a, b in zip(coarse, fine)) or coarse == fine:
        raise ValueError('Provide three coarse/fine orders with at least one refinement')
    names = ('q_order', 'nu_order', 'momentum_order')
    a = integral(*args, **dict(zip(names, coarse)), **options)
    b = integral(*args, **dict(zip(names, fine)), **options)
    return _compare(a, b, rtol, atol).prediction
