"""Auxiliary W/PDF crossings for a constant effective PDF lookup Q².

These numerical cuts retain live BY and PDF-floor dependence. They do not
certify a rule's convergence, or handle the varying-lookup-Q case. The latter
keeps the general quadrature and requires its own refinement.
"""
import jax
import jax.numpy as jnp
from genie_diff_scanner.assets.grv98 import diagonal_crossings, effective_q2
from . import dis_integrals, dis_structure


@jax.custom_jvp
def by_roots(a,b,mass,w,k):
    """Both admissible positive Q² roots of xi_BY(W,Q²)=k; -1 if absent.

    The k=1 polynomial is linear. The unsquared equation removes extraneous
    roots. Ordinary root derivatives use the implicit equation, including at
    that linear branch; a multiple root has an undefined ordinary derivative.
    """
    mp2=dis_structure.Constants().proton_mass**2
    d=w*w-mass*mass;safe_k=jnp.where(k>0,k,1.)
    s=2/safe_k-1;t=2*b/safe_k-d-2*a
    aa=s*s-1;bb=2*s*t-2*d-4*mp2;cc=t*t-d*d
    disc=bb*bb-4*aa*cc;rad=jnp.sqrt(jnp.maximum(disc,0.))
    large=-.5*(bb+jnp.where(bb>=0,rad,-rad))
    r1=large/jnp.where(aa!=0,aa,1.)
    r2=cc/jnp.where(large!=0,large,1.)
    linear=-cc/jnp.where(bb!=0,bb,1.)
    first=jnp.where(aa==0,linear,jnp.minimum(r1,r2))
    second=jnp.where(aa==0,-1.,jnp.maximum(r1,r2))
    q=jnp.stack((first,second))
    polynomial_ok=jnp.stack((jnp.where(aa==0,bb!=0,disc>=0),(aa!=0)&(disc>=0)))
    safe_q=jnp.where(q>0,q,1.)
    root=jnp.sqrt((d+safe_q)**2+4*mp2*safe_q)
    rhs=s*safe_q+t
    residual=2*(safe_q+b)-k*(d+safe_q+root+2*a)
    scale=jnp.abs(2*(safe_q+b))+jnp.abs(k*(d+safe_q+root+2*a))
    roundoff=128*jnp.finfo(q.dtype).eps*jnp.maximum(scale,1.)
    x=safe_q/jnp.where(d+safe_q!=0,d+safe_q,1.)
    good=polynomial_ok&(k>0)&(q>0)&(rhs>0)&(d+safe_q>0)&(x>0)&(x<=1)&(jnp.abs(residual)<=roundoff)
    return jnp.where(good,q,-1.)


@by_roots.defjvp
def _by_roots_jvp(primals,tangents):
    a,b,mass,w,k=primals;da,db,dm,dw,dk=tangents
    roots=by_roots(a,b,mass,w,k);valid=roots>0
    q=jnp.where(valid,roots,1.);d=w*w-mass*mass;dd=2*w*dw-2*mass*dm
    mp2=dis_structure.Constants().proton_mass**2
    root=jnp.sqrt((d+q)**2+4*mp2*q)
    fq=2-k*(1+(d+q+2*mp2)/root)
    fp=2*db-dk*(d+q+root+2*a)-k*((1+(d+q)/root)*dd+2*da)
    tangent=-fp/jnp.where(fq!=0,fq,1.)
    tangent=jnp.where(fq!=0,tangent,jnp.nan)
    return roots,jnp.where(valid,tangent,0.)


def qpm_roots(mass,w,k):
    """Fixed Bjorken-x/W intersection; no finite k=1 crossing for W>mass."""
    den=1-k;q=k*(w*w-mass*mass)/jnp.where(den!=0,den,1.)
    return jnp.where((k>0)&(k<1)&(q>0),q,-1.)


def frozen_q_splits(grid,p,mass,w_bounds,q2_bounds,*,model='BY',pdf_model='BYPDF'):
    """Live, strictly interior auxiliary cuts, or lower-endpoint duplicates.

    Only an explicit Q² bin with constant effective lookup Q receives cuts.
    Exact endpoint ties follow the physical endpoint, avoiding half tangents.
    """
    if q2_bounds is None:return jnp.empty((0,))
    qlo,qhi=q2_bounds;sp=p['structure']
    lookup=dis_integrals.effective_pdf_q(p['pdf'],jnp.asarray([qlo,qhi]),pdf_model,sp['PDF-Q2min'])
    # Before the native clamp this lookup is monotone. The native rule has a
    # small downward jump just above .8: q<=.8 maps to .80001. Equal transformed
    # endpoints therefore do not prove constancy, e.g. [.75,.80001].
    frozen=(lookup[0]==lookup[1])|(lookup[1]<=.8)|(lookup[0]>=grid.q2[-1])
    lookup=effective_q2(grid,lookup)
    knots=jnp.concatenate((grid.x,diagonal_crossings(grid,lookup[0])))
    w=jnp.asarray(w_bounds)[:,None];k=knots[None,:]
    if model=='BY':roots=by_roots(sp['BY-A'],sp['BY-B'],mass,w,k).ravel()
    elif model=='QPM':roots=qpm_roots(mass,w,k).ravel()
    else:raise ValueError('QPM/BY scaling required')
    return jnp.where(frozen&(roots>qlo)&(roots<qhi),roots,qlo)
