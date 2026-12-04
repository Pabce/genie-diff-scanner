"""Electron tensor rectangular bins with explicit shifted support boundaries.

Split both tensor axes at native knots. At each outer energy node, resolve
angular support/Q2 endpoints analytically, then transform Gauss nodes within
allowed intervals. Derivatives include endpoints; no fixed-node cut mask.
"""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from genie_diff_scanner.models.tensor_em import parameters_valid, Prediction, OK, NONSMOOTH, INVALID, NONCONVERGED


class Bin(NamedTuple):
    eprime_min: float
    eprime_max: float
    cosine_min: float
    cosine_max: float


class CheckedBin(NamedTuple):
    prediction: Prediction
    jacobian: object
    value_error: jax.Array
    gradient_error: object


def _positive_sqrt(x):
    # Invalid geometric intersections are masked, never sqrt'd at a cusp.
    return jnp.sqrt(jnp.where(x>0,x,1.))


def _outer_crossings(t,p,energy,bin,lo):
    """Analytic Eprime roots where inner interval branches change.

    Include each finite-mass tensor knot crossing either angular edge, guard
    support crossings, and tensor-knot/Q2-cut intersections. Spurious roots of
    squared equations only add harmless interval subdivisions.
    """
    mass=p.electron_mass;ki=jnp.sqrt(energy**2-mass**2)
    cos=jnp.array([bin.cosine_min,bin.cosine_max])
    def angular(momentum,radii):
        disc=radii[:,None]**2-momentum**2*(1-cos**2)
        kf=momentum*cos[None,:,None]+jnp.array([-1.,1.])*_positive_sqrt(disc)[:,:,None]
        roots=jnp.sqrt(kf**2+mass**2)
        return jnp.where((disc[:,:,None]>0)&(kf>0),roots,lo).ravel()
    # At a tensor knot R, imposing the guard Q2 cut gives this square.
    disc=t.q3**2+(1-ki/energy)*mass**2-p.q2_min*ki/energy
    tensor_cut=ki+jnp.array([-1.,1.])*_positive_sqrt(disc)[:,None]
    tensor_cut=jnp.where(disc[:,None]>0,tensor_cut,lo).ravel()
    # Q2 boundary crossing an angular edge (massless-incident guard convention).
    k=(p.q2_min+mass**2)/(2*energy);a=1-cos**2;disc=k*k-a*mass**2
    denom=jnp.where(a>0,a,1.)
    cut_roots=(k+jnp.array([-1.,1.])*jnp.abs(cos[:,None])*_positive_sqrt(disc)[:,None])/denom[:,None]
    cut_roots=jnp.where((a[:,None]>0)&(disc[:,None]>0),cut_roots,(k*k+mass**2)/(2*k))
    guard_r=jnp.array([t.q3[0],t.q3[-1]])
    disc=guard_r**2-p.q2_min
    guard_cut=energy+jnp.array([-1.,1.])*_positive_sqrt(disc)[:,None]
    guard_cut=jnp.where(disc[:,None]>0,guard_cut,lo).ravel()
    return jnp.concatenate((angular(ki,t.q3),angular(energy,guard_r),tensor_cut,cut_roots.ravel(),guard_cut))


def make_bin_functions(density, table, energy_shift, channels):
    """Bind model-specific density/shift and static channel count outside JIT."""
    def integrate_bin(model,p,energy,bin: Bin,rule):
        """Return species integrals in nb; divide by bin area for mean density.

        rule fixes the Gauss order PER tensor-cell interval, not for the whole bin.
        This primitive has no error estimate: use checked_bin before acceptance.
        """
        t=table(model);shift=energy_shift(p)
        valid=(parameters_valid(p) & jnp.isfinite(energy) & jnp.all(jnp.isfinite(jnp.asarray(bin))) &
               (bin.eprime_min>p.electron_mass) & (bin.eprime_max<=energy) &
               (bin.eprime_max>bin.eprime_min) & (bin.cosine_min>=-1) &
               (bin.cosine_max<=1) & (bin.cosine_max>bin.cosine_min))
        def integrate():
            lo=jnp.maximum(bin.eprime_min,energy-shift-t.q0[-1]);hi=jnp.maximum(lo,jnp.minimum(bin.eprime_max,energy-shift-t.q0[0]))
            crossings=_outer_crossings(t,p,energy,bin,lo)
            edges=jnp.sort(jnp.concatenate((jnp.array([lo,hi]),jnp.clip(energy-shift-t.q0,lo,hi),jnp.clip(crossings,lo,hi))))
            ki=jnp.sqrt(energy**2-p.electron_mass**2)
            def at_energy(ep):
                kf=jnp.sqrt(ep**2-p.electron_mass**2);q0=energy-ep
                # Bounds use GENIE's massless-incident outer guard, while knot
                # crossings use its finite-mass tensor-contraction momentum.
                guard_cos=lambda qsq:(energy**2+kf**2-qsq)/(2*energy*kf)
                cl=jnp.maximum(bin.cosine_min,guard_cos(t.q3[-1]**2))
                ch=jnp.minimum(bin.cosine_max,jnp.minimum(guard_cos(t.q3[0]**2),guard_cos(q0*q0+p.q2_min)))
                ch=jnp.maximum(cl,ch)
                knot_cos=(ki**2+kf**2-t.q3**2)/(2*ki*kf)
                ce=jnp.sort(jnp.concatenate((jnp.array([cl,ch]),jnp.clip(knot_cos,cl,ch))))
                widths=jnp.diff(ce);cs=ce[:-1,None]+widths[:,None]*rule.nodes
                # Empty cells use a safe interior cosine; zero weights discard them.
                cs=jnp.where(widths[:,None]>0,cs,0.)
                vals=jax.vmap(lambda c:density(model,p,energy,ep,c).species)(cs.ravel()).reshape(cs.shape+(channels,))
                return jnp.einsum('i,j,ijk->k',widths,rule.weights,vals)
            def cell(pair):
                a,b=pair;w=b-a
                return jax.lax.cond(w>0,lambda:w*jnp.einsum('i,ij->j',rule.weights,jax.vmap(at_energy)(a+w*rule.nodes)),lambda:jnp.zeros(channels,dtype=jnp.float64))
            values=jnp.sum(jax.lax.map(cell,(edges[:-1],edges[1:])),axis=0)
            # Conservative topology diagnostics at observable/support corners.
            ep=jnp.array([bin.eprime_min,bin.eprime_max]);kf=jnp.sqrt(ep**2-p.electron_mass**2)
            cs=jnp.array([bin.cosine_min,bin.cosine_max])
            gs=energy**2+kf[:,None]**2-2*energy*kf[:,None]*cs
            q0=energy-ep
            near=lambda a,b:jnp.abs(a-b)<=16*jnp.finfo(jnp.float64).eps*jnp.maximum(1.,jnp.maximum(jnp.abs(a),jnp.abs(b)))
            topology=(jnp.any(near((q0-shift)[:,None],jnp.array([t.q0[0],t.q0[-1]]))) |
                      jnp.any(near(gs-q0[:,None]**2,p.q2_min)) |
                      jnp.any(near(gs[:,:,None],jnp.array([t.q3[0]**2,t.q3[-1]**2]))))
            return Prediction(values,jnp.where(topology,NONSMOOTH,OK))
        return jax.lax.cond(valid,integrate,lambda:Prediction(jnp.full(channels,jnp.nan),jnp.asarray(INVALID)))


    def bin_value_and_jacobian(model,p,energy,bin,rule):
        p=jax.tree.map(lambda x:jnp.asarray(x,dtype=jnp.float64),p)
        result=integrate_bin(model,p,energy,bin,rule)
        jac=jax.jacfwd(lambda pars:integrate_bin(model,pars,energy,bin,rule).species)(p)
        return result,jax.tree.map(lambda x:jnp.where(result.status==OK,x,jnp.nan),jac)


    def checked_bin(model,p,energy,bin,coarse_rule,fine_rule,*,rtol=2e-5,atol=1e-5,grad_rtol=1e-4,grad_atol=1e-4):
        """Host-side refinement gate for BOTH values and exposed parameter Jacobian.

        Two orders give a diagnostic, not a rigorous bound. Endpoint topology and
        derivative stability should also be checked by perturbation for a new domain.
        """
        a,ja=bin_value_and_jacobian(model,p,energy,bin,coarse_rule)
        b,jb=bin_value_and_jacobian(model,p,energy,bin,fine_rule)
        error=jnp.abs(a.species-b.species)
        ge=jax.tree.map(lambda x,y:jnp.abs(x-y),ja,jb)
        passed=jnp.all(error<=atol+rtol*jnp.abs(b.species))
        for e,g in zip(ge,jb):passed &= jnp.all(e<=grad_atol+grad_rtol*jnp.abs(g))
        status=jnp.where((a.status!=OK)|(b.status!=OK),jnp.maximum(a.status,b.status),jnp.where(passed,OK,NONCONVERGED))
        jb=jax.tree.map(lambda g:jnp.where(status==OK,g,jnp.nan),jb)
        return CheckedBin(Prediction(b.species,status),jb,error,ge)
    return integrate_bin, bin_value_and_jacobian, checked_bin
