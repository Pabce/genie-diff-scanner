"""Independent kinematic identities for the DFR support-crossing cuts."""
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from decimal import Decimal, localcontext
from genie_diff_scanner.models import diffractive_rein_split_integrals as m


def physical_polynomials(q,nu,t,e,mass,ml,mpi):
    f=(1+2*nu/mass-q/mass**2)*t**2+2*(mpi**2-q-2*nu**2+nu*(mpi**2+q)/mass)*t+(mpi**2+q)**2
    g=(q+ml**2-2*e*(e-nu))**2-4*e**2*((e-nu)**2-ml**2)
    return f,g


def test_linear_boundary_polynomials_retain_native_t_and_lepton_ellipse():
    e,mass,ml,mpi=5.,.938272081,1.77686,.13957018
    for a,b in ((0.,.0001),(2*mass*1e-6,0.),(2*mass,-.3),(2*mass*(1-1e-6),0.)):
        for nu,t in ((.4,.2),(.7,.35),(2.,.3)):
            q=a*nu+b;f,g=physical_polynomials(q,nu,t,e,mass,ml,mpi)
            fp=np.polynomial.polynomial.polyval(nu,np.asarray(m._t_polynomial(a,b,t,mass,mpi)))
            gp=np.polynomial.polynomial.polyval(nu,np.asarray(m._lepton_polynomial(a,b,e,ml)))
            np.testing.assert_allclose(fp,f,rtol=2e-13,atol=1e-13)
            np.testing.assert_allclose(gp,g,rtol=2e-13,atol=5e-13)


def test_resultant_eliminates_q_without_recovering_it_in_the_solver():
    e,mass,ml,mpi=5.,.938272081,1.77686,.13957018
    for t,nu in ((.27,.5),(.31,.6),(.35,1.)):
        a=-t*t/mass**2-2*t+2*mpi**2-2*ml**2+4*e**2+(2*t/mass-4*e)*nu
        b=t*t+2*t*mpi**2+mpi**4-ml**4+(2*t*t/mass+2*t*mpi**2/mass-4*e*ml**2)*nu-4*t*nu**2
        q=-b/a;f,g=physical_polynomials(q,nu,t,e,mass,ml,mpi)
        np.testing.assert_allclose(f,g,rtol=2e-12,atol=2e-12)
        poly=np.polynomial.polynomial.polyval(nu,np.asarray(m._resultant(t,e,mass,ml,mpi)))
        # The direct lepton ellipse subtracts O(10^3) terms here. Evaluate
        # the algebraically independent RHS at high precision, so the
        # identity test does not mistake its own cancellation for a defect.
        with localcontext() as ctx:
            ctx.prec=60
            ed,md,ld,pd,td,nd=map(lambda x:Decimal(str(x)),(e,mass,ml,mpi,t,nu))
            ad=-td*td/md**2-2*td+2*pd**2-2*ld**2+4*ed**2+(2*td/md-4*ed)*nd
            bd=td**2+2*td*pd**2+pd**4-ld**4+(2*td**2/md+2*td*pd**2/md-4*ed*ld**2)*nd-4*td*nd**2
            qd=-bd/ad
            gd=(qd+ld**2-2*ed*(ed-nd))**2-4*ed**2*((ed-nd)**2-ld**2)
            expected=float(ad*ad*gd)
        np.testing.assert_allclose(poly,expected,rtol=2e-12,atol=2e-9)


def test_minimum_recoil_cut_obeys_forward_two_body_energy_momentum():
    e,mass,cluster=5.,.938272081,1.77686+.13957018
    t=float(jax.jit(m.minimum_recoil_t)(e,mass,cluster))
    recoil_energy=mass+t/(2*mass);cluster_energy=e+mass-recoil_energy
    recoil_p=np.sqrt(recoil_energy**2-mass**2);cluster_p=np.sqrt(cluster_energy**2-cluster**2)
    np.testing.assert_allclose(recoil_p+cluster_p,e,rtol=3e-15)
    assert .26<t<.28

from genie_diff_scanner.core.contracts import Status
from test_diffractive_rein import fixture


def test_missing_asset_is_distinct_from_zero(fixture):
    p,o=fixture
    result=m.integral(p,5.,**(o|{'table':None}))
    assert result.value_status==Status.MISSING_ASSET and np.isnan(result.value)


def test_split_profile_preserves_invalid_zero_and_unrepresented_states(fixture):
    p,o=fixture
    fn=jax.jit(lambda pp,e:m.integral(pp,e,t_order=3,p_order=3,**o))
    zero=fn(p,0.)
    assert zero.value==0 and zero.value_status==Status.PHYSICAL_ZERO
    invalid=fn(p|{'DFR-Ma':jnp.nan},0.)
    assert np.isnan(invalid.value) and invalid.value_status==Status.INVALID_INPUT
    unrepresented=fn(p|{'phase::DFR-t-max':jnp.asarray(1.)},3.)
    assert np.isnan(unrepresented.value) and unrepresented.value_status==Status.UNQUALIFIED
    ordinary=fn(p,3.)
    assert ordinary.value>0 and ordinary.gradient_status==Status.UNQUALIFIED
    assert all(float(x)==0 for x in jax.jit(jax.grad(lambda pp:fn(pp,0.).value))(p).values())
