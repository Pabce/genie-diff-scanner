import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.models import dis_projection as p

@pytest.mark.parametrize('mi,ml',[(0.,0.),(0.,.105658),(0.,1.77686),(.000511,.000511),(.105658,.105658),(1.77686,1.77686)])
def test_inverse_and_jacobian_with_massive_incident_probe(mi,ml):
    kw=dict(mass=.86,lepton_mass=ml,incident_mass=mi)
    e=20.;xy=jnp.array([.31,.42]);ep,c=p.from_xy(e,*xy,**kw)
    x,y,j=p.to_xy(e,ep,c,**kw)
    np.testing.assert_allclose([x,y],xy,rtol=2e-13,atol=2e-13)
    # The inverse map determinant checks both derivatives, including momentum
    # factors of the incoming massive charged-lepton branches.
    inverse=lambda xy:jnp.stack(p.from_xy(e,*xy,**kw))
    mat=np.asarray(jax.jacrev(inverse)(xy))
    np.testing.assert_allclose(abs(np.linalg.det(mat))*j,1.,rtol=2e-13)
    step=1e-5
    fd=np.column_stack([(np.asarray(inverse(xy+step*jnp.eye(2)[k]))-np.asarray(inverse(xy-step*jnp.eye(2)[k])))/(2*step) for k in range(2)])
    np.testing.assert_allclose(mat,fd,rtol=2e-8,atol=2e-9)
    tangent=jnp.array([.3,-.2]);cotangent=jnp.array([.7,.4])
    _,jvp=jax.jvp(inverse,(xy,),(tangent,));_,vjp=jax.vjp(inverse,xy)
    np.testing.assert_allclose(jvp,mat@tangent,rtol=1e-13,atol=1e-13)
    np.testing.assert_allclose(vjp(cotangent)[0],cotangent@mat,rtol=1e-13,atol=1e-13)


def test_noninvertible_and_malformed_geometry_is_not_zero():
    opts=dict(mass=.938,lepton_mass=.1,incident_mass=0.)
    for ep,c in [(10.,.5),(.1,.5),(5.,1.1),(float('nan'),.5)]:
        assert all(np.isnan(v) for v in p.to_xy(10.,ep,c,**opts))
    assert all(np.isnan(v) for v in p.to_xy(10.,5.,.5,**{**opts,'mass':-1.}))


def test_xy_measure_of_outgoing_rectangle():
    # Independent area from x(Eprime,c) at the two constant-cosine edges,
    # integrated in y. This tests the angular/energy measure and its units.
    from scipy.integrate import quad
    e=10.;m=.9;ml=.105658;mi=.105658;lo,hi=3.,7.;cl,ch=.91,.97
    u,w=np.polynomial.legendre.leggauss(16)
    ep=(lo+hi)/2+(hi-lo)/2*u;cc=(cl+ch)/2+(ch-cl)/2*u
    f=jax.vmap(jax.vmap(lambda ep,c:p.to_xy(e,ep,c,mass=m,lepton_mass=ml,incident_mass=mi)[2],in_axes=(None,0)),in_axes=(0,None))
    area=np.einsum('i,ij,j',w,np.asarray(f(ep,cc)),w)*(hi-lo)*(ch-cl)/4
    def width(y):
        ep=e*(1-y);mom=np.sqrt(ep*ep-ml*ml);pin=np.sqrt(e*e-mi*mi)
        return pin*mom*(ch-cl)/(m*e*y)
    expected=quad(width,1-hi/e,1-lo/e,epsabs=1e-13,epsrel=1e-13)[0]
    np.testing.assert_allclose(area,expected,rtol=2e-12)
