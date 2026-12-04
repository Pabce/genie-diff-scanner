"""Independent polynomial checks of the full-DIS outer charm intersections."""
import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from numpy.polynomial import Polynomial as P
from genie_diff_scanner.core import Current
from genie_diff_scanner.models import dis_native_total_integrals as di


def fixture():
    path=Path(__file__).resolve().parents[1]/'audit/full-port-execution-2026-10-31/dis-general/full-CC-xml-pilot-v1/summary.json'
    return json.loads(path.read_text())['parameters']


def polynomial_roots(parameters):
    """Independent elimination of the BY square root at the angular boundary."""
    e=10.;m=.938272081;ml=.1056583745;s=m*m+2*m*e;a=m*e/s
    p=parameters['structure'];delta=max((m+1.870)**2-m*m,p['Charm-Mass']**2)
    q=P([0.,1.]);k=P([p['BY-B']*delta,p['BY-B']+delta-p['BY-A'],1.])
    constant=s+ml*ml-m*m-ml*ml/(2*a)
    angular=P([constant*ml*ml-2*s*ml*ml*a,constant+(1-1/(2*a))*ml*ml,1-1/(2*a)])
    polynomial=k*k*(q+ml*ml)-k*q*angular-m*m*q**3*(q+ml*ml)
    roots=polynomial.roots()
    # Negative roots and algebraic roots from squaring are excluded explicitly.
    out=[]
    for root in roots:
        if abs(root.imag)>1e-8 or not .0001720914629673<float(root.real)<17.641256263554:continue
        z=float(root.real);kk=z+p['BY-B']+delta-p['BY-A']+p['BY-B']*delta/z
        if kk>0:out.append(z)
    return np.array(sorted(out))


def test_outer_support_roots_match_independent_polynomial():
    p=fixture()
    for key in ('BY-A','BY-B','Charm-Mass'):
        for factor in (.9998,1.,1.0002):
            par={c:dict(v) for c,v in p.items()};par['structure'][key]*=factor
            values=np.asarray(di.threshold_splits(par,10.,mass=.938272081,lepton_mass=.1056583745,current=Current.CC))
            # First two entries belong to the distinct Aivazis W threshold.
            roots=np.unique(values[2:]);roots=roots[roots>.000172091462968]
            np.testing.assert_allclose(roots,polynomial_roots(par),rtol=2e-12,atol=2e-14)


def test_implicit_root_derivatives_match_two_finite_difference_steps():
    p=fixture()
    def roots(v):
        par={c:dict(z) for c,z in p.items()};par['structure']['BY-A']=v[0];par['structure']['BY-B']=v[1]
        result=di.threshold_splits(par,10.,mass=.938272081,lepton_mass=.1056583745,current=Current.CC)
        return jnp.sort(result[2:])[-2:]
    v=jnp.array([p['structure']['BY-A'],p['structure']['BY-B']]);jac=np.asarray(jax.jit(jax.jacfwd(roots))(v))
    assert np.isfinite(jac).all()
    for step in (2e-5,5e-6):
        for col in range(2):
            dv=np.zeros(2);dv[col]=step
            fd=(np.asarray(roots(v+dv))-np.asarray(roots(v-dv)))/(2*step)
            np.testing.assert_allclose(jac[:,col],fd,rtol=2e-8,atol=2e-9)


def test_below_threshold_splits_and_derivatives_are_finite():
    p=fixture()
    fn=lambda energy:di.threshold_splits(p,energy,mass=.938272081,lepton_mass=.1056583745,current=Current.CC)
    values,derivative=jax.jit(lambda e:jax.jvp(fn,(e,),(jnp.array(1.),)))(jnp.array(.1))
    np.testing.assert_array_equal(values,np.ones(len(values)))
    np.testing.assert_array_equal(derivative,np.zeros(len(values)))
