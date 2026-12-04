"""Fixed-state nuclear RES multiplicity and native analytic Pauli factor.

Source: GENIE b230cbdd, ReinSehgalRESPXSec.cxx:298-365,
BSKLNBaseRESPXSec2014.cxx:675-736, MKSPPPXSec2020.cxx:1254-1300 and
NuclearUtils/FermiMomentumTable. Equations are independently expressed;
upstream physics implementation copyright belongs to the GENIE Collaboration.

This layer does not integrate a nuclear momentum/removal/radius distribution.
It multiplies an already supported, stationary on-shell elementary density.
MK's Pauli factor belongs only to its W,Q2,cos(pion) measure: its explicit
azimuthal density receives the species count alone. Regularity flags below
describe arithmetic/domain properties, not a native qualification certificate.
"""
from dataclasses import dataclass
from typing import NamedTuple
import jax.numpy as jnp
from .nuclear_general import Target, parameterized_fermi_momentum, table_fermi_momentum


@dataclass(frozen=True)
class NuclearSpec:
    family: str
    a: int
    z: int
    hit_pdg: int
    measure: str
    use_pauli: bool = True
    use_parametrization: bool = False
    assume_free: bool = False

    def __post_init__(self):
        if self.family not in ('RS', 'BSKLN', 'MK'):
            raise ValueError('Unknown RES Pauli family')
        expected = ('WQ2ctp', 'WQ2ctpphi') if self.family == 'MK' else ('WQ2',)
        if self.measure not in expected:
            raise ValueError('Unsupported native RES measure')
        if any(isinstance(v, bool) or not isinstance(v, int) for v in (self.a, self.z, self.hit_pdg)):
            raise ValueError('Target and species selectors must be integers')
        if self.a < 1 or not 0 <= self.z <= self.a or (self.a > 1 and self.z == 0):
            raise ValueError('Invalid target')
        if self.hit_pdg not in (2212, 2112) or self.count <= 0:
            raise ValueError('Requested nucleon species is absent')
        if any(not isinstance(v, bool) for v in (self.use_pauli, self.use_parametrization, self.assume_free)):
            raise ValueError('Nuclear switches must be static booleans')

    @property
    def count(self):
        return self.z if self.hit_pdg == 2212 else self.a-self.z

    @property
    def pauli_active(self):
        return (self.use_pauli and not self.assume_free and self.a != 1
                and (self.family != 'MK' or self.measure == 'WQ2ctp'))


class PauliResult(NamedTuple):
    value: object
    valid: object
    regular: object


def pauli_factor(w, q2, kf, *, family, nucleon_mass, pion_mass):
    """Native analytic factor with explicit positive kF and masses in GeV.

    q2 is physical spacelike Q². RS/BSKLN internally use q3² in this
    calculation; MK uses q2 itself. RS/BSKLN's negative pion radicand gives
    the native initialized factor one, because every native comparison is
    false. At a zero radicand the value may exist but its general derivative
    is unqualified. The singular q=0,2*kF=k overlap stays NaN.
    """
    if family not in ('RS', 'BSKLN', 'MK'):
        raise ValueError('Unknown RES Pauli family')
    w, q2, kf, mass, pion = (jnp.asarray(x, dtype=jnp.float64)
                            for x in (w, q2, kf, nucleon_mass, pion_mass))
    inputs_valid = (jnp.isfinite(w) & jnp.isfinite(q2) & jnp.isfinite(kf)
                    & jnp.isfinite(mass) & jnp.isfinite(pion)
                    & (w > 0) & (q2 >= 0) & (kf > 0) & (mass > 0) & (pion > 0))
    sw, sm, sf = (jnp.where(x > 0, x, 1.) for x in (w, mass, kf))
    transfer = q2 if family == 'MK' else q2 + ((w*w-mass*mass+q2)/(2*sm))**2
    k0 = (w*w-mass*mass-transfer)/(2*sw)
    krad = k0*k0+transfer
    k = jnp.where(krad > 0, jnp.sqrt(jnp.where(krad > 0, krad, 1.)), 0.)
    q0 = (w*w-mass*mass+pion*pion)/(2*sw)
    qrad = q0*q0-pion*pion
    q = jnp.where(qrad > 0, jnp.sqrt(jnp.where(qrad > 0, qrad, 1.)), 0.)
    # Safe inactive divisions avoid poisoning AD from an unselected polynomial.
    # Selected zero denominators are restored explicitly below.
    sk, sq = jnp.where(k > 0, k, 1.), jnp.where(q > 0, q, 1.)
    central = ((3*k*k+q*q)/(2*sf)
               -(5*k**4+q**4+10*k*k*q*q)/(40*sf**3))/(2*sk)
    overlap = ((q+k)**2-4*sf*sf/5-(k-q)**3/(2*sf)
               +(k-q)**5/(40*sf**3))/(4*sq*sk)
    compare = (qrad >= 0) if family != 'MK' else jnp.ones_like(qrad, dtype=bool)
    central_selected = compare & (2*kf >= k+q)
    overlap_selected = compare & (2*kf >= k-q) & (2*kf <= k+q)
    value = jnp.where(central_selected, central, 1.)
    value = jnp.where(overlap_selected, overlap, value)
    singular = ((central_selected & (k == 0))
                | (overlap_selected & ((q == 0) | (k == 0))))
    valid = inputs_valid & ~singular & jnp.isfinite(value)
    regular = valid & (qrad != 0) & (krad > 0)
    return PauliResult(jnp.where(valid, value, jnp.nan), valid, regular)


def fermi_momentum(spec, table=None):
    """Resolve a live selected table cell or the native fixed parametrization.

    ``table`` is an explicitly exported named table, a mapping from nuclear
    PDG to (proton, neutron) kF. Its selected cell remains a JAX input. This
    function never invents a missing native-table fallback. The returned key
    is None for the parametrized branch; table identity belongs to the caller.
    """
    if not spec.pauli_active:
        return None, None
    target = Target(spec.a, spec.z, neutron=spec.hit_pdg == 2112)
    if spec.a >= 6 and spec.use_parametrization:
        return parameterized_fermi_momentum(target), None
    if table is None:
        raise ValueError('Active RES Pauli requires the explicitly resolved Fermi table')
    return table_fermi_momentum(table, target)


def multiplier(w, q2, *, spec, nucleon_mass, pion_mass, table=None):
    """Species multiplier for an already supported elementary density.

    The assume-free selector bypasses both species multiplicity and Pauli,
    exactly as native. Inactive table data is not accessed. Inputs of the
    active factor must satisfy its finite positive-mass/kF contract.
    """
    if not isinstance(spec, NuclearSpec):
        raise TypeError('Expected static NuclearSpec')
    count = 1 if spec.assume_free else spec.count
    if not spec.pauli_active:
        return PauliResult(jnp.asarray(float(count)), jnp.asarray(True), jnp.asarray(True))
    kf, _ = fermi_momentum(spec, table)
    result = pauli_factor(w, q2, kf, family=spec.family,
                          nucleon_mass=nucleon_mass, pion_mass=pion_mass)
    return PauliResult(count*result.value, result.valid, result.regular)
