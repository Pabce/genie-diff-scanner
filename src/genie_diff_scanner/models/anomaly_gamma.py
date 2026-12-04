"""H3 anomaly-mediated neutrino gamma production: native total-only contract.

The GENIE model by Costas Andreopoulos supplies a power-law total and a
constant-one differential placeholder. No differential spectrum is invented.
"""
import jax.numpy as jnp
from genie_diff_scanner.core.contracts import Target


def total(parameters, energy, *, target: Target, hit_pdg, probe_pdg,
          assume_free_nucleon=False, mean_nucleon_mass=(.938272081+.939565413)/2,
          cm2_in_gev_minus2=None, allow_other_probes=False):
    """GeV^-2 per requested hit-species contribution, or per free nucleon.

    ``energy`` is the incident energy in the struck-nucleon rest frame, matching
    native ProbeE(kRfHitNucRest). It equals laboratory energy only for a
    stationary struck nucleon; this function does not supply a nuclear boost.
    Both species contributions must be summed for a complete nuclear target.
    Native behavior is species multiplicity with no momentum/binding fold.
    The cm² unit conversion is explicit because it comes from the pinned native
    numerical constants; callers must supply the exported value.
    """
    if set(parameters)!={'AMNuGamma-Gw'}:raise ValueError('H3 has exactly one active XML control: AMNuGamma-Gw')
    if type(probe_pdg) is not int or probe_pdg==0 or (
          not allow_other_probes and probe_pdg not in (12,-12,14,-14,16,-16)):
        raise ValueError('Explicit admitted native probe identity required')
    if hit_pdg not in (2212,2112) or target.kind=='electron':raise ValueError('Nucleon hit required')
    if not isinstance(assume_free_nucleon,bool):raise ValueError('Free-nucleon selection is discrete')
    if cm2_in_gev_minus2 is None:raise ValueError('Explicit pinned cm2_in_gev_minus2 conversion required')
    e=jnp.asarray(energy,dtype=jnp.float64);gw=jnp.asarray(parameters['AMNuGamma-Gw'],dtype=jnp.float64)
    count=1 if assume_free_nucleon else (target.Z if hit_pdg==2212 else target.A-target.Z)
    valid=(jnp.isfinite(e)&(e>=0)&jnp.isfinite(gw)&jnp.isfinite(mean_nucleon_mass)
           &(mean_nucleon_mass>0)&jnp.isfinite(cm2_in_gev_minus2)&(cm2_in_gev_minus2>0))
    support=valid&(e<=mean_nucleon_mass/2)
    # Native returns before the power law above its cutoff. Mask before powers
    # so an unsupported huge finite energy cannot contaminate zero derivatives.
    safe_e=jnp.where(support,e,0.)
    safe_gw=jnp.where(support,gw,0.)
    value=2.2e-41*cm2_in_gev_minus2*safe_e**6*(.1*safe_gw)**4*count
    return jnp.where(valid,value,jnp.nan)
