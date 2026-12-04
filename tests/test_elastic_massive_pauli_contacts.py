"""Require on-shell outgoing leptons at the massive nuclear recoil boundaries."""
import math

import jax
import numpy as np
import pytest

from genie_diff_scanner.models.elastic_polynomial_binding_contacts import massive_radical_total_pauli_joins


@pytest.mark.parametrize(('offset','radical_mass'), [(11.1748631,10.2540193),(1.8756129-.025,.938272081)])
@pytest.mark.parametrize('beam',[.106,.25])
def test_bound_muon_radical_contacts_have_a_physical_outgoing_orbit(beam,offset,radical_mass):
    lepton=.1056583745
    nucleon=.939565413
    kf=.268883544241125
    floor=.02
    cap=.6
    with jax.enable_x64():
        roots,_=massive_radical_total_pauli_joins(beam,lepton,nucleon,kf,floor,cap,offset,radical_mass,-1.)
        roots=np.asarray(roots)
    positive=roots[roots>0.]
    if beam==.106:
        # The maximum outgoing energy occurs at zero hit momentum.
        assert beam+offset-radical_mass-math.hypot(nucleon,kf)<lepton
        assert positive.size==0
        return
    assert positive.size>0
    incoming=math.sqrt((beam-lepton)*(beam+lepton))
    for p in positive:
        diff=offset-math.hypot(radical_mass,p)-math.hypot(nucleon,kf)
        outgoing=beam+diff
        assert outgoing>=lepton-2e-14
        k=math.sqrt(max(0.,(outgoing-lepton)*(outgoing+lepton)))
        transfer=math.hypot(diff,math.sqrt(floor))
        surfaces=[abs(outgoing-lepton)]
        for sign in (-1,1):
            recoil=abs(p+sign*kf)
            tangent=abs(incoming+sign*k)
            surfaces.extend([abs(transfer-recoil),abs(transfer-tangent)])
            surfaces.extend(abs(recoil-abs(incoming+s*k)) for s in (-1,1))
        assert min(surfaces)<2e-11
