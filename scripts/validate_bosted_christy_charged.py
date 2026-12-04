#!/usr/bin/env python3
"""Native-only prerequisite for extending the Bosted charged-lepton selector.

This does not change or qualify the currently electron-only production entry
points. It observes mass-independent WQ² values and the massive native map.
"""
import argparse
import json
import math
from pathlib import Path
from genie_diff_scanner.inventory.native import atomic_json
from direct_native_campaign import DirectCampaign, sha, digest
from res_mk_validation_lock import heavy

ROOT = Path(__file__).resolve().parents[1]
GENIE = Path('/Users/pbarham/opt/genie-dev')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    paths = [GENIE/'src/Physics/Resonance/XSection/BostedChristyEMPXSec.cxx',
             GENIE/'src/Framework/Utils/KineUtils.cxx',
             ROOT/'reference/bosted_christy_charged.cxx',
             ROOT/'out/reference/bosted-christy-charged-lepton-build-command.json']
    native = DirectCampaign(out, ROOT/'out/reference/bosted_christy_charged', paths,
                            genie=GENIE, timeout=120,
                            native_profile='BostedChristy_Fit_native_only_all_charged_leptons_stationary_WQ2_Tlctl')
    source = {'scripts/validate_bosted_christy_charged.py': sha(Path(__file__))}
    targets = [(1, 0, 2112), (1, 1, 2212)] + [(a, z, hit)
        for a, z in ((2, 1), (12, 6), (40, 18)) for hit in (2112, 2212)]
    rows = [[a, z, hit, probe, 10., w, q, 1] for a, z, hit in targets
            for probe in (11, -11, 13, -13, 15, -15)
            for w, q in ((1.08, .1), (1.13, .3), (1.3, .7), (1.7, 2.))]
    gate = 2e-13
    signature = digest(dict(native=native.identity_hash, source=source, rows=rows, gate=gate))
    checkpoint = out/'progress.json'
    saved = json.loads(checkpoint.read_text()) if checkpoint.exists() else dict(signature=signature, profiles=[])
    assert saved['signature'] == signature
    for mec in (False, True):
        if any(item['use_mec'] == mec for item in saved['profiles']):
            continue
        with heavy('Bosted charged-lepton native-only UseMEC='+str(mec)):
            data = native('Fit', rows, {'BostedChristyFitEM-UseMEC': int(mec)})
        assert data[0]['use_mec'] == mec
        baseline = {}
        masses = {}
        errors = []
        negative = []
        for row, item in zip(rows, data[1:]):
            a, z, hit, probe, energy, w, q, _ = row
            assert item['actual_a'] == a and item['actual_z'] == z and item['actual_hit'] == hit
            assert item['probe_energy_rest'] == energy and item['valid_process'] and item['valid_kinematics']
            value = item['value']
            assert value is not None and math.isfinite(value)
            key = (a, z, hit, w, q)
            if probe == 11:
                baseline[key] = value
            assert value == baseline[key], ('probe-dependent WQ2 value', row)
            mi, ml, mass = item['incident_mass'], item['final_mass'], item['hit_mass']
            assert mi == ml and mi > 0 and mass > 0
            if abs(probe) in masses:
                assert masses[abs(probe)] == mi
            masses[abs(probe)] = mi
            ep = energy-(w*w+q-mass*mass)/(2*mass)
            pi, pf = math.sqrt(energy*energy-mi*mi), math.sqrt(ep*ep-ml*ml)
            cosine = (2*energy*ep-q-mi*mi-ml*ml)/(2*pi*pf)
            determinant = 2*mass*pi*pf/w
            assert ep == item['eprime'] and abs(cosine) <= 1
            assert abs(cosine-item['cosine']) <= 4*math.ulp(cosine), (row, cosine, item['cosine'])
            error = abs(determinant-item['jacobian'])/determinant
            assert error < gate, (row, error)
            assert math.isclose(item['projected_value'], value*determinant, rel_tol=gate, abs_tol=1e-30)
            errors.append(error)
            if value < 0:
                negative.append(row)
        assert masses[11] < masses[13] < masses[15]
        record = dict(use_mec=mec, native_points=len(rows), identical_WQ2_flavor_sign_values=True,
                      actual_lepton_masses=masses, maximum_jacobian_relative=max(errors),
                      negative_native_rows=negative)
        atomic_json(out/f'fixture-mec{int(mec)}.json', dict(rows=rows, native=data, source_hashes=source))
        saved['profiles'].append(record)
        atomic_json(checkpoint, saved)
        print('Native charged-lepton prerequisite passed', mec, len(rows), 'points', flush=True)
    atomic_json(out/'summary.json', dict(state='passed_native_only_selector_prerequisite',
        native_identity_hash=native.identity_hash, source_hashes=source, native_points=2*len(rows),
        profiles=saved['profiles'], gate=gate, production_selector_expanded=False,
        scope='Named Fit E10 free p/n and D/C12/Ar40 both hit species, e/mu/tau both signs, UseMEC off/on, four physical WQ2 images. Native WQ2 identity and physical-mass Jacobian only; no pure mu/tau entry-point, derivative, bin, total or Default/tune-routing qualification.'))


if __name__ == '__main__':
    main()
