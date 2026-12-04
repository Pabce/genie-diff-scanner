#!/usr/bin/env python3
"""Immutable full-support value-only convergence readback; no new science."""
from pathlib import Path
import json
import numpy as np
from direct_native_campaign import sha
from genie_diff_scanner.inventory.native import atomic_json
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'audit/full-port-execution-2026-10-31/coherent-ar/full-total-continuation-v1'
read=lambda p:json.loads(Path(p).read_text())
def main():
    hashes={}
    def saved(path):hashes[str(path)]=sha(path);return read(path)
    def stage(name):
        path=BASE/name/'summary.json';data=saved(path)
        assert sha(path.parent/'processing-identity.json')==data['processing_identity']
        assert sha(path.parent/'native-chart.json')==data['native_chart_sha256']
        assert all(sha(p)==h for p,h in data['density_sha256'].items())
        return {p['panel']:p['value'] for p in data['panels']}
    selected=stage('panel-all-e12-q48');selected.update(stage('panel-resonance-e24-q48'))
    polar=stage('panel-nonres-e12-q48-p64');polar.update(stage('panel-resonance-e24-q48-p64'))
    fine_energy=stage('panel-nonres-e24-q24');fine_energy.update(stage('panel-resonance-e48-q24'))
    # Original fresh-native q24 stages retain their original Python chart and
    # weights. The independently checked native chart establishes the same map;
    # these are read without launching or rewriting any old callbacks.
    out=BASE/'panel-value-e12-q24';name='e12-q24-p32';ns=saved(out/(name+'-nodes.json'));values=[]
    seed=saved(BASE.parent/'projection-pilot-v1/0-order32-native.json')[0]
    for path in sorted(out.glob(name+'-native-*.json')):
        raw=saved(path)
        for key in ('constants','current_constants','electroweak','wrapper_constants'):assert raw[0][key]==seed[key]
        assert all(r['supported'] and np.isfinite(r['value']) for r in raw[1:]);values.extend(r['value'] for r in raw[1:])
    rows=np.asarray(ns['rows']);contributions=np.asarray(ns['weights'])*values;edges=sorted(set(ns['edges']))
    q24={k:float(sum(contributions[(rows[:,5]>lo)&(rows[:,5]<hi)])) for k,(lo,hi) in enumerate(zip(edges[:-1],edges[1:]))}
    q24.update(stage('panel-resonance-e24-q24'))
    nominal=sum(selected.values());checks={
        'energy_sum_absolute_panel_difference_scaled':sum(abs(fine_energy[k]-q24[k]) for k in range(6))/abs(nominal),
        'transfer_sum_absolute_panel_difference_scaled':sum(abs(selected[k]-q24[k]) for k in range(6))/abs(nominal),
        'polar_sum_absolute_panel_difference_scaled':sum(abs(polar[k]-selected[k]) for k in range(6))/abs(nominal),
    }
    pure=[saved(BASE/f'isolated-selected-v1/panel-{k}/jvp-result.json') for k in range(6)]
    assert all(r['passed'] and r['python_isolated'] and not r['forbidden_attempts'] for r in pure)
    checks['selected_native_relative']=abs(sum(r['value'] for r in pure)-nominal)/abs(nominal)
    max_native=max(r['native_relative'] for r in pure)
    result=dict(passed=max(list(checks.values())[:3])<3e-6 and max_native<3e-7,qualification='value-only candidate; E derivative refinement, native FD and other selected operators remain separate',native_value=nominal,pure_value=sum(r['value'] for r in pure),raw_pure_energy_derivative=sum(r['energy_derivative'] for r in pure),checks=checks,maximum_panel_native_relative=max_native,value_gate=3e-6,native_gate=3e-7,inputs=hashes,source_hashes={str(p):sha(p) for p in [Path(__file__),ROOT/'src/genie_diff_scanner/models/coherent_ar_total_panels.py',ROOT/'src/genie_diff_scanner/models/coherent_ar_total_composite.py']},qualified_total=False,scope='C12 +14 NC E1, complete ordinary native wrapper support and explicit three-azimuth projection; no stochastic/default COHXSecAR Integral or tune claim')
    atomic_json(BASE/'value-convergence.json',result);print('AR full-support value-only readback',result['passed'],nominal,checks,flush=True)
if __name__=='__main__':main()
