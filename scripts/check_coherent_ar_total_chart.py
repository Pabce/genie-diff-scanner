#!/usr/bin/env python3
"""Independent native phase-space/GSL measure check; no current evaluation."""
from pathlib import Path
import json,os
import numpy as np
from direct_native_campaign import DirectCampaign,sha
from validate_coherent_ar_dependencies import Slot
from genie_diff_scanner.inventory.native import atomic_json
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'audit/full-port-execution-2026-10-31/coherent-ar'
OUT=BASE/'full-total-continuation-v1/independent-native-chart'
read=lambda p:json.loads(Path(p).read_text())
def main():
    OUT.mkdir(parents=True,exist_ok=True)
    prior=read(BASE/'full-total-pilot-v1/identity.json')
    for key,value in prior['environment'].items():
        if value is None:os.environ.pop(key,None)
        else:os.environ[key]=value
    binary=ROOT/'out/reference/coherent_ar_total_chart'
    paths=[Path(p) for p in prior['files'] if p!=str(ROOT/'out/reference/coherent_ar_projection')]
    paths += [ROOT/'reference/coherent_ar_total_chart.cxx',ROOT/'out/reference/coherent-ar-total-chart-build-command.json',Path(__file__)]
    source=BASE/'full-total-continuation-v1/panel-value-e6-q12/e6-q12-p32-nodes.json'
    identity=dict(sources={str(p):sha(p) for p in paths},input_sha256=sha(source),scope='C12 +14 NC E1; independent native phase space and GSL measure; no current or total certificate')
    ip=OUT/'processing-identity.json'
    if ip.exists():assert read(ip)==identity
    else:atomic_json(ip,identity)
    with Slot():
        native=DirectCampaign(OUT,binary,paths,genie=prior['genie'],timeout=90,native_profile=identity['scope'])
        raw=native('AlvarezRusoTotalChart',[[1.,6,12,.02],[1.,3,96,.02]])
    atomic_json(OUT/'native.json',raw)
    nodes=read(source);rows=np.asarray(nodes['rows']);actual=np.asarray(raw[1]['nodes']);weights=np.asarray(nodes['weights'])
    assert actual.shape==(len(rows),4)
    coordinate_error=float(np.max(abs(actual[:,:2]-rows[:,5:7])))
    weight_relative=float(np.max(abs(actual[:,3]-weights)/weights))
    q2_error=float(np.max(abs(actual[:,2]-2*rows[:,4]*rows[:,5]*(1-rows[:,6]))))
    # Independent analytic integral of El over native NC dEl dcos support.
    seed=read(BASE/'projection-pilot-v1/0-order32-native.json');wc=seed[0]['wrapper_constants'];m=wc['nucleon_mass'];eps=wc['epsilon'];lo=eps;hi=1-eps-wc['pion_mass'];split=m*(1-eps)/(2+m*(1-eps))
    first=lambda x:x*x-eps*m*(x-x*x/2)
    second=lambda x:m*(1-2*eps)*(x-x*x/2)
    exact=first(split)-first(lo)+second(hi)-second(split)
    basis=np.asarray(raw[2]['nodes']);area=float(np.dot(basis[:,0],basis[:,3]));area_relative=abs(area-exact)/abs(exact)
    result=dict(passed=coordinate_error<2e-13 and weight_relative<1e-10 and q2_error<2e-14 and area_relative<5e-12,coordinate_max_absolute=coordinate_error,weight_max_relative=weight_relative,q2_max_absolute=q2_error,weighted_area_relative=area_relative,weighted_area=area,analytic_weighted_area=exact,profile=identity['scope'],native_new=native.calls,native_reused=native.cached,processing_identity=sha(ip))
    atomic_json(OUT/'summary.json',result);print('AR independent native chart',result,flush=True);assert result['passed']
if __name__=='__main__':main()
