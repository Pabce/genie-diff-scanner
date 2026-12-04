#!/usr/bin/env python3
"""Build immutable selected-rule panel fixtures from verified native stages."""
from pathlib import Path
import json
from direct_native_campaign import sha
from genie_diff_scanner.inventory.native import atomic_json
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'audit/full-port-execution-2026-10-31/coherent-ar';OUT=BASE/'full-total-continuation-v1'
read=lambda p:json.loads(Path(p).read_text())
def main():
    sources=[OUT/'panel-all-e12-q48/summary.json',OUT/'panel-resonance-e24-q48/summary.json']
    stages=[]
    for source in sources:
        data=read(source);assert sha(source.parent/'processing-identity.json')==data['processing_identity']
        assert sha(source.parent/'native-chart.json')==data['native_chart_sha256']
        assert all(sha(p)==h for p,h in data['density_sha256'].items());stages.append(data)
    panels={p['panel']:p for p in stages[0]['panels']};panels[3]=stages[1]['panels'][0]
    assert sorted(panels)==list(range(6)) and sum(p['nodes'] for p in panels.values())==4032
    seed=BASE/'projection-pilot-v1/0-order32-native.json';h,meta=read(seed)
    header={k:h[k] for k in ('constants','current_constants','electroweak','wrapper_constants')}
    metadata={k:meta[k] for k in ('target_mass','lepton_mass','direct_lepton_mass','direct_pion_mass')}
    evidence={str(p):sha(p) for p in [Path(__file__),seed,*sources]}
    fixture_dir=OUT/'selected-fixtures';fixture_dir.mkdir(exist_ok=True)
    hashes={}
    for k in range(6):
        fixture=dict(header=header,metadata=metadata,energy=1.,energy_orders=[12,12,12,24,12,12,2,2,2],transfer_order=48,polar_order=32,transfer_scale=.02,panel=k,expected_value=panels[k]['value'],evidence=evidence)
        path=fixture_dir/f'panel-{k}.json'
        if path.exists():assert read(path)==fixture
        else:atomic_json(path,fixture)
        hashes[str(path)]=sha(path)
    result=dict(scope='C12 +14 NC E1, all six nonempty live intervals; other three chart intervals have duplicate upper edges and zero width',panels=[panels[k] for k in range(6)],value=sum(p['value'] for p in panels.values()),nodes=4032,energy_orders=[12,12,12,24,12,12,2,2,2],transfer_order=48,polar_order=32,transfer_scale=.02,evidence=evidence,fixtures=hashes,qualified_total=False)
    atomic_json(fixture_dir/'selection.json',result);print('AR selected-rule fixtures',result['value'],result['nodes'],'nodes',flush=True)
if __name__=='__main__':main()
