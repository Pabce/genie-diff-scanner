"""NumPy-only readback of direct-value, source-bound resume and request inputs."""
from pathlib import Path
import hashlib
import json
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'audit/resume-tranche-2026-11-01/strange-kaon-integrals'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
prior=BASE/'isolated-v1';out=BASE/'isolated-v3'
fixture=json.loads((out/'inputs.json').read_text());bridge=json.loads((out/'bridge.json').read_text())
final=json.loads((out/'result.json').read_text());direct=json.loads((out/'direct-result.json').read_text());resume=json.loads((out/'resume-result.json').read_text())
assert final['passed'] and direct['passed'] and resume['passed']
assert final['native_or_completed_JIT_operator_replays']==final['resume_computation_evaluations']==0
assert direct['ordinary_direct_evaluations']==1 and direct['operator_evaluations']==0
assert resume['ordinary_direct_evaluations']==resume['operator_evaluations']==0
assert direct['stage_identity']==resume['stage_identity']
assert sha(out/'bridge.json')==final['bridge_sha256']
assert sha(out/'inputs.json')==sha(prior/'inputs.json')==bridge['input_sha256']
assert sha(prior/'operators.npz')==bridge['operator_sha256']
assert sha(prior/'result.json')==bridge['operator_result_sha256']
assert all(sha(p)==h for p,h in final['sources'].items())
assert all(sha(p)==h for p,h in bridge['physics_sources'].items())
assert sha(out/'direct-result.json')==final['direct_result_sha256'] and sha(out/'resume-result.json')==final['resume_result_sha256']
files={str(Path(__file__)):sha(__file__)}
for name,expected in (('completed-operators',prior/'operators.npz'),('ordinary-direct',out/'ordinary-direct.npz')):
    receipt=out/f'stage-{name}.json';r=json.loads(receipt.read_text())
    assert r['identity']==direct['stage_identity'] and Path(r['artifact'])==expected
    assert sha(expected)==r['sha256']
    assert final['stage_receipts'][str(receipt)]==sha(receipt)
    files.update({str(receipt):sha(receipt),str(expected):sha(expected)})
d=np.load(out/'ordinary-direct.npz');error=float(np.max(abs(d['value']-fixture['value']))/abs(fixture['value']))
assert error<2e-10 and np.array_equal(d['value_status'],[0]) and np.array_equal(d['gradient_status'],[7])
assert sha(out/'ordinary-direct.npz')==direct['ordinary_direct_sha256']==resume['ordinary_direct_sha256']
for report in (direct,resume):
    assert report['python_isolated'] and not report['forbidden_attempts'] and not report['forbidden_reads'] and not report['native_images'] and not report['native_modules']
    assert Path(report['fresh_home'])==out/'home' and Path(report['fresh_cwd'])==out/'cwd'
    assert not any(k.startswith(('GENIE','ROOT','GXML','GALG','DYLD','LD_LIBRARY','LHAPDF')) for k in report['environment'])
tests=json.loads((BASE/'resume-stages-tests-v1/result.json').read_text());assert tests['passed'] and tests['tests']==2 and all(sha(p)==h for p,h in tests['sources'].items())
request=json.loads((BASE/'native-v1/request-reconstruction.json').read_text());data=np.load(request['coordinate_artifact']);assert sha(request['coordinate_artifact'])==request['coordinate_sha256']
phases=[float.fromhex(p) for p in request['phase_float_hex']];h=hashlib.sha256();rows=0
for tl,tk,ct in data['points'][data['weights']!=0]:
    for phi in phases:
        h.update(f'1000060120 14 1 2 {tl:.17g} {tk:.17g} {ct:.17g} {phi:.17g} 0\n'.encode());rows+=1
assert h.hexdigest()==request['request_sha256'] and rows==request['input_rows']==393216
receipts=[json.loads(p.read_text()) for p in (BASE/'native-v1').glob('*.json')]
assert sum(1 for r in receipts if 'request_sha256' in r and 'parameters' in r)==49
assert all(r['request_sha256']==h.hexdigest() for r in receipts if 'request_sha256' in r)
for p in (out/'inputs.json',out/'bridge.json',out/'result.json',out/'direct-result.json',out/'resume-result.json',BASE/'resume-stages-tests-v1/result.json',BASE/'native-v1/request-reconstruction.json'):
    files[str(p)]=sha(p)
target=BASE/'execution-readback-v1';target.mkdir(exist_ok=True)
result=dict(passed=True,ordinary_direct_value_error=error,ordinary_direct_evaluations=1,native_or_completed_JIT_operator_replays=0,
    demonstrated_resume_model_operator_evaluations=0,source_input_artifact_drift_tests=2,
    native_request_rows=rows,native_request_sha256=h.hexdigest(),all_49_native_requests_match=True,
    files=files,qualification='Execution boundary closure only; selected NN bounded science remains separate from raw production gradient/tune qualification')
tmp=target/'result.tmp';tmp.write_text(json.dumps(result,indent=2)+'\n');tmp.replace(target/'result.json')
print(json.dumps({k:v for k,v in result.items() if k!='files'},indent=2))
