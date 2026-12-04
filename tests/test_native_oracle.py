import copy
import hashlib
import json
import pytest
from genie_diff_scanner.reference.oracle import (atomic_json, canonical, digest_file,
    finite_difference_requests, validate_request, verify_completed)


def request():
    return dict(schema_version=1, tune='G21_11a_00_000', generator_list='EM',
                target=1000010010, probe=11, energy_GeV=1., overrides=[],
                source_files=['src/Physics/QuasiElastic/XSection/RosenbluthPXSec.cxx'],
                assets=[], points=[dict(interaction_index=0, phase_space='Q2', coordinates=[.3])])


def test_oracle_rejects_unknown_and_untyped_requests():
    r=request();validate_request(r)
    for key, value in [('skip_checks', True), ('points', [dict(interaction_index=0, phase_space='delta_d2', coordinates=[1., .9])]),
                       ('source_files', []), ('energy_GeV', float('nan'))]:
        bad=copy.deepcopy(r);bad[key]=value
        with pytest.raises(ValueError):validate_request(bad)


def test_fresh_fd_cases_preserve_scope_and_input():
    r=request()
    cases=finite_difference_requests(r, 'CommonParam/Tunable', 'QEL-EM-XSecScale', 1., [.01, .001])
    assert len(cases)==4 and r['overrides']==[]
    assert [c['overrides'][0]['value'] for c in cases]==[.99, 1.01, .999, 1.001]
    assert all(c['overrides'][0]['registry']=='CommonParam/Tunable' for c in cases)


def test_completed_case_resume_checks_output_and_input_identity(tmp_path):
    native=tmp_path/'native.json';native.write_text('{}')
    identity={'request': request()}
    saved={'identity_sha256': hashlib.sha256(canonical(identity).encode()).hexdigest(),
           'state': 'completed', 'verified_files': {str(native): digest_file(native)}}
    receipt=tmp_path/'receipt.json';atomic_json(receipt, saved)
    assert verify_completed(receipt, identity)==saved
    with pytest.raises(ValueError, match='identity mismatch'):
        verify_completed(receipt, {'request': {}})
    native.write_text('{"tampered":true}')
    with pytest.raises(ValueError, match='file changed'):
        verify_completed(receipt, identity)
