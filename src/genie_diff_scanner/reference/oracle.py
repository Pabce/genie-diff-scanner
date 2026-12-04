"""Identity-locked, process-isolated GENIE oracle with atomic per-case resume.

Inputs explicitly declare source/assets; this runner does not infer dependency
closure or turn a successful invocation into a physics qualification.
"""
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import time


PHASES = {"Q2": 1, "y": 1, "WQ2": 2, "xy": 2, "Tlctl": 2, "total": 0}


def digest_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w') as out:
        out.write(json.dumps(value, indent=2, allow_nan=False) + '\n')
        out.flush()
        os.fsync(out.fileno())
    temporary.replace(path)


def validate_request(request):
    if request.get('schema_version') != 1:
        raise ValueError('Unsupported oracle request schema')
    required = {'schema_version', 'tune', 'generator_list', 'target', 'probe',
                'energy_GeV', 'points', 'overrides', 'source_files', 'assets'}
    if required - request.keys():
        raise ValueError(f'Missing request fields: {sorted(required - request.keys())}')
    allowed = required | {'em_q2_min', 'label'}
    if request.keys() - allowed:
        raise ValueError(f'Unknown request fields: {sorted(request.keys() - allowed)}')
    if not math.isfinite(request['energy_GeV']) or request['energy_GeV'] <= 0:
        raise ValueError('Finite positive energy required')
    if not all(isinstance(request[k], int) and not isinstance(request[k], bool)
               for k in ('target', 'probe')):
        raise ValueError('Integer target and probe required')
    if not request['source_files']:
        raise ValueError('Explicit source dependency inventory required')
    for key in ('tune', 'generator_list'):
        if not isinstance(request[key], str) or not request[key] or any(c.isspace() for c in request[key]):
            raise ValueError(f'Invalid {key}')
    if 'em_q2_min' in request and (not math.isfinite(request['em_q2_min']) or request['em_q2_min'] < 0):
        raise ValueError('Invalid explicit Q2 cut')
    if 'em_q2_min' in request and abs(request['probe']) not in (11, 13, 15):
        raise ValueError('EM Q2 cut requires a charged-lepton reference profile')
    for point in request['points']:
        if set(point) != {'interaction_index', 'phase_space', 'coordinates'}:
            raise ValueError('Unknown/missing point fields')
        if not isinstance(point['interaction_index'], int) or point['interaction_index'] < 0:
            raise ValueError('Invalid interaction index')
        phase = point['phase_space']
        if phase not in PHASES or len(point['coordinates']) != PHASES[phase]:
            raise ValueError('Unsupported coordinate contract')
        if not all(math.isfinite(x) for x in point['coordinates']):
            raise ValueError('Nonfinite coordinate')
    seen = set()
    for override in request['overrides']:
        if set(override) != {'registry', 'key', 'type', 'value'}:
            raise ValueError('Unknown/missing override fields')
        identity = (override['registry'], override['key'])
        if identity in seen:
            raise ValueError('Duplicate scoped override')
        seen.add(identity)
        if override['type'] not in {'double', 'int', 'bool', 'string'}:
            raise ValueError('Unsupported override type')
        v = override['value']
        valid_type = {'double': isinstance(v, (float, int)) and not isinstance(v, bool),
                      'int': isinstance(v, int) and not isinstance(v, bool),
                      'bool': isinstance(v, bool), 'string': isinstance(v, str)}
        if not valid_type[override['type']] or (isinstance(v, (int, float)) and not math.isfinite(v)):
            raise ValueError('Invalid override value/type')
        if any(c in str(v) for c in '\t\r\n') or any(
                c in field for field in identity for c in '\t\r\n'):
            raise ValueError('Control characters in override')
    return request


def finite_difference_requests(request, registry, key, center, steps):
    """Explicit fresh-load central-difference cases; no native derivatives hidden."""
    validate_request(request)
    result = []
    for step in steps:
        if not math.isfinite(step) or step <= 0:
            raise ValueError('FD steps must be positive finite values')
        for sign in (-1, 1):
            case = copy.deepcopy(request)
            case['overrides'] = [o for o in case['overrides']
                                 if (o['registry'], o['key']) != (registry, key)]
            case['overrides'].append({'registry': registry, 'key': key, 'type': 'double',
                                      'value': center + sign * step})
            case['label'] = f'{key}:h={step:g}:sign={sign}'
            validate_request(case)
            result.append(case)
    return result


def runtime_identity(executable, genie, request):
    genie = Path(genie).resolve()
    root = Path(__file__).resolve().parents[3]
    files = {Path(executable).resolve(), Path(__file__).resolve()}
    files.update(root/'reference'/name for name in
                 ('inclusive_oracle.cxx', 'catalogue_json.h'))
    build_receipt = root/'out/reference/inclusive-oracle-build.json'
    if build_receipt.is_file():
        build = json.loads(build_receipt.read_text())
        if Path(executable).name == 'inclusive_oracle' and (
            build['binary_sha256'] != digest_file(executable) or
            build['source_sha256'] != digest_file(root/'reference/inclusive_oracle.cxx')
        ):
            raise ValueError('Oracle source/build receipt does not match executable')
        files.add(build_receipt)
    # PDGLibrary::LoadDBase chooses a named catalogue; hash all native candidates
    # and an explicit registry-selected candidate before launch, not a guessed
    # obsolete path. ROOT's documented fallback is also an input if available.
    pdg_dir = genie/'data/evgen/catalogues/pdg'
    files.update(p.resolve() for p in pdg_dir.glob('*.txt'))
    for override in request['overrides']:
        if override['key'] == 'PDG-TableName':
            files.add((pdg_dir/str(override['value'])).resolve())
    if os.environ.get('ROOTSYS'):
        fallback = Path(os.environ['ROOTSYS'])/'etc/pdg_table.txt'
        if fallback.is_file():
            files.add(fallback.resolve())
    files.update(p.resolve() for p in (genie/'lib').glob('*.dylib'))
    files.update(p.resolve() for p in (genie/'config').rglob('*.xml'))
    for relative in request['source_files']:
        files.add((genie / relative).resolve())
    for path in request['assets']:
        files.add(Path(path).resolve())
    return {'schema_version': 1, 'request': request,
            'genie_commit': subprocess.check_output(['git', '-C', str(genie), 'rev-parse', 'HEAD'], text=True).strip(),
            'files': {str(p): digest_file(p) for p in sorted(files)},
            'environment': {k: os.environ.get(k) for k in
                            ('GENIE', 'GXMLPATH', 'GENIE_REWEIGHT', 'GENIE_PDG_TABLE',
                             'LHAPATH', 'LHAPDF_DATA_PATH', 'PYTHIA6', 'ROOTSYS',
                             'GALGCONF', 'GSEED', 'GSPLOAD', 'GMSGLAYOUT',
                             'DYLD_LIBRARY_PATH', 'DYLD_FALLBACK_LIBRARY_PATH')},
            'dependency_closure': 'caller_declared_not_automatically_certified'}


def verify_completed(receipt_path, expected_identity):
    receipt_path = Path(receipt_path)
    saved = json.loads(receipt_path.read_text())
    if saved['identity_sha256'] != hashlib.sha256(canonical(expected_identity).encode()).hexdigest():
        raise ValueError('Native checkpoint identity mismatch')
    if saved['state'] != 'completed':
        raise ValueError('Native case is not completed')
    for name, expected in saved['verified_files'].items():
        if digest_file(name) != expected:
            raise ValueError(f'Native checkpoint file changed: {name}')
    return saved


def run_case(request, output, executable, genie, *, resume=False, timeout=300, progress_interval=15):
    validate_request(request)
    if timeout <= 0 or progress_interval <= 0:
        raise ValueError('Positive timeout/progress interval required')
    # Overlays must get an explicit future profile. Never silently unset them.
    unexpected = [key for key in ('GXMLPATH', 'GENIE_REWEIGHT', 'GENIE_PDG_TABLE') if os.environ.get(key)]
    if unexpected:
        raise ValueError(f'Baseline oracle refuses ambient overrides: {unexpected}')
    if Path(os.environ.get('GENIE', '')).resolve() != Path(genie).resolve():
        raise ValueError('GENIE environment must match the declared reference')
    output = Path(output).resolve()
    identity = runtime_identity(executable, genie, request)
    receipt_path = output/'receipt.json'
    if receipt_path.exists():
        if not resume:
            raise FileExistsError(receipt_path)
        return verify_completed(receipt_path, identity)
    if output.exists() and any(output.iterdir()) and not resume:
        raise FileExistsError('Incomplete evidence exists; use resume to preserve it')
    output.mkdir(parents=True, exist_ok=True)
    identity_path = output/'identity.json'
    if identity_path.exists() and json.loads(identity_path.read_text()) != identity:
        raise ValueError('Incomplete native case identity mismatch')
    atomic_json(identity_path, identity)
    # Each retry preserves the previous failed attempt's logs and partial output.
    attempt = output/f'attempt-{len(list(output.glob("attempt-*"))) + 1:03d}'
    attempt.mkdir()
    point_path, override_path = attempt/'points.txt', attempt/'overrides.tsv'
    point_path.write_text(''.join(f'{p["interaction_index"]} {p["phase_space"]} ' +
                                ' '.join(map(str, list(p['coordinates']) + [0.] * (2-len(p['coordinates'])))) + '\n'
                                for p in request['points']))
    override_path.write_text(''.join('\t'.join((o['registry'], o['key'], o['type'],
                                 str(int(o['value'])) if o['type'] == 'bool' else str(o['value']))) + '\n'
                                   for o in request['overrides']))
    names = attempt/'xml-names.txt'
    names.write_text('\n'.join(sorted({p.name for p in (Path(genie)/'config').rglob('*.xml')}))+'\n')
    native = attempt/'native.json'
    command = [str(Path(executable).resolve()), str(native), request['tune'], request['generator_list'],
               str(request['target']), str(request['probe']), str(request['energy_GeV']),
               str(point_path), str(override_path), str(request.get('em_q2_min', -1)), str(names)]
    started = time.monotonic()
    print(f'Native case {request.get("label", output.name)}: {len(request["points"])} points, fresh process', flush=True)
    with (attempt/'stdout.log').open('w') as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        while True:
            try:
                code = process.wait(timeout=min(progress_interval, max(.01, timeout-(time.monotonic()-started))))
                break
            except subprocess.TimeoutExpired:
                elapsed = time.monotonic()-started
                if elapsed >= timeout:
                    process.kill();process.wait()
                    atomic_json(attempt/'failure.json', {'state': 'timeout', 'elapsed_s': elapsed, 'command': command})
                    raise TimeoutError(f'Native case timed out; partial evidence retained in {attempt}')
                print(f'Native case running: {elapsed:.1f}s, log {attempt/"stdout.log"}', flush=True)
    if code != 0:
        atomic_json(attempt/'failure.json', {'state': 'failed', 'returncode': code, 'command': command})
        raise RuntimeError(f'Native case exited {code}; inspect {attempt/"stdout.log"}')
    data = json.loads(native.read_text())
    if len(data['points']) != len(request['points']):
        raise ValueError('Incomplete native output')
    verified = {str(native): digest_file(native)}
    for path in [*data['resolved_xml'].values(), *data['loaded_images']]:
        if Path(path).is_file():
            verified[str(Path(path).resolve())] = digest_file(path)
    # Dependencies must remain unchanged across the evaluation.
    if runtime_identity(executable, genie, request) != identity:
        raise ValueError('Native identity changed during execution')
    receipt = {'schema_version': 1, 'state': 'completed',
               'identity_sha256': hashlib.sha256(canonical(identity).encode()).hexdigest(),
               'verified_files': verified, 'native_output': str(native), 'command': command,
               'elapsed_s': time.monotonic()-started,
               'qualification': 'native_fixture_only_no_model_promotion',
               'point_statuses': [p['status'] for p in data['points']]}
    atomic_json(receipt_path, receipt)
    print(f'Native case checkpointed: {receipt["elapsed_s"]:.3f}s, {len(data["interactions"])} interactions', flush=True)
    return receipt
