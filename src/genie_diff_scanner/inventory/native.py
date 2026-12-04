"""Development-only, isolated native configuration discovery with checkpoints."""
import gzip
import json
import os
from pathlib import Path
import subprocess
import time

from genie_diff_scanner.parameters.catalogue import build, configured_graph
from .ledger import identity, sha256


def validate_native_environment(genie, environ=None):
    """Named tune precedence requires no ambient configuration overlay.

    Even GXMLPATH=$GENIE/config places base XML before tune-specific XML. Never
    silently unset it, or treat that base-first result as nominal tune closure.
    """
    environ = os.environ if environ is None else environ
    if Path(environ.get("GENIE", "/missing")).resolve() != Path(genie).resolve():
        raise ValueError("Source the pinned GENIE setup before native resolution")
    unexpected = [key for key in ("GXMLPATH", "GXMLPATHS", "GALGCONF", "GUSERPHYSOPT")
                  if environ.get(key)]
    # Native LoadMasterConfigs checks getenv presence, including an empty value.
    if "GENIE_REWEIGHT" in environ:
        unexpected.append("GENIE_REWEIGHT")
    if unexpected:
        raise ValueError(f"Named-tune inventory rejects ambient configuration overrides: {unexpected}; explicitly unset them")


def verify_nominal_xml_precedence(genie, tune, resolved_xml):
    """Check native resolution against existing tune/CMC/base files.

    This catches the base-first ambient path failure independently of registry
    values. Non-config auxiliary files remain recorded without guessing a path.
    """
    genie = Path(genie)
    cmc, parameter_set, _ = tune.rsplit("_", 2)
    roots = ([genie / "config" / cmc / tune] if parameter_set != "00" else [])
    roots += [genie / "config" / cmc, genie / "config"]
    checked = 0
    for name, actual in resolved_xml.items():
        expected = next((root / name for root in roots if (root / name).is_file()), None)
        if expected is not None:
            if not actual or Path(actual).resolve() != expected.resolve():
                raise ValueError(f"Wrong nominal XML precedence for {tune}/{name}: {actual}; expected {expected}")
            checked += 1
    return checked


def atomic_json(path, value):
    path = Path(path)
    encoded = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        stream.write(encoded)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def atomic_gzip_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    with temporary.open("wb") as stream:
        stream.write(gzip.compress(data, mtime=0))
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def read_gzip_json(path):
    with gzip.open(path, "rt") as stream:
        return json.load(stream)


def checked_checkpoint(directory, expected_identity):
    directory = Path(directory)
    receipt_path = directory / "receipt.json"
    if not receipt_path.exists():
        return None
    receipt = json.loads(receipt_path.read_text())
    if receipt["input_identity"] != expected_identity:
        raise ValueError(f"Native checkpoint identity mismatch: {directory}")
    for name, expected in receipt["outputs"].items():
        if not (directory / name).is_file() or sha256(directory / name) != expected:
            raise ValueError(f"Native checkpoint output mismatch: {directory / name}")
    return receipt


def collect_native(binary, tune, generator_list, directory, base_identity, names_file, timeout=120):
    directory = Path(directory)
    inputs = dict(reference=base_identity, tune=tune, generator_list=generator_list,
                  xml_names_sha256=sha256(names_file))
    input_identity = identity(inputs)
    existing = checked_checkpoint(directory, input_identity)
    if existing:
        print(f"Reusing verified configuration checkpoint {tune}/{generator_list}", flush=True)
        return existing
    if directory.exists() and any(directory.iterdir()):
        raise ValueError(f"Unreceipted native artifacts preserved at {directory}; inspect before continuing.")
    directory.mkdir(parents=True, exist_ok=True)
    atomic_json(directory / "input.json", inputs)
    native = directory / "native.partial.json"
    command = [str(binary), str(native), tune, generator_list, str(names_file)]
    print(f"Resolving native registries {tune}/{generator_list}", flush=True)
    start = time.monotonic()
    with (directory / "native.log").open("w") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        timed_out = False
        while True:
            try:
                code = process.wait(timeout=min(15, timeout))
                break
            except subprocess.TimeoutExpired:
                elapsed = time.monotonic() - start
                print(f"{tune}: native configuration active for {elapsed:.0f}s", flush=True)
                if elapsed >= timeout:
                    process.kill()
                    code = process.wait()
                    timed_out = True
                    break
    outputs = {"input.json": sha256(directory / "input.json"), "native.log": sha256(directory / "native.log")}
    state = "native_resolution_failed"
    reason = f"Native exporter exit {code}; inspect native.log."
    if code == 0:
        raw = json.loads(native.read_text())
        if raw["tune"] != tune or raw["generator_list"] != generator_list:
            raise ValueError("Native export returned the wrong requested profile")
        atomic_gzip_json(directory / "native.json.gz", raw)
        outputs["native.json.gz"] = sha256(directory / "native.json.gz")
        state, reason = "native_registry_resolved", None
        native.unlink()
    elif native.exists():
        outputs[native.name] = sha256(native)
    receipt = dict(schema_version=1, input_identity=input_identity, command=command,
                   seconds=time.monotonic() - start, exit_code=code, timed_out=timed_out,
                   state=state, reason=reason, outputs=outputs,
                   scope="native_configuration_only_no_concrete_model_execution")
    atomic_json(directory / "receipt.json", receipt)
    return receipt


def import_native(directory):
    """Resolved parameters preserve consumer and winning registry identities."""
    directory = Path(directory)
    previous_summary = directory / "summary.json"
    if previous_summary.exists():
        previous = json.loads(previous_summary.read_text())
        for path, expected in previous.get("loaded_images", {}).items():
            if expected is not None and (not Path(path).is_file() or sha256(path) != expected):
                raise ValueError(f"Loaded native image changed since recorded export: {path}")
    raw = read_gzip_json(directory / "native.json.gz")
    catalogue = build(raw)
    lists = {}
    for name, node in raw["resolved"].items():
        if not name.startswith("genie::EventGeneratorListAssembler/") and name != "@generator_list":
            continue
        view = dict(raw, resolved=dict(raw["resolved"], **{"@generator_list": node}))
        reachable, edges, missing = configured_graph(view)
        lists[name] = dict(configured_nodes=sorted(reachable), configured_edges=edges,
                           unresolved=missing, scope="declarative_graph_not_interaction_enumeration")
    for row in catalogue["parameters"]:
        row["id"] = raw["tune"] + "::" + row["id"]
        row.update(reference_tune=raw["tune"], reference_generator_list=raw["generator_list"],
                   units=None, allowed_native_domain=None, smoothness="unreviewed",
                   sharing="consumer_and_winning_registry_specific", derived_dependencies="unreviewed")
    atomic_gzip_json(directory / "parameters.json.gz", catalogue["parameters"])
    atomic_gzip_json(directory / "configured-lists.json.gz", lists)
    summary = {k: v for k, v in catalogue.items() if k not in ("parameters", "declarations", "configured_edges")}
    summary["configured_generator_lists"] = len(lists)
    summary["loaded_images"] = {p: sha256(p) if Path(p).is_file() else None for p in raw["loaded_images"]}
    summary["loaded_image_identity_policy"] = "Loader-reported paths hashed during post-export processing; absent dyld-cache paths retain null. Reprocessing rejects changed recorded images."
    summary["resolved_xml_hashes"] = {k: dict(path=p, sha256=sha256(p)) for k, p in raw["resolved_xml"].items()
                                      if p and Path(p).is_file()}
    atomic_json(directory / "summary.json", summary)
    return summary
