"""Initial inclusive-port inventory, with discovery and qualification separated.

The planning class inventory is a pinned input, not a C++ reflection service.
Native registry imports retain concrete consumers and winning layers. Neither
XML occurrence nor a source-read candidate establishes execution activity.
"""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re

from genie_diff_scanner.parameters.catalogue import declarations, source_reads


SCHEMA_VERSION = 1
AXES = ("configuration", "forward", "derivatives", "nuclear_fold",
        "native_total", "inclusive_projection", "performance")


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def verify_planning_identity(genie, hashes):
    """Refuse silent reference drift; the caller must make a new inventory."""
    mismatches = []
    for name, expected in hashes.items():
        path = Path(genie) / name
        actual = sha256(path) if path.is_file() else None
        if actual != expected:
            mismatches.append({"path": name, "expected": expected, "actual": actual})
    if mismatches:
        raise ValueError(f"Planning source identity changed: {mismatches}")
    return len(hashes)


def tune_candidates(planning):
    """Keep mismatched nested directories as occurrences, not invented tunes.

    TuneId::CMC derives the CMC from the tune name, and CheckDirectory looks for
    that name under that CMC. The three G24 misplaced directories cannot supply
    three additional tune identifiers.
    """
    rows = []
    for directory in planning["configuration_directories"]:
        cmc = Path(directory).name
        rows.append(dict(id=cmc + "_00_000", kind="baseline_cmc",
                         directory=directory, occurrences=[directory],
                         discovery="candidate_requires_native_resolution"))
    groups = defaultdict(list)
    for path in planning["tune_directories"]:
        groups[Path(path).name].append(path)
    for name, paths in sorted(groups.items()):
        cmc = name.rsplit("_", 2)[0]
        selected = [p for p in paths if Path(p).parent.name == cmc]
        rows.append(dict(id=name, kind="tuned", occurrences=paths,
                         directory=selected[0] if len(selected) == 1 else None,
                         mismatched_parent_occurrences=[p for p in paths if p not in selected],
                         discovery="candidate_requires_native_resolution" if len(selected) == 1
                         else "unresolved_native_directory"))
    for row in rows:
        row.update(configuration_state="unreviewed", nominal_tune_state="unreviewed",
                   xml_variation_state="unreviewed", interaction_enumeration="pending",
                   receipt=None, blockers=["Concrete interaction lists and inclusive dependency closure pending."])
    return rows


def _anchor(genie, source, pattern):
    text = (Path(genie) / source).read_text()
    match = re.search(pattern, text, flags=re.S)
    if not match:
        raise ValueError(f"Reviewed disposition no longer matches {source}: {pattern}")
    return dict(source=source, line=text.count("\n", 0, match.start()) + 1,
                sha256=sha256(Path(genie) / source))


def capability_ledger(genie, assignments):
    """One discovery row per class; later concrete profiles get separate rows."""
    rows = []
    dummy = {"DummyHNLPXSec", "DummyPXSec", "NNBarOscDummyPXSec"}
    for entry in assignments:
        name, source = entry["name"], entry["source"]
        disposition, reason, evidence = "unreviewed", "Model/configuration domain review pending.", []
        if name == "MartiniEricsonChanfrayMarteauMECPXSec2016":
            disposition = "native_placeholder"
            reason = "Native differential XSec unconditionally returns zero; no Martini physics kernel is supplied."
            evidence = [_anchor(genie, source, r"::XSec\([^{}]*\)\s*const\s*\{[^{}]*return\s+0\s*;")]
        elif name == "EvtLibPXSec":
            disposition = "total_only"
            reason = "Native XSec aborts; Integral interpolates external total-cross-section TGraphs. Asset-backed total implementation remains pending."
            evidence = [_anchor(genie, source, r"::XSec\([^{}]*\)\s*const\s*\{[^{}]*abort\(\)"),
                        _anchor(genie, source, r"return\s+g->Eval\(E\)")]
        elif name in dummy:
            disposition = "outside_inclusive_scope"
            reason = "Zero-returning event/decay/oscillation placeholder; no inclusive scattering model exists in this class."
            evidence = [_anchor(genie, source, r"::XSec\([^{}]*\)\s*const\s*\{\s*return\s+0\s*;"),
                        _anchor(genie, source, r"::Integral\([^{}]*\)\s*const\s*\{\s*return\s+0\s*;")]
        rows.append(dict(id="class:" + name, native_class=name,
            native_algorithm="genie::evtlib::EvtLibPXSec" if name == "EvtLibPXSec" else "genie::" + name,
            configuration=None, interaction=None, probe=None, current=None, target=None,
            observable=None, reference_profile=None, assets=None,
            granularity="class_discovery_not_concrete_capability", work_package=entry["work_package"],
            disposition=disposition, disposition_reason=reason, disposition_evidence=evidence,
            source_dependencies=[dict(path=p, sha256=sha256(Path(genie) / p))
                                 for p in (entry["header"], source) if p],
            implementation=None, parameter_closure="unreviewed", support_domain=None,
            numerical_policy=None, states={axis: "unreviewed" for axis in AXES},
            validation_receipts=[], blockers=[] if disposition in ("native_placeholder", "outside_inclusive_scope")
            else [reason]))
    return rows


def _split_arguments(text, start):
    """Split a C++ call conservatively, preserving strings and nested calls."""
    args, begin, depth, quote, escape = [], start, 0, None, False
    for i in range(start, len(text)):
        c = text[i]
        if quote:
            if escape:
                escape = False
            elif c == "\\":
                escape = True
            elif c == quote:
                quote = None
            continue
        if c in ("\"", "'"):
            quote = c
        elif c in "([{":
            depth += 1
        elif c == ")" and depth == 0:
            return [*args, text[begin:i].strip()]
        elif c in ")]}":
            depth -= 1
        elif c == "," and depth == 0:
            args.append(text[begin:i].strip())
            begin = i + 1
    return None


def read_candidates(text, source):
    """Add optional default expressions and dynamic keys without guessing values."""
    rows = source_reads(text, source)
    lines = text.splitlines(keepends=True)
    for index, row in enumerate(rows):
        tail = "".join(lines[row["line"] - 1:])
        # Existing extractor supplies line and call; there can be several calls
        # of that kind on one line. Count earlier candidates on the same line.
        occurrence = sum(r["line"] == row["line"] and r["call"] == row["call"] for r in rows[:index])
        matches = list(re.finditer(r"\b" + re.escape(row["call"]) + r"\s*(?:<[^;{}]*?>)?\s*\(", tail))
        args = _split_arguments(tail, matches[occurrence].end()) if len(matches) > occurrence else None
        row.update(id=f"{source}:{row['line']}:{index}", consumer_candidate=Path(source).stem,
                   consumer_resolution="source_file_candidate_not_resolved_configuration",
                   optional_xml_read=row["call"] == "GetParamDef", arguments=args,
                   default_expression=args[2] if row["call"] == "GetParamDef" and args and len(args) > 2 else None,
                   default_value=None, runtime_activity="unreviewed", parameter_domain=None,
                   derived_dependencies="unreviewed", smoothness="unreviewed")
    return rows


def source_parameter_ledger(genie):
    reads, hashes = [], {}
    for path in sorted((Path(genie) / "src").rglob("*")):
        if path.suffix not in (".h", ".cxx", ".cc", ".cpp", ".icc"):
            continue
        relative = str(path.relative_to(genie))
        rows = read_candidates(path.read_text(errors="replace"), relative)
        if rows:
            hashes[relative] = sha256(path)
            reads.extend(rows)
    return reads, hashes


def xml_parameter_ledger(genie):
    rows, failures, hashes = [], [], {}
    for path in sorted((Path(genie) / "config").rglob("*.xml")):
        relative = str(path.relative_to(genie))
        hashes[relative] = sha256(path)
        try:
            found = declarations(path)
        except Exception as error:
            failures.append(dict(path=relative, error=str(error)))
            continue
        for row in found:
            row["source"] = relative
            row.update(id=f"xml:{relative}:{row['line']}:{row['location']}",
                       evidence="declaration_not_resolved_parameter", activity="unreviewed",
                       units=None, allowed_native_domain=None, smoothness="unreviewed",
                       sharing="unresolved_do_not_merge_equal_names")
            rows.append(row)
    return rows, failures, hashes


def summarize(reads, declarations_, capabilities, tunes):
    return dict(schema_version=SCHEMA_VERSION,
                capability_class_candidates=len(capabilities),
                dispositions=dict(Counter(r["disposition"] for r in capabilities)),
                tune_candidates=len(tunes),
                tune_kinds=dict(Counter(r["kind"] for r in tunes)),
                xml_declarations=len(declarations_), lexical_read_sites=len(reads),
                optional_xml_read_sites=sum(r["optional_xml_read"] for r in reads),
                computed_read_sites=sum(r["literal_key"] is None for r in reads),
                qualified_new_capabilities=0,
                limitations=["Class discovery rows are not concrete capability qualification.",
                             "Lexical source reads include non-inclusive code, macros and inactive branches.",
                             "Native catalogues resolve registries, not concrete model LoadConfig or interaction lists.",
                             "No model/tune is promoted by this inventory."])
