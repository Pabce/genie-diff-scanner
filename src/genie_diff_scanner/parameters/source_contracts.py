"""Source-backed XML read contracts, separate from numerical qualification.

The lexer is a discovery and provenance aid. It never decides that a parameter
is active, assigns a physical unit, or certifies a C++ control-flow path. Those
decisions require an explicit, source-pinned review record.
"""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re

from genie_diff_scanner.inventory.ledger import _split_arguments


_TOKENS = re.compile(r'R"(?P<delim>[^ ()\\\t\r\n]*)\([\s\S]*?\)(?P=delim)"|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|//[^\n]*|/\*[\s\S]*?\*/')
_CALLS = re.compile(
    r'\b(GetParam(?:Def|Vect|Mat|MatSym|VectKeys|MatKeys)?|SubAlg|'
    r'CommonList|GlobalParameterList|Get(?:Double|Int|Bool|String|Alg)(?:Def)?|'
    r'GetH1F|GetH2F|GetTree|Get|FindKeys|Exists|GetItemMap|'
    r'LoadAllIsotopesForKey|LoadAllNucARangesForKey|GetDoubleKeyPDG|'
    r'GetDoubleKeyRangeNucA|GetXMLFilePath|xmlParseFile|GetMAIDFitParam)\s*'
    r'(?:<[^;{}]*?>)?\s*\(')
_METHODS = re.compile(r'\b(?P<owner>[A-Za-z_]\w*(?:::[A-Za-z_]\w*)*)::'
                      r'(?P<method>~?[A-Za-z_]\w*)\s*\([^;{}()]*?\)\s*'
                      r'(?:const\s*)?(?:noexcept\s*)?\{')
_LITERAL = re.compile(r'\s*"((?:\\.|[^"\\])*)"\s*\Z')


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def mask_cpp(text, *, strings=False):
    """Preserve offsets/newlines while hiding comments (and optionally strings)."""
    return _TOKENS.sub(lambda m: re.sub(r'[^\n]', ' ', m[0])
                       if strings or m[0].startswith(('//', '/*')) else m[0], text)


def _close_brace(masked, start):
    depth = 1
    for offset in range(start, len(masked)):
        if masked[offset] == '{':
            depth += 1
        elif masked[offset] == '}':
            depth -= 1
            if depth == 0:
                return offset
    raise ValueError('Unbalanced C++ method body')


def read_sites(text, source):
    """Include optional Registry access, generic Get and registry traversal.

    Strings beginning a computed expression are not literal keys. Generic Get,
    Exists and GetItemMap calls remain candidates until receiver review, so ROOT
    objects and other non-registry methods cannot silently become XML inputs.
    """
    clean, masked = mask_cpp(text), mask_cpp(text, strings=True)
    methods = []
    for m in _METHODS.finditer(masked):
        methods.append((m.start(), _close_brace(masked, m.end()),
                        m['owner'], m['method']))
    rows = []
    for m in _CALLS.finditer(masked):
        args = _split_arguments(clean, m.end())
        if args is None:
            raise ValueError(f'Unterminated call at {source}:{m.start()}')
        owner = next((v for v in reversed(methods) if v[0] <= m.start() < v[1]), None)
        line = clean.count('\n', 0, m.start()) + 1
        key = _LITERAL.fullmatch(args[0]) if args and args[0] else None
        before = clean[max(0, m.start()-180):m.start()]
        receiver = re.search(r'([A-Za-z_]\w*(?:\s*\([^;{}]*\))?)\s*(?:->|\.)\s*$', before)
        call = m[1]
        template = re.search(r'<([^;{}]*?)>', m[0])
        optional = call in {'GetParamDef', 'GetMAIDFitParam'} or call in {
            'GetDoubleDef', 'GetIntDef', 'GetBoolDef', 'GetStringDef', 'GetAlgDef'}
        default_index = 2 if call in {'GetParamDef','GetMAIDFitParam'} else 1
        destination = args[1] if (call.startswith('GetParam') or call=='GetMAIDFitParam') and len(args) > 1 else None
        uses = []
        if destination and re.fullmatch(r'[A-Za-z_]\w*', destination):
            for use in re.finditer(r'\b'+re.escape(destination)+r'\b', masked):
                use_line = masked.count('\n', 0, use.start())+1
                if use_line != line:
                    uses.append(use_line)
        rows.append(dict(
            id=f'{source}:{line}:{len(rows)}', source=source, line=line,
            call=call, template_type=template[1] if template else None,
            arguments=args, key_expression=args[0] if args else None,
            literal_key=key[1] if key else None, receiver=receiver[1] if receiver else None,
            owner=owner[2] if owner else None, method=owner[3] if owner else None,
            optional=optional,
            default_expression=args[default_index] if optional and len(args)>default_index else None,
            destination=destination, destination_use_lines=sorted(set(uses)),
            discovery_status='source_candidate_requires_review'))
    return rows


def discover(genie):
    rows, sources = [], {}
    for path in sorted((Path(genie)/'src').rglob('*')):
        if path.suffix not in ('.h', '.cxx', '.cc', '.cpp', '.icc'):
            continue
        name = str(path.relative_to(genie))
        found = read_sites(path.read_text(errors='replace'), name)
        if found:
            rows.extend(found)
            sources[name] = sha256(path)
    return rows, sources


REQUIRED_REVIEW_FIELDS = {'scope', 'key_rule', 'category', 'units', 'native_domain',
                          'observable_activity', 'cache_dependencies', 'derivative_status',
                          'evidence', 'reason'}
CATEGORIES = {'continuous_physics', 'discrete_selector', 'numerical_setting',
              'external_asset', 'configuration_structure', 'inactive',
              'framework_mechanism', 'outside_inclusive_scope', 'non_registry_call'}


def validate_reviews(reads, source_hashes, review):
    """Fail closed on uncovered/new reads, stale sources and incomplete semantics."""
    if review['source_sha256'] != source_hashes:
        raise ValueError('Source identity differs from reviewed catalogue')
    ids = {r['id'] for r in reads}
    contracts = review['reads']
    if ids != set(contracts):
        raise ValueError(f'Read coverage mismatch: missing={sorted(ids-set(contracts))}, '
                         f'extra={sorted(set(contracts)-ids)}')
    for read_id, item in contracts.items():
        missing = REQUIRED_REVIEW_FIELDS - item.keys()
        if missing or any(item[k] is None for k in REQUIRED_REVIEW_FIELDS):
            raise ValueError(f'Incomplete review {read_id}: {sorted(missing)}')
        if item['category'] not in CATEGORIES or not item['evidence'] or not item['reason']:
            raise ValueError(f'Invalid review {read_id}')
        if item['category'] == 'continuous_physics' and item['units'] in ('unknown', '', 'unreviewed'):
            raise ValueError(f'Missing physical units {read_id}')
        if item['scope']=='inclusive' and item['category']!='non_registry_call' and item.get('native_type') is None:
            raise ValueError(f'Missing native registry type {read_id}')
    return len(ids)


def expand_key_rule(rule, registry, *, consumer=None):
    """Expand reviewed key grammars; absent optional scalars are retained."""
    kind = rule['kind']
    if kind == 'literal':
        return [rule['key']]
    if kind == 'finite':
        return list(rule['keys'])
    if kind == 'consumer_key':
        if consumer is None:
            raise ValueError('Consumer-qualified key requires concrete identity')
        return [rule['prefix']+consumer]
    if kind == 'indexed':
        count_key=rule['count_key']
        if count_key not in registry:
            return [count_key]
        n=registry[count_key]['value']
        if type(n) is not int or n<0:
            raise ValueError(f'Invalid index count {count_key}: {n}')
        stop=n+1 if rule['last']=='Kmax' else n
        return [count_key, *(rule['format'].format(i=i) for i in range(rule['first'],stop))]
    if kind in ('vector', 'matrix', 'symmetric_matrix'):
        name = rule['name']
        if kind == 'vector':
            dimension = f'N{name}s'
            if dimension not in registry:
                return [dimension]
            n = registry[dimension]['value']
            if type(n) is not int or n < 0:
                raise ValueError(f'Invalid vector length {dimension}: {n}')
            return [dimension, *(f'{name}-{i}' for i in range(n))]
        dimensions = [f'Nrow{name}s', f'Ncol{name}s']
        if any(k not in registry for k in dimensions):
            return dimensions
        nr, nc = (registry[k]['value'] for k in dimensions)
        if any(type(n) is not int or n < 0 for n in (nr, nc)):
            raise ValueError(f'Invalid matrix dimensions for {name}')
        if kind == 'symmetric_matrix' and nr != nc:
            # Native GetParamMatSym returns zero for a non-square declaration.
            return dimensions
        return [*dimensions, *(f'{name}-{i}-{j}' for i in range(nr) for j in range(nc))]
    if kind == 'regex':
        pattern = re.compile(rule['pattern'])
        keys=sorted(k for k in registry if pattern.fullmatch(k))
        if rule.get('index_contract')=='isotope_scan':
            def native_isotope(key):
                pdg=int(key.rsplit('=',1)[1]);z=(pdg//10000)%1000;a=(pdg//10)%1000
                return 1<=z<140 and z<=a<3*z and pdg==1000000000+10000*z+10*a
            keys=[key for key in keys if native_isotope(key)]
        elif rule.get('index_contract')=='A_range_scan':
            keys=[key for key in keys if (m:=re.search(r'@LowA=(\d+);HighA=(\d+)$',key))
                  and 1<=int(m[1])<=int(m[2])<420]
        return keys
    if kind == 'none':
        return []
    raise ValueError(f'Unreviewed key grammar {kind!r}')


def dimension_keys(rule):
    if rule['kind']=='vector':return ['N'+rule['name']+'s']
    if rule['kind'] in {'matrix','symmetric_matrix'}:
        return ['Nrow'+rule['name']+'s','Ncol'+rule['name']+'s']
    if rule['kind']=='indexed':return [rule['count_key']]
    return []


def expand_resolved_key_rule(rule,registry,consumer,configurations):
    """Native vector/matrix size reads skip nonlocal stored defaults too."""
    expanded=dict(registry)
    for key in dimension_keys(rule):
        expanded.pop(key,None)
        found=resolve_parameter(consumer,key,configurations,optional=True)
        if found['status']=='resolved':
            if found['value']['type']!='int':
                raise ValueError('Native dimension requires int: '+key)
            expanded[key]=found['value']
    return expand_key_rule(rule,expanded,consumer=consumer)


def resolve_parameter(consumer, key, configurations, *, optional_default=None,
                      optional=False, owned_subalgorithms=None):
    """Mirror Algorithm::GetParam precedence, including recursive child search.

    Each configuration supplies ordered native layers with typed entries and
    ItemIsLocal bits. Registry-map children are visited in native lexical key
    order, including shadowed algorithm entries in lower layers. A cycle or an
    unavailable child is an explicit dependency failure, never a zero/default.
    """
    def visit(node, chain):
        if node in chain:
            return dict(status='recursive_configuration', path=[*chain, node])
        if node not in configurations:
            return dict(status='unavailable_dependency', consumer=node, path=[*chain, node])
        if configurations[node].get('resolution_failure'):
            return dict(status='native_configuration_resolution_failed',consumer=node,
                        reason=configurations[node]['resolution_failure'],path=[*chain,node])
        layers = configurations[node]['layers']
        for layer in layers:
            value = layer['entries'].get(key)
            if value is not None and value.get('local', True):
                return dict(status='resolved', consumer=node, key=key, layer=layer['name'],
                            value=value, path=[*chain, node])
        children = (owned_subalgorithms or {}).get(node)
        if children is None:
            children = []
            for layer in layers:
                for name, value in sorted(layer['entries'].items()):
                    if value['type'] == 'alg':
                        alg = value['value']
                        children.append((name, alg['name']+'/'+alg['config']))
        for _, child in sorted(children) if node in (owned_subalgorithms or {}) else children:
            found = visit(child, [*chain, node])
            if found['status'] != 'absent':
                return found
        return dict(status='absent')

    answer = visit(consumer, [])
    if answer['status'] == 'absent':
        return dict(status='optional_default' if optional else 'missing_required',
                    consumer=consumer, key=key,
                    default_expression=optional_default if optional else None)
    return answer
